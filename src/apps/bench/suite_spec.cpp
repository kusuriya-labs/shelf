#include "suite_spec.h"

#include <shelf/runtime/loop_gate.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

namespace shelf::bench {

namespace {

using nlohmann::json;

constexpr std::array<uint32_t, 64> kSha256K = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

void sha256_transform(uint32_t state[8], const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
               (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
               (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
               static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7u) ^ rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17u) ^ rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = h + s1 + ch + kSha256K[static_cast<std::size_t>(i)] + w[i];
        const uint32_t s0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + maj;
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

bool parse_json(const std::string& text, const char* source, json& out, std::string& error) {
    std::vector<std::set<std::string>> keys;
    const auto validate = [&](int, json::parse_event_t event, json& value) {
        if (event == json::parse_event_t::object_start) keys.emplace_back();
        if (event == json::parse_event_t::object_end) keys.pop_back();
        if (value.is_string()) {
            const auto& str = value.get_ref<const std::string&>();
            if (str.find('\0') != std::string::npos) throw std::invalid_argument("embedded NUL");
            if (event == json::parse_event_t::key && !keys.back().insert(str).second)
                throw std::invalid_argument("duplicate key: " + str);
        }
        return true;
    };
    try {
        if (text.find('\0') != std::string::npos) throw std::invalid_argument("embedded NUL");
        out = json::parse(text, validate);
        return true;
    } catch (const std::exception& e) {
        error = std::string(source) + ": " + e.what();
        return false;
    }
}

bool parse_int_strict(const std::string& value, int& out) {
    if (value.empty()) return false;
    std::size_t pos = 0;
    try {
        out = std::stoi(value, &pos);
    } catch (...) {
        return false;
    }
    return pos == value.size();
}

bool parse_u32_strict(const std::string& value, uint32_t& out) {
    if (value.empty()) return false;
    if (value.front() == '-') return false;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(value.c_str(), &end, 10);
    if (end == value.c_str() || *end != '\0' || parsed > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out = static_cast<uint32_t>(parsed);
    return true;
}

bool parse_u64_strict(const std::string& value, uint64_t& out) {
    if (value.empty() || value.front() == '-') return false;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(value.c_str(), &end, 10);
    if (end == value.c_str() || *end != '\0') return false;
    out = static_cast<uint64_t>(parsed);
    return true;
}

bool parse_double_strict(const std::string& value, double& out) {
    if (value.empty()) return false;
    std::size_t pos = 0;
    try {
        out = std::stod(value, &pos);
    } catch (...) {
        return false;
    }
    return pos == value.size() && std::isfinite(out);
}

bool parse_bool_strict(const std::string& value, bool& out) {
    if (value == "1" || value == "true" || value == "yes") {
        out = true;
        return true;
    }
    if (value == "0" || value == "false" || value == "no") {
        out = false;
        return true;
    }
    return false;
}

bool parse_devices_string(const std::string& value, std::vector<int>& out) {
    out.clear();
    if (value.empty()) return false;
    std::size_t start = 0;
    while (start <= value.size()) {
        const std::size_t comma = value.find(',', start);
        const std::string token = value.substr(
            start, comma == std::string::npos ? std::string::npos : comma - start);
        int device = 0;
        if (!parse_int_strict(token, device) || device < 0) return false;
        out.push_back(device);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return !out.empty();
}

bool parse_int_list_string(const std::string& value, std::vector<int>& out) {
    out.clear();
    if (value.empty()) return false;
    std::size_t start = 0;
    while (start <= value.size()) {
        std::size_t sep = value.find_first_of("+/;", start);
        const std::string token = value.substr(
            start, sep == std::string::npos ? std::string::npos : sep - start);
        int parsed = 0;
        if (!parse_int_strict(token, parsed)) return false;
        out.push_back(parsed);
        if (sep == std::string::npos) break;
        start = sep + 1;
    }
    return !out.empty();
}

bool valid_rope_factor(const std::string& value) {
    return value == "auto" || value == "1" || value == "2" || value == "4";
}

bool json_get_int(const json& val, int& out) {
    if (!val.is_number_integer()) return false;
    if (val.is_number_unsigned() &&
        val.get<uint64_t>() > static_cast<uint64_t>(std::numeric_limits<int>::max())) return false;
    const int64_t raw = val.get<int64_t>();
    if (raw < std::numeric_limits<int>::min() || raw > std::numeric_limits<int>::max()) {
        return false;
    }
    out = static_cast<int>(raw);
    return true;
}

bool json_get_u64(const json& val, uint64_t& out) {
    if (!val.is_number_integer()) return false;
    if (val.is_number_unsigned()) {
        out = val.get<uint64_t>();
        return true;
    }
    const int64_t raw = val.get<int64_t>();
    if (raw < 0) return false;
    out = static_cast<uint64_t>(raw);
    return true;
}

bool json_get_double(const json& val, double& out) {
    if (!val.is_number()) return false;
    const double raw = val.get<double>();
    if (!std::isfinite(raw)) return false;
    out = raw;
    return true;
}

bool json_get_bool(const json& val, bool& out) {
    if (val.is_boolean()) {
        out = val.get<bool>();
        return true;
    }
    if (val.is_number_integer()) {
        const int64_t raw = val.get<int64_t>();
        if (raw == 0) {
            out = false;
            return true;
        }
        if (raw == 1) {
            out = true;
            return true;
        }
    }
    return false;
}

bool json_get_rope_factor(const json& val, std::string& out) {
    if (val.is_string()) {
        out = val.get<std::string>();
        return valid_rope_factor(out);
    }
    if (val.is_number_integer()) {
        const int64_t raw = val.get<int64_t>();
        if (raw == 1 || raw == 2 || raw == 4) {
            out = std::to_string(raw);
            return true;
        }
    }
    return false;
}

bool json_get_devices(const json& val, std::vector<int>& out) {
    if (val.is_number_integer()) {
        int dev = 0;
        if (!json_get_int(val, dev) || dev < 0) return false;
        out = {dev};
        return true;
    }
    if (val.is_string()) {
        return parse_devices_string(val.get<std::string>(), out);
    }
    if (val.is_array() && !val.empty()) {
        std::vector<int> parsed;
        parsed.reserve(val.size());
        for (const auto& item : val) {
            int dev = 0;
            if (!json_get_int(item, dev) || dev < 0) return false;
            parsed.push_back(dev);
        }
        out = std::move(parsed);
        return true;
    }
    return false;
}

bool json_get_concurrencies(const json& val, std::vector<int>& out) {
    out.clear();
    if (val.is_number_integer()) {
        int c = 0;
        if (!json_get_int(val, c) || c < 1 || c > 64) return false;
        out = {c};
        return true;
    }
    if (val.is_array() && !val.empty()) {
        std::vector<int> parsed;
        parsed.reserve(val.size());
        for (const auto& item : val) {
            int c = 0;
            if (!json_get_int(item, c) || c < 1 || c > 64) return false;
            parsed.push_back(c);
        }
        out = std::move(parsed);
        return true;
    }
    if (val.is_string()) {
        std::vector<int> parsed;
        if (!parse_int_list_string(val.get<std::string>(), parsed)) return false;
        for (int c : parsed) {
            if (c < 1 || c > 64) return false;
        }
        out = std::move(parsed);
        return true;
    }
    return false;
}

bool check_alias_conflict(const json& obj, const char* a, const char* b,
                          const std::string& ctx, std::string& error) {
    if (obj.contains(a) && obj.contains(b)) {
        error = ctx + ": specify either '" + a + "' or '" + b + "', not both";
        return false;
    }
    return true;
}

bool parse_case_object(const json& obj, const SuiteOptions& defaults,
                       std::size_t index, SuiteCaseSpec& out, std::string& error) {
    const std::string ctx = "case[" + std::to_string(index) + "]";
    if (!obj.is_object()) {
        error = ctx + ": expected JSON object";
        return false;
    }
    if (!check_alias_conflict(obj, "kind", "type", ctx, error)) return false;

    std::string kind_str;
    if (obj.contains("kind")) {
        if (!obj["kind"].is_string()) {
            error = ctx + ": 'kind' must be a string";
            return false;
        }
        kind_str = obj["kind"].get<std::string>();
    } else if (obj.contains("type")) {
        if (!obj["type"].is_string()) {
            error = ctx + ": 'type' must be a string";
            return false;
        }
        kind_str = obj["type"].get<std::string>();
    } else {
        error = ctx + ": missing required 'kind' field (pp | tg | batch | quality | serve)";
        return false;
    }

    if (kind_str == "pp") {
        out.kind = SuiteCaseKind::Pp;
    } else if (kind_str == "tg") {
        out.kind = SuiteCaseKind::Tg;
    } else if (kind_str == "batch") {
        out.kind = SuiteCaseKind::Batch;
    } else if (kind_str == "quality") {
        out.kind = SuiteCaseKind::Quality;
    } else if (kind_str == "serve" || kind_str == "spec" || kind_str == "concurrency") {
        out.kind = SuiteCaseKind::Serve;
    } else {
        error = ctx + ": unknown case kind '" + kind_str + "' (expected pp | tg | batch | quality | serve)";
        return false;
    }

    if (obj.contains("name")) {
        if (!obj["name"].is_string() || obj["name"].get<std::string>().empty()) {
            error = ctx + ": 'name' must be a non-empty string";
            return false;
        }
        out.name = obj["name"].get<std::string>();
    } else {
        out.name = kind_str + "_" + std::to_string(index);
    }

    int page_tokens = defaults.page_tokens;
    std::string kv_cache_dtype = defaults.kv_cache_dtype;
    shelf::kernel::KVCacheDType kv_dtype = shelf::kernel::KVCacheDType::BF16;
    shelf::kernel::RotG4KVCacheFormat rotg4_format = defaults.rotg4_format;
    (void)parse_kv_cache_dtype(kv_cache_dtype, kv_dtype, rotg4_format);
    std::string rope_factor = defaults.rope_factor;

    if (obj.contains("page_tokens")) {
        if (!json_get_int(obj["page_tokens"], page_tokens) || page_tokens < 1) {
            error = ctx + ": invalid 'page_tokens'";
            return false;
        }
    }
    if (obj.contains("kv_cache_dtype")) {
        if (!obj["kv_cache_dtype"].is_string()) {
            error = ctx + ": 'kv_cache_dtype' must be a string";
            return false;
        }
        kv_cache_dtype = obj["kv_cache_dtype"].get<std::string>();
        if (!parse_kv_cache_dtype(kv_cache_dtype, kv_dtype, rotg4_format)) {
            error = ctx + ": invalid 'kv_cache_dtype': " + kv_cache_dtype;
            return false;
        }
    }
    if (obj.contains("rope_factor")) {
        if (!json_get_rope_factor(obj["rope_factor"], rope_factor)) {
            error = ctx + ": invalid 'rope_factor' (expected auto | 1 | 2 | 4)";
            return false;
        }
    }

    if (out.kind == SuiteCaseKind::Pp) {
        static const std::set<std::string> kAllowed = {
            "kind", "type", "name", "page_tokens", "kv_cache_dtype", "rope_factor",
            "prompt_tokens", "prompt_len", "prefill_chunk", "ple_prefetch", "mode",
            "runs", "repeats", "warmup", "tokens_file", "token_file", "tokens_offset",
            "gap_keepalive", "gap_keepalive_flags", "decode_backend",
            "output", "perf_stats_output"
        };
        for (const auto& kv : obj.items()) {
            if (!kAllowed.count(kv.key())) {
                error = ctx + " (pp): unsupported option '" + kv.key() + "'";
                return false;
            }
        }
        if (!check_alias_conflict(obj, "prompt_tokens", "prompt_len", ctx, error) ||
            !check_alias_conflict(obj, "runs", "repeats", ctx, error) ||
            !check_alias_conflict(obj, "tokens_file", "token_file", ctx, error)) {
            return false;
        }

        PpOptions pp;
        pp.model_dir = defaults.model_dir;
        pp.devices = defaults.devices;
        pp.tp = defaults.tp;
        pp.page_tokens = page_tokens;
        pp.kv_cache_dtype = kv_cache_dtype;
        pp.rotg4_format = rotg4_format;
        pp.rope_factor = rope_factor;
        pp.arena_gib = defaults.arena_gib;
        pp.arena_auto = defaults.arena_auto;
        pp.tokens_file = defaults.tokens_file;
        pp.tokens_offset = defaults.tokens_offset;
        pp.decode_backend = defaults.decode_backend;
        if (defaults.prefill_chunk > 0) pp.prefill_chunk = defaults.prefill_chunk;

        const char* prompt_key = obj.contains("prompt_tokens") ? "prompt_tokens"
                               : (obj.contains("prompt_len") ? "prompt_len" : nullptr);
        if (prompt_key != nullptr) {
            if (!json_get_int(obj[prompt_key], pp.prompt_tokens) || pp.prompt_tokens < 1) {
                error = ctx + " (pp): invalid '" + prompt_key + "'";
                return false;
            }
        }
        if (obj.contains("prefill_chunk")) {
            if (!json_get_int(obj["prefill_chunk"], pp.prefill_chunk) || pp.prefill_chunk < 0) {
                error = ctx + " (pp): invalid 'prefill_chunk'";
                return false;
            }
        }
        if (obj.contains("ple_prefetch")) {
            bool flag = false;
            if (!json_get_bool(obj["ple_prefetch"], flag)) {
                error = ctx + " (pp): invalid 'ple_prefetch'";
                return false;
            }
            pp.ple_prefetch = flag;
        }
        if (obj.contains("mode")) {
            if (!obj["mode"].is_string()) {
                error = ctx + " (pp): 'mode' must be a string";
                return false;
            }
            pp.mode = obj["mode"].get<std::string>();
            if (pp.mode != "forward" && pp.mode != "greedy") {
                error = ctx + " (pp): 'mode' must be forward or greedy";
                return false;
            }
        }
        const char* runs_key = obj.contains("runs") ? "runs"
                             : (obj.contains("repeats") ? "repeats" : nullptr);
        if (runs_key != nullptr) {
            if (!json_get_int(obj[runs_key], pp.runs) || pp.runs < 1) {
                error = ctx + " (pp): invalid '" + runs_key + "'";
                return false;
            }
        }
        if (obj.contains("warmup")) {
            if (!json_get_int(obj["warmup"], pp.warmup) || pp.warmup < 0) {
                error = ctx + " (pp): invalid 'warmup'";
                return false;
            }
        }
        const char* tf_key = obj.contains("tokens_file") ? "tokens_file"
                           : (obj.contains("token_file") ? "token_file" : nullptr);
        if (tf_key != nullptr) {
            if (!obj[tf_key].is_string()) {
                error = ctx + " (pp): '" + tf_key + "' must be a string";
                return false;
            }
            pp.tokens_file = obj[tf_key].get<std::string>();
        }
        if (obj.contains("tokens_offset")) {
            if (!json_get_int(obj["tokens_offset"], pp.tokens_offset) || pp.tokens_offset < 0) {
                error = ctx + " (pp): invalid 'tokens_offset'";
                return false;
            }
        }
        if (obj.contains("gap_keepalive")) {
            if (!json_get_int(obj["gap_keepalive"], pp.gap_keepalive) || pp.gap_keepalive < 0) {
                error = ctx + " (pp): invalid 'gap_keepalive'";
                return false;
            }
        }
        if (obj.contains("gap_keepalive_flags")) {
            if (!json_get_int(obj["gap_keepalive_flags"], pp.gap_keepalive_flags)) {
                error = ctx + " (pp): invalid 'gap_keepalive_flags'";
                return false;
            }
        }
        if (obj.contains("decode_backend")) {
            if (!obj["decode_backend"].is_string() ||
                !shelf::runtime::parse_decode_backend(
                    obj["decode_backend"].get<std::string>().c_str(), &pp.decode_backend)) {
                error = ctx + " (pp): invalid 'decode_backend'";
                return false;
            }
        }
        if (obj.contains("output")) {
            if (!obj["output"].is_string()) {
                error = ctx + " (pp): 'output' must be a string";
                return false;
            }
            pp.output = obj["output"].get<std::string>();
        }
        if (obj.contains("perf_stats_output")) {
            if (!obj["perf_stats_output"].is_string()) {
                error = ctx + " (pp): 'perf_stats_output' must be a string";
                return false;
            }
            pp.perf_stats_output = obj["perf_stats_output"].get<std::string>();
        }
        out.pp = std::move(pp);
        return true;
    }

    if (out.kind == SuiteCaseKind::Tg) {
        static const std::set<std::string> kAllowed = {
            "kind", "type", "name", "page_tokens", "kv_cache_dtype", "rope_factor",
            "mode", "context", "ctx", "tokens", "gen", "prefill_chunk", "warmup",
            "compute_logits", "tokens_file", "token_file", "tokens_offset",
            "gap_keepalive", "gap_keepalive_flags", "decode_backend",
            "output", "perf_stats_output",
            "loop_depth", "loop_gate", "loop_cd_alpha"
        };
        for (const auto& kv : obj.items()) {
            if (!kAllowed.count(kv.key())) {
                error = ctx + " (tg): unsupported option '" + kv.key() + "'";
                return false;
            }
        }
        if (!check_alias_conflict(obj, "context", "ctx", ctx, error) ||
            !check_alias_conflict(obj, "tokens", "gen", ctx, error) ||
            !check_alias_conflict(obj, "tokens_file", "token_file", ctx, error)) {
            return false;
        }

        TgOptions tg;
        tg.model_dir = defaults.model_dir;
        tg.devices = defaults.devices;
        tg.tp = defaults.tp;
        tg.ep = defaults.ep;
        tg.backbone_tp = defaults.backbone_tp;
        tg.page_tokens = page_tokens;
        tg.kv_cache_dtype = kv_cache_dtype;
        tg.rotg4_format = rotg4_format;
        tg.rope_factor = rope_factor;
        tg.arena_gib = defaults.arena_gib;
        tg.arena_auto = defaults.arena_auto;
        tg.tokens_file = defaults.tokens_file;
        tg.tokens_offset = defaults.tokens_offset;
        tg.decode_backend = defaults.decode_backend;
        tg.loop_adapter = defaults.loop_adapter;
        tg.loop_depth = defaults.loop_depth;
        tg.loop_gate = defaults.loop_gate;
        tg.loop_cd_alpha = defaults.loop_cd_alpha;
        if (defaults.prefill_chunk > 0) tg.prefill_chunk = defaults.prefill_chunk;

        if (obj.contains("mode")) {
            if (!obj["mode"].is_string()) {
                error = ctx + " (tg): 'mode' must be a string";
                return false;
            }
            tg.mode = obj["mode"].get<std::string>();
            if (tg.mode != "forward" && tg.mode != "greedy") {
                error = ctx + " (tg): 'mode' must be forward or greedy";
                return false;
            }
        }
        const char* ctx_key = obj.contains("context") ? "context"
                            : (obj.contains("ctx") ? "ctx" : nullptr);
        if (ctx_key != nullptr) {
            if (!json_get_int(obj[ctx_key], tg.context) || tg.context < 0) {
                error = ctx + " (tg): invalid '" + ctx_key + "'";
                return false;
            }
        }
        const char* tok_key = obj.contains("tokens") ? "tokens"
                            : (obj.contains("gen") ? "gen" : nullptr);
        if (tok_key != nullptr) {
            if (!json_get_int(obj[tok_key], tg.tokens) || tg.tokens < 1) {
                error = ctx + " (tg): invalid '" + tok_key + "'";
                return false;
            }
        }
        if (obj.contains("prefill_chunk")) {
            if (!json_get_int(obj["prefill_chunk"], tg.prefill_chunk) || tg.prefill_chunk < 1) {
                error = ctx + " (tg): invalid 'prefill_chunk'";
                return false;
            }
        }
        if (obj.contains("warmup")) {
            if (!json_get_int(obj["warmup"], tg.warmup) || tg.warmup < 0) {
                error = ctx + " (tg): invalid 'warmup'";
                return false;
            }
        }
        if (obj.contains("compute_logits")) {
            if (!json_get_bool(obj["compute_logits"], tg.compute_logits)) {
                error = ctx + " (tg): invalid 'compute_logits'";
                return false;
            }
        }
        if (tg.mode == "greedy" && !tg.compute_logits) {
            error = ctx + " (tg): greedy mode requires compute_logits=true";
            return false;
        }
        const char* tf_key = obj.contains("tokens_file") ? "tokens_file"
                           : (obj.contains("token_file") ? "token_file" : nullptr);
        if (tf_key != nullptr) {
            if (!obj[tf_key].is_string()) {
                error = ctx + " (tg): '" + tf_key + "' must be a string";
                return false;
            }
            tg.tokens_file = obj[tf_key].get<std::string>();
        }
        if (obj.contains("tokens_offset")) {
            if (!json_get_int(obj["tokens_offset"], tg.tokens_offset) || tg.tokens_offset < 0) {
                error = ctx + " (tg): invalid 'tokens_offset'";
                return false;
            }
        }
        if (obj.contains("gap_keepalive")) {
            if (!json_get_int(obj["gap_keepalive"], tg.gap_keepalive) || tg.gap_keepalive < 0) {
                error = ctx + " (tg): invalid 'gap_keepalive'";
                return false;
            }
        }
        if (obj.contains("gap_keepalive_flags")) {
            if (!json_get_int(obj["gap_keepalive_flags"], tg.gap_keepalive_flags)) {
                error = ctx + " (tg): invalid 'gap_keepalive_flags'";
                return false;
            }
        }
        if (obj.contains("decode_backend")) {
            if (!obj["decode_backend"].is_string() ||
                !shelf::runtime::parse_decode_backend(
                    obj["decode_backend"].get<std::string>().c_str(), &tg.decode_backend)) {
                error = ctx + " (tg): invalid 'decode_backend'";
                return false;
            }
        }
        if (obj.contains("output")) {
            if (!obj["output"].is_string()) {
                error = ctx + " (tg): 'output' must be a string";
                return false;
            }
            tg.output = obj["output"].get<std::string>();
        }
        if (obj.contains("perf_stats_output")) {
            if (!obj["perf_stats_output"].is_string()) {
                error = ctx + " (tg): 'perf_stats_output' must be a string";
                return false;
            }
            tg.perf_stats_output = obj["perf_stats_output"].get<std::string>();
        }
        if (obj.contains("loop_depth")) {
            if (!json_get_int(obj["loop_depth"], tg.loop_depth) ||
                tg.loop_depth <= 0 || tg.loop_depth > 32) {
                error = ctx + " (tg): invalid 'loop_depth' (expected 1..32)";
                return false;
            }
        }
        if (obj.contains("loop_gate")) {
            if (!obj["loop_gate"].is_string()) {
                error = ctx + " (tg): 'loop_gate' must be a string";
                return false;
            }
            tg.loop_gate = obj["loop_gate"].get<std::string>();
            shelf::runtime::LoopGateMode parsed = shelf::runtime::LoopGateMode::Think;
            if (!shelf::runtime::parse_loop_gate_mode(tg.loop_gate, parsed)) {
                error = ctx + " (tg): invalid 'loop_gate' (expected think | always | off)";
                return false;
            }
        }
        if (obj.contains("loop_cd_alpha")) {
            if (!json_get_double(obj["loop_cd_alpha"], tg.loop_cd_alpha) ||
                tg.loop_cd_alpha > 2.0 ||
                !std::isfinite(static_cast<float>(tg.loop_cd_alpha))) {
                error = ctx + " (tg): invalid 'loop_cd_alpha'";
                return false;
            }
        }
        if (tg.loop_depth == 0) {
            tg.loop_depth = tg.loop_adapter.empty() ? 1 : 2;
        }
        if (tg.loop_depth > 1 && tg.loop_adapter.empty()) {
            error = ctx + " (tg): loop_depth > 1 requires loop_adapter";
            return false;
        }
        out.tg = std::move(tg);
        return true;
    }

    if (out.kind == SuiteCaseKind::Batch) {
        static const std::set<std::string> kAllowed = {
            "kind", "type", "name", "page_tokens", "kv_cache_dtype", "rope_factor",
            "prefix_tokens", "ctx", "suffix_tokens", "max_new_tokens", "gen",
            "requests", "concurrency", "repeats", "warmup",
            "max_sched_tokens", "prefill_chunk", "same_suffix"
        };
        for (const auto& kv : obj.items()) {
            if (!kAllowed.count(kv.key())) {
                error = ctx + " (batch): unsupported option '" + kv.key() + "'";
                return false;
            }
        }
        if (!check_alias_conflict(obj, "prefix_tokens", "ctx", ctx, error) ||
            !check_alias_conflict(obj, "max_new_tokens", "gen", ctx, error) ||
            !check_alias_conflict(obj, "max_sched_tokens", "prefill_chunk", ctx, error)) {
            return false;
        }
        int req_aliases = 0;
        const char* req_key = nullptr;
        for (const char* k : {"requests", "concurrency", "repeats"}) {
            if (obj.contains(k)) {
                ++req_aliases;
                req_key = k;
            }
        }
        if (req_aliases > 1) {
            error = ctx + " (batch): specify only one of 'requests', 'concurrency', or 'repeats'";
            return false;
        }

        BatchOptions batch;
        batch.model_dir = defaults.model_dir;
        batch.devices = defaults.devices;
        batch.tp = defaults.tp;
        batch.page_tokens = page_tokens;
        batch.kv_cache_dtype = kv_cache_dtype;
        batch.rotg4_format = rotg4_format;
        batch.rope_factor = rope_factor;
        batch.arena_gib = defaults.arena_gib;
        batch.arena_auto = defaults.arena_auto;

        const char* prefix_key = obj.contains("prefix_tokens") ? "prefix_tokens"
                               : (obj.contains("ctx") ? "ctx" : nullptr);
        if (prefix_key != nullptr) {
            if (!json_get_int(obj[prefix_key], batch.prefix_tokens) || batch.prefix_tokens < 1) {
                error = ctx + " (batch): invalid '" + prefix_key + "'";
                return false;
            }
        }
        if (obj.contains("suffix_tokens")) {
            if (!json_get_int(obj["suffix_tokens"], batch.suffix_tokens) || batch.suffix_tokens < 1) {
                error = ctx + " (batch): invalid 'suffix_tokens'";
                return false;
            }
        }
        const char* gen_key = obj.contains("max_new_tokens") ? "max_new_tokens"
                            : (obj.contains("gen") ? "gen" : nullptr);
        if (gen_key != nullptr) {
            if (!json_get_int(obj[gen_key], batch.max_new_tokens) || batch.max_new_tokens < 0) {
                error = ctx + " (batch): invalid '" + gen_key + "'";
                return false;
            }
        }
        if (req_key != nullptr) {
            if (!json_get_int(obj[req_key], batch.requests) || batch.requests < 0) {
                error = ctx + " (batch): invalid '" + req_key + "'";
                return false;
            }
        }
        if (obj.contains("warmup")) {
            if (!json_get_int(obj["warmup"], batch.warmup) || batch.warmup < 0) {
                error = ctx + " (batch): invalid 'warmup'";
                return false;
            }
        }
        const char* sched_key = obj.contains("max_sched_tokens") ? "max_sched_tokens"
                              : (obj.contains("prefill_chunk") ? "prefill_chunk" : nullptr);
        if (sched_key != nullptr) {
            if (!json_get_int(obj[sched_key], batch.max_sched_tokens) || batch.max_sched_tokens < 0) {
                error = ctx + " (batch): invalid '" + sched_key + "'";
                return false;
            }
        }
        if (obj.contains("same_suffix")) {
            if (!json_get_bool(obj["same_suffix"], batch.same_suffix)) {
                error = ctx + " (batch): invalid 'same_suffix'";
                return false;
            }
        }
        out.batch = std::move(batch);
        return true;
    }

    if (out.kind == SuiteCaseKind::Quality) {
        static const std::set<std::string> kQualityAllowed = {
            "kind", "type", "name", "page_tokens", "kv_cache_dtype", "rope_factor",
            "tokens_file", "token_file", "context", "ctx",
            "score_start_position", "score_start", "positions", "gen",
            "prefill_chunk", "batch_size", "concurrency",
            "dump_prefill", "dump", "dump_logits", "compare", "reference_logits"
        };
        for (const auto& kv : obj.items()) {
            if (!kQualityAllowed.count(kv.key())) {
                error = ctx + " (quality): unsupported option '" + kv.key() + "'";
                return false;
            }
        }
        if (!check_alias_conflict(obj, "tokens_file", "token_file", ctx, error) ||
            !check_alias_conflict(obj, "context", "ctx", ctx, error) ||
            !check_alias_conflict(obj, "score_start_position", "score_start", ctx, error) ||
            !check_alias_conflict(obj, "positions", "gen", ctx, error) ||
            !check_alias_conflict(obj, "batch_size", "concurrency", ctx, error) ||
            !check_alias_conflict(obj, "dump", "dump_logits", ctx, error) ||
            !check_alias_conflict(obj, "compare", "reference_logits", ctx, error)) {
            return false;
        }

        QualityOptions q;
        q.model_dir = defaults.model_dir;
        q.tokens_file = defaults.tokens_file;
        q.devices = defaults.devices;
        q.tp = defaults.tp;
        q.ep = defaults.ep;
        q.backbone_tp = defaults.backbone_tp;
        q.page_tokens = page_tokens;
        q.kv_cache_dtype = kv_cache_dtype;
        q.kv_dtype = kv_dtype;
        q.rotg4_format = rotg4_format;
        q.rope_factor = rope_factor;
        q.arena_gib = defaults.arena_gib;
        q.arena_auto = defaults.arena_auto;

        const char* tf_key = obj.contains("tokens_file") ? "tokens_file"
                           : (obj.contains("token_file") ? "token_file" : nullptr);
        if (tf_key != nullptr) {
            if (!obj[tf_key].is_string()) {
                error = ctx + " (quality): '" + tf_key + "' must be a string";
                return false;
            }
            q.tokens_file = obj[tf_key].get<std::string>();
        }
        const char* ctx_key = obj.contains("context") ? "context"
                            : (obj.contains("ctx") ? "ctx" : nullptr);
        if (ctx_key != nullptr) {
            if (!json_get_int(obj[ctx_key], q.context) || q.context < 1) {
                error = ctx + " (quality): invalid '" + ctx_key + "'";
                return false;
            }
        }
        const char* ss_key = obj.contains("score_start_position") ? "score_start_position"
                           : (obj.contains("score_start") ? "score_start" : nullptr);
        if (ss_key != nullptr) {
            if (!json_get_int(obj[ss_key], q.score_start) || q.score_start < 0) {
                error = ctx + " (quality): invalid '" + ss_key + "'";
                return false;
            }
        }
        const char* pos_key = obj.contains("positions") ? "positions"
                            : (obj.contains("gen") ? "gen" : nullptr);
        if (pos_key != nullptr) {
            if (!json_get_int(obj[pos_key], q.positions) || q.positions < 0) {
                error = ctx + " (quality): invalid '" + pos_key + "'";
                return false;
            }
        }
        if (obj.contains("prefill_chunk")) {
            if (!json_get_int(obj["prefill_chunk"], q.prefill_chunk) || q.prefill_chunk < 1) {
                error = ctx + " (quality): invalid 'prefill_chunk'";
                return false;
            }
        }
        const char* bs_key = obj.contains("batch_size") ? "batch_size"
                           : (obj.contains("concurrency") ? "concurrency" : nullptr);
        if (bs_key != nullptr) {
            if (!json_get_int(obj[bs_key], q.batch_size) || q.batch_size < 1 || q.batch_size > 64) {
                error = ctx + " (quality): invalid '" + bs_key + "' (expected 1..64)";
                return false;
            }
        }
        if (obj.contains("dump_prefill")) {
            if (!json_get_bool(obj["dump_prefill"], q.dump_prefill)) {
                error = ctx + " (quality): invalid 'dump_prefill'";
                return false;
            }
        }
        const char* dump_key = obj.contains("dump") ? "dump"
                             : (obj.contains("dump_logits") ? "dump_logits" : nullptr);
        if (dump_key != nullptr) {
            if (!obj[dump_key].is_string()) {
                error = ctx + " (quality): '" + dump_key + "' must be a string";
                return false;
            }
            q.dump_path = obj[dump_key].get<std::string>();
        }
        const char* cmp_key = obj.contains("compare") ? "compare"
                            : (obj.contains("reference_logits") ? "reference_logits" : nullptr);
        if (cmp_key != nullptr) {
            if (!obj[cmp_key].is_string()) {
                error = ctx + " (quality): '" + cmp_key + "' must be a string";
                return false;
            }
            q.compare_path = obj[cmp_key].get<std::string>();
        }

        if (q.tokens_file.empty()) {
            error = ctx + " (quality): tokens_file is required";
            return false;
        }
        if (q.dump_path.empty() && q.compare_path.empty()) {
            error = ctx + " (quality): either dump/dump_logits or compare/reference_logits is required";
            return false;
        }
        if (q.score_start != 0 && q.score_start <= q.context) {
            error = ctx + " (quality): score_start_position must be greater than context";
            return false;
        }
        if (q.dump_prefill && (q.batch_size != 1 || q.dump_path.empty() || !q.compare_path.empty())) {
            error = ctx + " (quality): dump_prefill requires batch_size=1, dump and no compare";
            return false;
        }
        out.quality = std::move(q);
        return true;
    }

    static const std::set<std::string> kServeAllowed = {
        "kind", "type", "name", "page_tokens", "kv_cache_dtype", "rope_factor",
        "mode", "concurrencies", "concurrency",
        "prompt_tokens", "prompt_len", "max_new_tokens", "gen",
        "prompt_file", "input_ids_file", "tokens_file", "token_file", "tokens_offset",
        "unique_prompts", "warmup", "repeats", "runs", "min_tok_s_per_user",
        "temperature", "top_p", "top_k", "seed", "ignore_eos",
        "prefill_chunk", "max_seq_len", "max_num_batched_tokens",
        "prefill_decode_interval", "prefix_cache",
        "mtp_drafts", "mtp_window", "mtp_sink",
        "ngram", "ngram_drafts", "ngram_min_match", "ngram_max_match",
        "dflash2_model_dir", "dflash2_dir", "dflash2_drafts",
        "dflash2_adaptive", "dflash2_max_sessions",
        "dfly_dir", "dfly_drafts", "dfly_adaptive",
        "spec_verify_budget", "spec_budget_policy"
    };
    for (const auto& kv : obj.items()) {
        if (!kServeAllowed.count(kv.key())) {
            error = ctx + " (serve): unsupported option '" + kv.key() + "'";
            return false;
        }
    }
    if (!check_alias_conflict(obj, "concurrencies", "concurrency", ctx, error) ||
        !check_alias_conflict(obj, "prompt_tokens", "prompt_len", ctx, error) ||
        !check_alias_conflict(obj, "max_new_tokens", "gen", ctx, error) ||
        !check_alias_conflict(obj, "prompt_file", "input_ids_file", ctx, error) ||
        !check_alias_conflict(obj, "tokens_file", "token_file", ctx, error) ||
        !check_alias_conflict(obj, "repeats", "runs", ctx, error) ||
        !check_alias_conflict(obj, "dflash2_model_dir", "dflash2_dir", ctx, error)) {
        return false;
    }

    ServeCaseOptions sv;
    sv.page_tokens = page_tokens;
    sv.kv_cache_dtype = kv_cache_dtype;
    sv.rotg4_format = rotg4_format;
    sv.rope_factor = rope_factor;
    sv.tokens_file = defaults.tokens_file;
    sv.tokens_offset = defaults.tokens_offset;
    sv.prefill_chunk = defaults.prefill_chunk;
    sv.max_seq_len = defaults.max_seq_len;
    sv.max_num_batched_tokens = defaults.max_num_batched_tokens;
    sv.prefill_decode_interval = defaults.prefill_decode_interval;
    sv.prefix_cache = defaults.prefix_cache;
    sv.mtp_drafts = defaults.mtp_drafts;
    sv.mtp_window = defaults.mtp_window;
    sv.mtp_sink = defaults.mtp_sink;
    sv.ngram = defaults.ngram;
    sv.ngram_drafts = defaults.ngram_drafts;
    sv.ngram_min_match = defaults.ngram_min_match;
    sv.ngram_max_match = defaults.ngram_max_match;
    sv.dflash2_model_dir = defaults.dflash2_model_dir;
    sv.dflash2_drafts = defaults.dflash2_drafts;
    sv.dflash2_adaptive = defaults.dflash2_adaptive;
    sv.dflash2_max_sessions = defaults.dflash2_max_sessions;
    sv.dfly_dir = defaults.dfly_dir;
    sv.dfly_drafts = defaults.dfly_drafts;
    sv.dfly_adaptive = defaults.dfly_adaptive;
    sv.spec_verify_budget = defaults.spec_verify_budget;
    sv.spec_budget_policy = defaults.spec_budget_policy;

    if (obj.contains("mode")) {
        if (!obj["mode"].is_string() ||
            !parse_serve_mode(obj["mode"].get<std::string>(), sv.mode)) {
            error = ctx + " (serve): invalid 'mode' (expected ar | mtp | dflash2 | dfly2)";
            return false;
        }
    }
    const char* conc_key = obj.contains("concurrencies") ? "concurrencies"
                         : (obj.contains("concurrency") ? "concurrency" : nullptr);
    if (conc_key != nullptr) {
        if (!json_get_concurrencies(obj[conc_key], sv.concurrencies)) {
            error = ctx + " (serve): invalid '" + conc_key + "' (expected 1..64)";
            return false;
        }
    }
    const char* pt_key = obj.contains("prompt_tokens") ? "prompt_tokens"
                       : (obj.contains("prompt_len") ? "prompt_len" : nullptr);
    if (pt_key != nullptr) {
        if (!json_get_int(obj[pt_key], sv.prompt_tokens) || sv.prompt_tokens < 0) {
            error = ctx + " (serve): invalid '" + pt_key + "'";
            return false;
        }
        sv.prompt_tokens_explicit = true;
    }
    const char* gen_key = obj.contains("max_new_tokens") ? "max_new_tokens"
                        : (obj.contains("gen") ? "gen" : nullptr);
    if (gen_key != nullptr) {
        if (!json_get_int(obj[gen_key], sv.max_new_tokens) || sv.max_new_tokens < 1) {
            error = ctx + " (serve): invalid '" + gen_key + "'";
            return false;
        }
    }
    const char* pf_key = obj.contains("prompt_file") ? "prompt_file"
                       : (obj.contains("input_ids_file") ? "input_ids_file" : nullptr);
    if (pf_key != nullptr) {
        if (!obj[pf_key].is_string()) {
            error = ctx + " (serve): '" + pf_key + "' must be a string";
            return false;
        }
        sv.prompt_file = obj[pf_key].get<std::string>();
        if (!sv.prompt_tokens_explicit) sv.prompt_tokens = 0;
    }
    const char* tf_key = obj.contains("tokens_file") ? "tokens_file"
                       : (obj.contains("token_file") ? "token_file" : nullptr);
    if (tf_key != nullptr) {
        if (!obj[tf_key].is_string()) {
            error = ctx + " (serve): '" + tf_key + "' must be a string";
            return false;
        }
        sv.tokens_file = obj[tf_key].get<std::string>();
    }
    if (obj.contains("tokens_offset")) {
        if (!json_get_int(obj["tokens_offset"], sv.tokens_offset) || sv.tokens_offset < 0) {
            error = ctx + " (serve): invalid 'tokens_offset'";
            return false;
        }
    }
    if (sv.prompt_tokens == 0 && sv.prompt_file.empty()) {
        error = ctx + " (serve): prompt_tokens=0 requires prompt_file";
        return false;
    }
    if (obj.contains("unique_prompts")) {
        if (!json_get_bool(obj["unique_prompts"], sv.unique_prompts)) {
            error = ctx + " (serve): invalid 'unique_prompts'";
            return false;
        }
    }
    if (obj.contains("warmup")) {
        if (!json_get_int(obj["warmup"], sv.warmup) || sv.warmup < 0) {
            error = ctx + " (serve): invalid 'warmup'";
            return false;
        }
    }
    const char* rep_key = obj.contains("repeats") ? "repeats"
                        : (obj.contains("runs") ? "runs" : nullptr);
    if (rep_key != nullptr) {
        if (!json_get_int(obj[rep_key], sv.repeats) || sv.repeats < 1) {
            error = ctx + " (serve): invalid '" + rep_key + "'";
            return false;
        }
    }
    if (obj.contains("min_tok_s_per_user")) {
        if (!json_get_double(obj["min_tok_s_per_user"], sv.min_tok_s_per_user)) {
            error = ctx + " (serve): invalid 'min_tok_s_per_user'";
            return false;
        }
    }
    if (obj.contains("temperature")) {
        double t = 0.0;
        if (!json_get_double(obj["temperature"], t) || t < 0.0) {
            error = ctx + " (serve): invalid 'temperature'";
            return false;
        }
        sv.temperature = static_cast<float>(t);
    }
    if (obj.contains("top_p")) {
        double p = 1.0;
        if (!json_get_double(obj["top_p"], p) || !(p > 0.0 && p <= 1.0)) {
            error = ctx + " (serve): invalid 'top_p'";
            return false;
        }
        sv.top_p = static_cast<float>(p);
    }
    if (obj.contains("top_k")) {
        if (!json_get_int(obj["top_k"], sv.top_k) || sv.top_k < 0) {
            error = ctx + " (serve): invalid 'top_k'";
            return false;
        }
    }
    if (obj.contains("seed")) {
        if (!json_get_u64(obj["seed"], sv.seed)) {
            error = ctx + " (serve): invalid 'seed'";
            return false;
        }
    }
    if (obj.contains("ignore_eos")) {
        if (!json_get_bool(obj["ignore_eos"], sv.ignore_eos)) {
            error = ctx + " (serve): invalid 'ignore_eos'";
            return false;
        }
    }
    if (obj.contains("prefill_chunk")) {
        if (!json_get_int(obj["prefill_chunk"], sv.prefill_chunk) || sv.prefill_chunk < 0) {
            error = ctx + " (serve): invalid 'prefill_chunk'";
            return false;
        }
    }
    if (obj.contains("max_seq_len")) {
        if (!json_get_int(obj["max_seq_len"], sv.max_seq_len) || sv.max_seq_len < 0) {
            error = ctx + " (serve): invalid 'max_seq_len'";
            return false;
        }
    }
    if (obj.contains("max_num_batched_tokens")) {
        if (!json_get_int(obj["max_num_batched_tokens"], sv.max_num_batched_tokens) ||
            sv.max_num_batched_tokens < 1) {
            error = ctx + " (serve): invalid 'max_num_batched_tokens'";
            return false;
        }
    }
    if (obj.contains("prefill_decode_interval")) {
        if (!json_get_int(obj["prefill_decode_interval"], sv.prefill_decode_interval) ||
            sv.prefill_decode_interval < 0) {
            error = ctx + " (serve): invalid 'prefill_decode_interval'";
            return false;
        }
    }
    if (obj.contains("prefix_cache")) {
        if (!json_get_bool(obj["prefix_cache"], sv.prefix_cache)) {
            error = ctx + " (serve): invalid 'prefix_cache'";
            return false;
        }
    }
    if (obj.contains("mtp_drafts")) {
        if (!json_get_int(obj["mtp_drafts"], sv.mtp_drafts) ||
            sv.mtp_drafts < 0 || sv.mtp_drafts > 16) {
            error = ctx + " (serve): invalid 'mtp_drafts' (expected 0..16)";
            return false;
        }
    }
    if (obj.contains("mtp_window")) {
        if (!json_get_int(obj["mtp_window"], sv.mtp_window) || sv.mtp_window < 0) {
            error = ctx + " (serve): invalid 'mtp_window'";
            return false;
        }
    }
    if (obj.contains("mtp_sink")) {
        if (!json_get_int(obj["mtp_sink"], sv.mtp_sink) || sv.mtp_sink < 0) {
            error = ctx + " (serve): invalid 'mtp_sink'";
            return false;
        }
    }
    if (obj.contains("ngram")) {
        bool flag = false;
        if (!json_get_bool(obj["ngram"], flag)) {
            error = ctx + " (serve): invalid 'ngram'";
            return false;
        }
        sv.ngram = flag;
    }
    if (obj.contains("ngram_drafts")) {
        if (!json_get_int(obj["ngram_drafts"], sv.ngram_drafts) ||
            sv.ngram_drafts < 1 || sv.ngram_drafts > 32) {
            error = ctx + " (serve): invalid 'ngram_drafts'";
            return false;
        }
    }
    if (obj.contains("ngram_min_match")) {
        if (!json_get_int(obj["ngram_min_match"], sv.ngram_min_match) || sv.ngram_min_match < 0) {
            error = ctx + " (serve): invalid 'ngram_min_match'";
            return false;
        }
    }
    if (obj.contains("ngram_max_match")) {
        if (!json_get_int(obj["ngram_max_match"], sv.ngram_max_match) || sv.ngram_max_match < 1) {
            error = ctx + " (serve): invalid 'ngram_max_match'";
            return false;
        }
    }
    const char* df2_key = obj.contains("dflash2_model_dir") ? "dflash2_model_dir"
                        : (obj.contains("dflash2_dir") ? "dflash2_dir" : nullptr);
    if (df2_key != nullptr) {
        if (!obj[df2_key].is_string()) {
            error = ctx + " (serve): '" + df2_key + "' must be a string";
            return false;
        }
        sv.dflash2_model_dir = obj[df2_key].get<std::string>();
    }
    if (obj.contains("dflash2_drafts")) {
        if (!json_get_int(obj["dflash2_drafts"], sv.dflash2_drafts) ||
            sv.dflash2_drafts < 1 || sv.dflash2_drafts > 15) {
            error = ctx + " (serve): invalid 'dflash2_drafts' (expected 1..15)";
            return false;
        }
    }
    if (obj.contains("dflash2_adaptive")) {
        if (!json_get_bool(obj["dflash2_adaptive"], sv.dflash2_adaptive)) {
            error = ctx + " (serve): invalid 'dflash2_adaptive'";
            return false;
        }
    }
    if (obj.contains("dflash2_max_sessions")) {
        if (!json_get_int(obj["dflash2_max_sessions"], sv.dflash2_max_sessions) ||
            sv.dflash2_max_sessions < 0) {
            error = ctx + " (serve): invalid 'dflash2_max_sessions'";
            return false;
        }
    }
    if (obj.contains("dfly_dir")) {
        if (!obj["dfly_dir"].is_string()) {
            error = ctx + " (serve): 'dfly_dir' must be a string";
            return false;
        }
        sv.dfly_dir = obj["dfly_dir"].get<std::string>();
    }
    if (obj.contains("dfly_drafts")) {
        if (!json_get_int(obj["dfly_drafts"], sv.dfly_drafts) ||
            (sv.dfly_drafts != 0 && (sv.dfly_drafts < 2 || sv.dfly_drafts > 5))) {
            error = ctx + " (serve): invalid 'dfly_drafts' (expected 0 or 2..5)";
            return false;
        }
    }
    if (obj.contains("dfly_adaptive")) {
        if (!json_get_bool(obj["dfly_adaptive"], sv.dfly_adaptive)) {
            error = ctx + " (serve): invalid 'dfly_adaptive'";
            return false;
        }
    }
    if (obj.contains("spec_verify_budget")) {
        if (!json_get_int(obj["spec_verify_budget"], sv.spec_verify_budget) ||
            sv.spec_verify_budget < 0 || sv.spec_verify_budget > 8192) {
            error = ctx + " (serve): invalid 'spec_verify_budget' (expected 0..8192)";
            return false;
        }
    }
    if (obj.contains("spec_budget_policy")) {
        if (!obj["spec_budget_policy"].is_string() ||
            !shelf::runtime::parse_spec_budget_policy(
                obj["spec_budget_policy"].get<std::string>(), sv.spec_budget_policy)) {
            error = ctx + " (serve): invalid 'spec_budget_policy' (expected auto | concentrate | balanced)";
            return false;
        }
    }
    out.serve = std::move(sv);
    return true;
}

bool parse_shorthand_to_json(const std::string& raw, json& out, std::string& error) {
    if (raw.empty()) {
        error = "empty --case specification";
        return false;
    }
    const auto start = raw.find_first_not_of(" \r\n\t");
    if (start != std::string::npos && raw[start] == '{') {
        return parse_json(raw, "invalid --case JSON", out, error);
    }

    const std::size_t colon = raw.find(':');
    const std::string kind = colon == std::string::npos ? raw : raw.substr(0, colon);
    if (kind.empty()) {
        error = "missing case kind in --case specification";
        return false;
    }
    out = json::object();
    out["kind"] = kind;
    if (colon == std::string::npos) return true;

    const std::string rest = raw.substr(colon + 1);
    if (rest.empty() || rest.front() == ',' || rest.back() == ',' ||
        rest.find(",,") != std::string::npos) {
        error = "empty --case key=value pair";
        return false;
    }
    std::size_t pos = 0;
    while (pos < rest.size()) {
        const std::size_t comma = rest.find(',', pos);
        const std::string item = rest.substr(
            pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (!item.empty()) {
            const std::size_t eq = item.find('=');
            if (eq == std::string::npos || eq == 0) {
                error = "invalid --case key=value pair: " + item;
                return false;
            }
            const std::string key = item.substr(0, eq);
            const std::string val = item.substr(eq + 1);
            if (out.contains(key)) {
                error = "duplicate option '" + key + "' in --case";
                return false;
            }
            static const std::set<std::string> kStringKeys = {
                "name", "mode", "kv_cache_dtype", "rope_factor",
                "tokens_file", "token_file", "prompt_file", "input_ids_file",
                "decode_backend", "output", "perf_stats_output", "loop_gate",
                "dump", "dump_logits", "compare", "reference_logits",
                "dflash2_model_dir", "dflash2_dir", "dfly_dir", "spec_budget_policy"
            };
            static const std::set<std::string> kBoolKeys = {
                "ple_prefetch", "compute_logits", "same_suffix", "dump_prefill",
                "unique_prompts", "ignore_eos", "prefix_cache", "ngram",
                "dflash2_adaptive", "dfly_adaptive"
            };
            static const std::set<std::string> kDoubleKeys = {
                "loop_cd_alpha", "min_tok_s_per_user", "temperature", "top_p"
            };
            if (key == "concurrencies") {
                std::vector<int> list;
                if (!parse_int_list_string(val, list)) {
                    error = "invalid concurrencies list: " + val;
                    return false;
                }
                out[key] = list;
            } else if (kStringKeys.count(key)) {
                out[key] = val;
            } else if (kBoolKeys.count(key)) {
                bool b = false;
                if (!parse_bool_strict(val, b)) {
                    error = "invalid boolean value for '" + key + "': " + val;
                    return false;
                }
                out[key] = b;
            } else if (kDoubleKeys.count(key)) {
                double d = 0.0;
                if (!parse_double_strict(val, d)) {
                    error = "invalid numeric value for '" + key + "': " + val;
                    return false;
                }
                out[key] = d;
            } else {
                int iv = 0;
                if (parse_int_strict(val, iv)) {
                    out[key] = iv;
                } else {
                    out[key] = val;
                }
            }
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return true;
}

}

const char* suite_case_kind_name(SuiteCaseKind kind) noexcept {
    switch (kind) {
        case SuiteCaseKind::Pp: return "pp";
        case SuiteCaseKind::Tg: return "tg";
        case SuiteCaseKind::Batch: return "batch";
        case SuiteCaseKind::Quality: return "quality";
        case SuiteCaseKind::Serve: return "serve";
    }
    return "unknown";
}

const char* serve_mode_name(ServeMode mode) noexcept {
    switch (mode) {
        case ServeMode::Ar: return "ar";
        case ServeMode::Mtp: return "mtp";
        case ServeMode::DFlash2: return "dflash2";
        case ServeMode::DFly2: return "dfly2";
    }
    return "unknown";
}

bool parse_serve_mode(const std::string& raw, ServeMode& out) noexcept {
    if (raw == "ar") {
        out = ServeMode::Ar;
        return true;
    }
    if (raw == "mtp") {
        out = ServeMode::Mtp;
        return true;
    }
    if (raw == "dflash2") {
        out = ServeMode::DFlash2;
        return true;
    }
    if (raw == "dfly2") {
        out = ServeMode::DFly2;
        return true;
    }
    return false;
}

std::string sha256_hex(const void* data, std::size_t size) {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    const auto* bytes = static_cast<const uint8_t*>(data);
    std::size_t offset = 0;
    while (offset + 64u <= size) {
        sha256_transform(state, bytes + offset);
        offset += 64u;
    }
    uint8_t tail[128] = {};
    const std::size_t rem = size - offset;
    if (rem > 0u) std::memcpy(tail, bytes + offset, rem);
    tail[rem] = 0x80u;
    const std::size_t pad_blocks = rem >= 56u ? 2u : 1u;
    const uint64_t bit_len = static_cast<uint64_t>(size) * 8ull;
    const std::size_t len_pos = pad_blocks * 64u - 8u;
    for (int i = 0; i < 8; ++i) {
        tail[len_pos + static_cast<std::size_t>(i)] =
            static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xffu);
    }
    for (std::size_t b = 0; b < pad_blocks; ++b) {
        sha256_transform(state, tail + b * 64u);
    }
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64u, '0');
    for (int i = 0; i < 8; ++i) {
        const uint32_t v = state[i];
        for (int n = 0; n < 8; ++n) {
            out[static_cast<std::size_t>(i * 8 + n)] = kHex[(v >> (28 - 4 * n)) & 0xfu];
        }
    }
    return out;
}

std::string format_token_ids_for_hash(const std::vector<std::vector<int32_t>>& lanes) {
    std::string out;
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        if (i != 0u) out.push_back('\n');
        const auto& ids = lanes[i];
        for (std::size_t j = 0; j < ids.size(); ++j) {
            if (j != 0u) out.push_back(',');
            out += std::to_string(ids[j]);
        }
    }
    return out;
}

std::string hash_token_ids_sha256(const std::vector<std::vector<int32_t>>& lanes) {
    const std::string encoded = format_token_ids_for_hash(lanes);
    return sha256_hex(encoded.data(), encoded.size());
}

void print_suite_usage(FILE* out) {
    std::fprintf(out,
        "Usage: shelf-bench suite [options]\n"
        "  --model-dir PATH             model directory (required via CLI or JSON spec)\n"
        "  --spec PATH                  JSON manifest file path (or - for stdin)\n"
        "  --case SPEC                  inline case as JSON object or kind:k=v,... (repeatable)\n"
        "  --json-out PATH              write structured JSON report to PATH (default stdout; - for stdout)\n"
        "  --device LIST                comma separated GPUs, one per TP * EP rank (default 0; e.g. --device 0,1)\n"
        "  --tensor-parallel N          tensor parallel degree 1 | 2 | 4 (default 1)\n"
        "  --expert-parallel N          expert parallel degree 1 | 2 | 4 (default 1, alias --ep)\n"
        "  --backbone-tp N              backbone TP degree within EP stage 0 | 1 | 2 (default 0 = auto)\n"
        "  --arena-gib N                VRAM arena limit in GiB or auto (default auto = free VRAM minus 1.125 GiB)\n"
        "  --page-tokens N              default KV page size in tokens (default 16)\n"
        "  --kv-cache-dtype SPEC        default KV cache dtype: bf16|fp8|rotg4[:FORMAT] (default bf16)\n"
        "  --kv-vram-tokens N           cap RotG4 VRAM KV tokens and offload older pages to Host L2 (default 0 = full VRAM)\n"
        "  --kv-vram-sink-tokens N      leading sink tokens kept resident in VRAM when L2 offload is active (default 512)\n"
        "  --kv-l2-cache-mb MODE        far VRAM 8-way LRU cache for L2 Host KV: auto | 0 | N (default auto)\n"
        "  --rope-factor FACTOR         default RoPE scaling: auto | 1 | 2 | 4 (default auto)\n"
        "  --prefill-chunk N            default prefill chunk size (default 0 = auto)\n"
        "  --max-seq-len N              default max sequence length for serve cases (default 0 = auto)\n"
        "  --max-num-batched-tokens N   default max batched tokens for serve cases (default 2048)\n"
        "  --max-concurrent-requests N  default max concurrent requests for serve cases (default 0 = auto)\n"
        "  --prefill-decode-interval N  prefill chunks per decode step for serve cases (default 1)\n"
        "  --prefix-cache 0|1           default prefix cache enable for serve cases (default 1)\n"
        "  --ple-dir PATH               optional PLE table directory override\n"
        "  --tokens-file PATH           default PSKLDTOK corpus file for cases\n"
        "  --tokens-offset N            default corpus offset (default 0)\n"
        "  --decode-backend TYPE        default decode backend: hip (default hip)\n"
        "  --mtp                        preload MTP drafter weights for single-load serve cases\n"
        "  --mtp-dir PATH               external MTP drafter weights directory\n"
        "  --mtp-drafts N               default MTP draft token count (default 0 = model default)\n"
        "  --mtp-window N               default MTP drafter attention window (default 4096)\n"
        "  --mtp-sink N                 default MTP drafter sink tokens (default 64)\n"
        "  --ngram                      enable online n-gram speculation by default\n"
        "  --no-ngram                   disable online n-gram speculation by default\n"
        "  --ngram-drafts N             default online n-gram draft count (default 15)\n"
        "  --ngram-min-match N          default online n-gram minimum match length (default 0 = auto)\n"
        "  --ngram-max-match N          default online n-gram maximum match length (default 32)\n"
        "  --dflash2-model-dir PATH     default DFlash2 drafter model directory\n"
        "  --dflash2-drafts N           default DFlash2 draft token count (default 7)\n"
        "  --dflash2-adaptive           enable DFlash2 adaptive K by default (default ON)\n"
        "  --no-dflash2-adaptive        disable DFlash2 adaptive K by default (use fixed K)\n"
        "  --dflash2-max-sessions N     default max DFlash2 concurrent sessions (default 0 = auto)\n"
        "  --engram-dir PATH            Hy4-Flash Engram directory\n"
        "  --placement PATH             Hy4-Flash multi-GPU expert placement JSON\n"
        "  --dfly-dir PATH              Hy4-Flash DFly2 drafter model directory\n"
        "  --dfly-drafts N              default Hy4-Flash DFly2 draft count 2..5 (default 0 = default 4)\n"
        "  --dfly-adaptive              enable Hy4-Flash DFly2 adaptive K by default\n"
        "  --spec-verify-budget N       default speculative verify row budget sum(1 + K_i) <= N (default 0 = auto)\n"
        "  --spec-budget-policy MODE    default speculative budget policy: auto | concentrate | balanced (default auto)\n"
        "  --kv-pool-tokens N           Hy4-Flash paged KV pool token capacity (default 0 = auto)\n"
        "  --moe-cpu                    use AVX2 cold experts (single GPU, EXL3)\n"
        "  --moe-host-experts N         routed experts per layer kept in host memory (default 0)\n"
        "  --moe-cache-swap-budget N    expert cache swap budget (default 96)\n"
        "  --moe-cache-min-gain N       minimum frequency gain to swap (default 150)\n"
        "  --moe-cache-rebalance-steps N  rebalance interval in steps (default 4)\n"
        "  --moe-cache-rebalance-routes N  rebalance interval in routes (0 = auto)\n"
        "  --moe-cache-decay N          halve expert frequency at this count (default 4096)\n"
        "  --moe-cache-log-interval N   expert cache hit-rate log interval (default 64)\n"
        "  --moe-cache-oracle 0|1       log cache oracle decisions (default 0)\n"
        "  --ple-hot-cache-gib N        pinned host block cache for PLE (default 0)\n"
        "  --ple-prefault 0|1           prefault mmap PLE table on load when RAM allows (default 1)\n"
        "  --lm-head-int8 0|1           quantize the BF16 lm head to INT8 W32 on load (default 1)\n"
        "  --pcie-frac F                share of PCIe the runtime may use (default 0.25)\n"
        "  --pcie-gbps F                assumed PCIe bandwidth in GB/s (default 25)\n"
        "  --loop-adapter PATH          retrofitted looped Qwen adapter safetensors or directory\n"
        "  --loop-depth T               default recurrent middle-layer loop passes T >= 1\n"
        "  --loop-gate MODE             default LoopCD-Hidden gate: think | always | off (default think)\n"
        "  --loop-cd-alpha F            default LoopCD-Hidden extrapolation alpha (< 0 = auto)\n");
}

bool parse_suite_cli(int argc, char** argv, SuiteOptions& opts,
                     bool& help_requested, std::string& error) {
    help_requested = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        std::string key = arg;
        std::string value;
        bool has_value = false;
        const std::size_t eq = arg.find('=');
        if (eq != std::string::npos) {
            key = arg.substr(0, eq);
            value = arg.substr(eq + 1);
            has_value = true;
        }
        auto need_value = [&](std::string& out) -> bool {
            if (has_value) {
                out = value;
                return true;
            }
            if (i + 1 >= argc) {
                error = "missing value for " + key;
                return false;
            }
            out = argv[++i];
            return true;
        };
        auto record_u32_env = [&](const char* env_name) -> bool {
            std::string raw;
            if (!need_value(raw)) return false;
            uint32_t parsed = 0;
            if (!parse_u32_strict(raw, parsed)) {
                error = "invalid value for " + key;
                return false;
            }
            opts.env_overrides.emplace_back(env_name, raw);
            return true;
        };
        auto record_pos_double_env = [&](const char* env_name) -> bool {
            std::string raw;
            if (!need_value(raw)) return false;
            double parsed = 0.0;
            if (!parse_double_strict(raw, parsed) || parsed <= 0.0) {
                error = "invalid value for " + key;
                return false;
            }
            opts.env_overrides.emplace_back(env_name, raw);
            return true;
        };

        if (key == "-h" || key == "--help") {
            help_requested = true;
            return true;
        } else if (key == "--model-dir") {
            if (!need_value(opts.model_dir)) return false;
            opts.cli_set.model_dir = true;
        } else if (key == "--spec") {
            if (!opts.spec_path.empty()) {
                error = "--spec can only be specified once";
                return false;
            }
            if (!need_value(opts.spec_path) || opts.spec_path.empty()) {
                error = "--spec requires a path or -";
                return false;
            }
        } else if (key == "--case") {
            std::string raw;
            if (!need_value(raw)) return false;
            opts.cli_cases.push_back(std::move(raw));
        } else if (key == "--json-out") {
            if (!need_value(opts.json_out) || opts.json_out.empty()) {
                error = "--json-out requires a path or -";
                return false;
            }
        } else if (key == "--device") {
            std::string raw;
            if (!need_value(raw) || !parse_devices_string(raw, opts.devices)) {
                if (error.empty()) error = "invalid --device";
                return false;
            }
            opts.cli_set.devices = true;
        } else if (key == "--tensor-parallel" || key == "--tp") {
            std::string raw;
            if (!need_value(raw) || !parse_int_strict(raw, opts.tp) ||
                (opts.tp != 1 && opts.tp != 2 && opts.tp != 4)) {
                if (error.empty()) error = "invalid --tensor-parallel (expected 1, 2 or 4)";
                return false;
            }
            opts.cli_set.tp = true;
        } else if (key == "--expert-parallel" || key == "--ep") {
            std::string raw;
            if (!need_value(raw) || !parse_int_strict(raw, opts.ep) ||
                (opts.ep != 1 && opts.ep != 2 && opts.ep != 4)) {
                if (error.empty()) error = "invalid --expert-parallel (expected 1, 2 or 4)";
                return false;
            }
            opts.cli_set.ep = true;
        } else if (key == "--backbone-tp") {
            std::string raw;
            if (!need_value(raw) || !parse_int_strict(raw, opts.backbone_tp) ||
                (opts.backbone_tp != 0 && opts.backbone_tp != 1 && opts.backbone_tp != 2)) {
                if (error.empty()) error = "invalid --backbone-tp (expected 0, 1 or 2)";
                return false;
            }
            opts.cli_set.backbone_tp = true;
        } else if (key == "--arena-gib") {
            std::string raw;
            if (!need_value(raw)) return false;
            if (raw == "auto") {
                opts.arena_auto = true;
                opts.arena_gib = 0.0;
            } else if (!parse_double_strict(raw, opts.arena_gib) || !valid_arena_gib(opts.arena_gib)) {
                error = "invalid --arena-gib (expected N or auto)";
                return false;
            } else {
                opts.arena_auto = false;
            }
            opts.cli_set.arena_gib = true;
        } else if (key == "--page-tokens") {
            std::string raw;
            if (!need_value(raw) || !parse_int_strict(raw, opts.page_tokens) || opts.page_tokens < 1) {
                if (error.empty()) error = "invalid --page-tokens";
                return false;
            }
            opts.cli_set.page_tokens = true;
        } else if (key == "--kv-cache-dtype") {
            std::string raw;
            if (!need_value(raw)) return false;
            shelf::kernel::KVCacheDType dtype = shelf::kernel::KVCacheDType::BF16;
            if (!parse_kv_cache_dtype(raw, dtype, opts.rotg4_format)) {
                error = "invalid --kv-cache-dtype: " + raw;
                return false;
            }
            opts.kv_cache_dtype = raw;
            opts.cli_set.kv_cache_dtype = true;
        } else if (key == "--kv-vram-tokens") {
            std::string raw;
            if (!need_value(raw) || !parse_u32_strict(raw, opts.kv_vram_tokens)) {
                if (error.empty()) error = "invalid --kv-vram-tokens";
                return false;
            }
            opts.cli_set.kv_vram_tokens = true;
        } else if (key == "--kv-vram-sink-tokens") {
            std::string raw;
            if (!need_value(raw) || !parse_u32_strict(raw, opts.kv_vram_sink_tokens) ||
                opts.kv_vram_sink_tokens >= shelf::state::kDefaultVramSinkTokens) {
                if (error.empty()) error = "invalid --kv-vram-sink-tokens";
                return false;
            }
            opts.cli_set.kv_vram_sink_tokens = true;
        } else if (key == "--kv-l2-cache-mb") {
            std::string raw;
            if (!need_value(raw) ||
                !shelf::state::parse_kv_l2_cache_mb(raw.c_str(), opts.kv_l2_cache)) {
                if (error.empty()) error = "invalid --kv-l2-cache-mb (expected auto, 0, or positive MiB)";
                return false;
            }
            opts.cli_set.kv_l2_cache = true;
        } else if (key == "--rope-factor") {
            std::string raw;
            if (!need_value(raw) || !valid_rope_factor(raw)) {
                if (error.empty()) error = "invalid --rope-factor (expected auto | 1 | 2 | 4)";
                return false;
            }
            opts.rope_factor = raw;
            opts.cli_set.rope_factor = true;
        } else if (key == "--prefill-chunk") {
            std::string raw;
            if (!need_value(raw) || !parse_int_strict(raw, opts.prefill_chunk) || opts.prefill_chunk < 0) {
                if (error.empty()) error = "invalid --prefill-chunk";
                return false;
            }
            opts.cli_set.prefill_chunk = true;
        } else if (key == "--max-seq-len") {
            std::string raw;
            if (!need_value(raw) || !parse_int_strict(raw, opts.max_seq_len) || opts.max_seq_len < 0) {
                if (error.empty()) error = "invalid --max-seq-len";
                return false;
            }
            opts.cli_set.max_seq_len = true;
        } else if (key == "--max-num-batched-tokens") {
            std::string raw;
            if (!need_value(raw) || !parse_int_strict(raw, opts.max_num_batched_tokens) ||
                opts.max_num_batched_tokens < 1) {
                if (error.empty()) error = "invalid --max-num-batched-tokens";
                return false;
            }
            opts.cli_set.max_num_batched_tokens = true;
        } else if (key == "--max-concurrent-requests") {
            std::string raw;
            if (!need_value(raw) || !parse_int_strict(raw, opts.max_concurrent_requests) ||
                opts.max_concurrent_requests < 0 || opts.max_concurrent_requests > 64) {
                if (error.empty()) error = "invalid --max-concurrent-requests (expected 0..64)";
                return false;
            }
            opts.cli_set.max_concurrent_requests = true;
        } else if (key == "--prefill-decode-interval") {
            std::string raw;
            if (!need_value(raw) || !parse_int_strict(raw, opts.prefill_decode_interval) ||
                opts.prefill_decode_interval < 0) {
                if (error.empty()) error = "invalid --prefill-decode-interval";
                return false;
            }
            opts.cli_set.prefill_decode_interval = true;
        } else if (key == "--prefix-cache") {
            std::string raw;
            if (!need_value(raw) || !parse_bool_strict(raw, opts.prefix_cache)) {
                if (error.empty()) error = "invalid --prefix-cache (expected 0 or 1)";
                return false;
            }
            opts.cli_set.prefix_cache = true;
        } else if (key == "--ple-dir") {
            if (!need_value(opts.ple_dir)) return false;
            opts.cli_set.ple_dir = true;
        } else if (key == "--tokens-file") {
            if (!need_value(opts.tokens_file)) return false;
            opts.cli_set.tokens_file = true;
        } else if (key == "--tokens-offset") {
            std::string raw;
            if (!need_value(raw) || !parse_int_strict(raw, opts.tokens_offset) || opts.tokens_offset < 0) {
                if (error.empty()) error = "invalid --tokens-offset";
                return false;
            }
            opts.cli_set.tokens_offset = true;
        } else if (key == "--decode-backend") {
            std::string raw;
            if (!need_value(raw) ||
                !shelf::runtime::parse_decode_backend(raw.c_str(), &opts.decode_backend)) {
                if (error.empty()) error = "invalid --decode-backend";
                return false;
            }
            opts.cli_set.decode_backend = true;
        } else if (key == "--mtp") {
            if (has_value) {
                if (!parse_bool_strict(value, opts.mtp)) {
                    error = "invalid --mtp";
                    return false;
                }
            } else {
                opts.mtp = true;
            }
            opts.cli_set.mtp = true;
        } else if (key == "--mtp-dir") {
            if (!need_value(opts.mtp_dir)) return false;
            opts.cli_set.mtp_dir = true;
        } else if (key == "--mtp-drafts") {
            std::string raw;
            if (!need_value(raw) || !parse_int_strict(raw, opts.mtp_drafts) ||
                opts.mtp_drafts < 0 || opts.mtp_drafts > 16) {
                if (error.empty()) error = "invalid --mtp-drafts (expected 0..16)";
                return false;
            }
            opts.cli_set.mtp_drafts = true;
        } else if (key == "--mtp-window") {
            std::string raw;
            if (!need_value(raw) || !parse_int_strict(raw, opts.mtp_window) || opts.mtp_window < 0) {
                if (error.empty()) error = "invalid --mtp-window";
                return false;
            }
            opts.cli_set.mtp_window = true;
        } else if (key == "--mtp-sink") {
            std::string raw;
            if (!need_value(raw) || !parse_int_strict(raw, opts.mtp_sink) || opts.mtp_sink < 0) {
                if (error.empty()) error = "invalid --mtp-sink";
                return false;
            }
            opts.cli_set.mtp_sink = true;
        } else if (key == "--ngram") {
            opts.ngram = true;
            opts.cli_set.ngram = true;
        } else if (key == "--no-ngram") {
            opts.ngram = false;
            opts.cli_set.ngram = true;
        } else if (key == "--ngram-drafts") {
            std::string raw;
            if (!need_value(raw) || !parse_int_strict(raw, opts.ngram_drafts) ||
                opts.ngram_drafts < 1 || opts.ngram_drafts > 32) {
                if (error.empty()) error = "invalid --ngram-drafts";
                return false;
            }
            opts.cli_set.ngram_drafts = true;
        } else if (key == "--ngram-min-match") {
            std::string raw;
            if (!need_value(raw) || !parse_int_strict(raw, opts.ngram_min_match) ||
                opts.ngram_min_match < 0) {
                if (error.empty()) error = "invalid --ngram-min-match";
                return false;
            }
            opts.cli_set.ngram_min_match = true;
        } else if (key == "--ngram-max-match") {
            std::string raw;
            if (!need_value(raw) || !parse_int_strict(raw, opts.ngram_max_match) ||
                opts.ngram_max_match < 1) {
                if (error.empty()) error = "invalid --ngram-max-match";
                return false;
            }
            opts.cli_set.ngram_max_match = true;
        } else if (key == "--dflash2-model-dir") {
            if (!need_value(opts.dflash2_model_dir)) return false;
            opts.cli_set.dflash2_model_dir = true;
        } else if (key == "--dflash2-drafts") {
            std::string raw;
            if (!need_value(raw) || !parse_int_strict(raw, opts.dflash2_drafts) ||
                opts.dflash2_drafts < 1 || opts.dflash2_drafts > 15) {
                if (error.empty()) error = "invalid --dflash2-drafts (expected 1..15)";
                return false;
            }
            opts.cli_set.dflash2_drafts = true;
        } else if (key == "--dflash2-adaptive" || key == "--no-dflash2-adaptive") {
            bool enabled = key == "--dflash2-adaptive";
            if (has_value && (!enabled || !parse_bool_strict(value, enabled))) {
                error = "invalid " + key;
                return false;
            }
            if (opts.cli_set.dflash2_adaptive && opts.dflash2_adaptive != enabled) {
                error = "conflicting DFlash2 adaptive options";
                return false;
            }
            opts.dflash2_adaptive = enabled;
            opts.cli_set.dflash2_adaptive = true;
        } else if (key == "--dflash2-max-sessions") {
            std::string raw;
            if (!need_value(raw) || !parse_int_strict(raw, opts.dflash2_max_sessions) ||
                opts.dflash2_max_sessions < 0) {
                if (error.empty()) error = "invalid --dflash2-max-sessions";
                return false;
            }
            opts.cli_set.dflash2_max_sessions = true;
        } else if (key == "--engram-dir") {
            if (!need_value(opts.engram_dir)) return false;
            opts.cli_set.engram_dir = true;
        } else if (key == "--placement") {
            if (!need_value(opts.placement)) return false;
            opts.cli_set.placement = true;
        } else if (key == "--dfly-dir") {
            if (!need_value(opts.dfly_dir)) return false;
            opts.cli_set.dfly_dir = true;
        } else if (key == "--dfly-drafts") {
            std::string raw;
            if (!need_value(raw) || !parse_int_strict(raw, opts.dfly_drafts) ||
                (opts.dfly_drafts != 0 && (opts.dfly_drafts < 2 || opts.dfly_drafts > 5))) {
                if (error.empty()) error = "invalid --dfly-drafts (expected 0 or 2..5)";
                return false;
            }
            opts.cli_set.dfly_drafts = true;
        } else if (key == "--dfly-adaptive") {
            if (has_value) {
                if (!parse_bool_strict(value, opts.dfly_adaptive)) {
                    error = "invalid --dfly-adaptive";
                    return false;
                }
            } else {
                opts.dfly_adaptive = true;
            }
            opts.cli_set.dfly_adaptive = true;
        } else if (key == "--spec-verify-budget") {
            std::string raw;
            if (!need_value(raw) || !parse_int_strict(raw, opts.spec_verify_budget) ||
                opts.spec_verify_budget < 0 || opts.spec_verify_budget > 8192) {
                if (error.empty()) error = "invalid --spec-verify-budget (expected 0..8192)";
                return false;
            }
            opts.cli_set.spec_verify_budget = true;
        } else if (key == "--spec-budget-policy") {
            std::string raw;
            if (!need_value(raw) ||
                !shelf::runtime::parse_spec_budget_policy(raw, opts.spec_budget_policy)) {
                if (error.empty()) error = "invalid --spec-budget-policy (expected auto|concentrate|balanced)";
                return false;
            }
            opts.cli_set.spec_budget_policy = true;
        } else if (key == "--kv-pool-tokens") {
            std::string raw;
            if (!need_value(raw) || !parse_u64_strict(raw, opts.kv_pool_tokens)) {
                if (error.empty()) error = "invalid --kv-pool-tokens";
                return false;
            }
            opts.cli_set.kv_pool_tokens = true;
        } else if (key == "--loop-adapter") {
            if (!need_value(opts.loop_adapter)) return false;
            opts.cli_set.loop_adapter = true;
        } else if (key == "--loop-depth") {
            std::string raw;
            if (!need_value(raw) || !parse_int_strict(raw, opts.loop_depth) ||
                opts.loop_depth <= 0 || opts.loop_depth > 32) {
                if (error.empty()) error = "invalid --loop-depth (expected 1..32)";
                return false;
            }
            opts.cli_set.loop_depth = true;
        } else if (key == "--loop-gate") {
            std::string raw;
            shelf::runtime::LoopGateMode parsed = shelf::runtime::LoopGateMode::Think;
            if (!need_value(raw) || !shelf::runtime::parse_loop_gate_mode(raw, parsed)) {
                if (error.empty()) error = "invalid --loop-gate (expected think, always, or off)";
                return false;
            }
            opts.loop_gate = raw;
            opts.cli_set.loop_gate = true;
        } else if (key == "--loop-cd-alpha") {
            std::string raw;
            if (!need_value(raw) || !parse_double_strict(raw, opts.loop_cd_alpha) ||
                opts.loop_cd_alpha > 2.0 ||
                !std::isfinite(static_cast<float>(opts.loop_cd_alpha))) {
                if (error.empty()) error = "invalid --loop-cd-alpha";
                return false;
            }
            opts.cli_set.loop_cd_alpha = true;
        } else if (key == "--moe-cpu") {
            opts.env_overrides.emplace_back("SHELF_MOE_CPU", "1");
        } else if (key == "--moe-host-experts") {
            if (!record_u32_env("SHELF_MOE_HOST_EXPERTS")) return false;
        } else if (key == "--moe-cache-swap-budget") {
            if (!record_u32_env("SHELF_MOE_CACHE_SWAP_BUDGET")) return false;
        } else if (key == "--moe-cache-min-gain") {
            if (!record_u32_env("SHELF_MOE_CACHE_MIN_GAIN")) return false;
        } else if (key == "--moe-cache-rebalance-steps") {
            if (!record_u32_env("SHELF_MOE_CACHE_REBALANCE_STEPS")) return false;
        } else if (key == "--moe-cache-rebalance-routes") {
            if (!record_u32_env("SHELF_MOE_CACHE_REBALANCE_ROUTES")) return false;
        } else if (key == "--moe-cache-decay") {
            if (!record_u32_env("SHELF_MOE_CACHE_DECAY")) return false;
        } else if (key == "--moe-cache-log-interval") {
            if (!record_u32_env("SHELF_MOE_CACHE_LOG_INTERVAL")) return false;
        } else if (key == "--moe-cache-oracle") {
            std::string raw;
            if (!need_value(raw) || (raw != "0" && raw != "1")) {
                if (error.empty()) error = "invalid --moe-cache-oracle (expected 0 or 1)";
                return false;
            }
            opts.env_overrides.emplace_back("SHELF_MOE_CACHE_ORACLE", raw);
        } else if (key == "--ple-hot-cache-gib") {
            if (!record_u32_env("SHELF_PLE_HOT_CACHE_GIB")) return false;
        } else if (key == "--ple-prefault") {
            std::string raw;
            if (!need_value(raw) || (raw != "0" && raw != "1")) {
                if (error.empty()) error = "invalid --ple-prefault (expected 0 or 1)";
                return false;
            }
            opts.env_overrides.emplace_back("SHELF_PLE_PREFAULT", raw);
        } else if (key == "--lm-head-int8") {
            if (!record_u32_env("SHELF_LM_HEAD_INT8")) return false;
        } else if (key == "--pcie-frac") {
            if (!record_pos_double_env("SHELF_PCIE_FRAC")) return false;
        } else if (key == "--pcie-gbps") {
            if (!record_pos_double_env("SHELF_PCIE_GBPS")) return false;
        } else {
            error = "unknown option: " + key;
            return false;
        }
    }
    return true;
}

bool load_suite_spec_json(const std::string& json_text, SuiteOptions& opts,
                          std::string& error) {
    json doc;
    if (!parse_json(json_text, "invalid JSON spec", doc, error)) return false;
    if (!doc.is_object()) {
        error = "suite spec root must be a JSON object";
        return false;
    }

    static const std::set<std::string> kTopAllowed = {
        "model_dir", "device", "devices",
        "tensor_parallel", "tp", "expert_parallel", "ep", "backbone_tp",
        "arena_gib", "page_tokens", "kv_cache_dtype", "rope_factor",
        "kv_vram_tokens", "kv_vram_sink_tokens", "kv_l2_cache_mb",
        "prefill_chunk", "max_seq_len", "max_num_batched_tokens",
        "max_concurrent_requests", "prefill_decode_interval", "prefix_cache",
        "ple_dir",
        "tokens_file", "token_file", "tokens_offset", "decode_backend",
        "mtp", "mtp_dir", "mtp_drafts", "mtp_window", "mtp_sink",
        "ngram", "ngram_drafts", "ngram_min_match", "ngram_max_match",
        "dflash2_model_dir", "dflash2_dir", "dflash2_drafts",
        "dflash2_adaptive", "dflash2_max_sessions",
        "engram_dir", "placement", "dfly_dir", "dfly_drafts", "dfly_adaptive",
        "spec_verify_budget", "spec_budget_policy",
        "kv_pool_tokens",
        "loop_adapter", "loop_depth", "loop_gate", "loop_cd_alpha",
        "cases"
    };
    for (const auto& kv : doc.items()) {
        if (!kTopAllowed.count(kv.key())) {
            error = "unsupported top-level option in spec: '" + kv.key() + "'";
            return false;
        }
    }

    if (!check_alias_conflict(doc, "device", "devices", "spec", error) ||
        !check_alias_conflict(doc, "tensor_parallel", "tp", "spec", error) ||
        !check_alias_conflict(doc, "expert_parallel", "ep", "spec", error) ||
        !check_alias_conflict(doc, "tokens_file", "token_file", "spec", error) ||
        !check_alias_conflict(doc, "dflash2_model_dir", "dflash2_dir", "spec", error)) {
        return false;
    }

    if (doc.contains("model_dir")) {
        if (!doc["model_dir"].is_string()) {
            error = "spec: 'model_dir' must be a string";
            return false;
        }
        if (!opts.cli_set.model_dir) opts.model_dir = doc["model_dir"].get<std::string>();
    }
    const char* dev_key = doc.contains("device") ? "device"
                        : (doc.contains("devices") ? "devices" : nullptr);
    if (dev_key != nullptr) {
        std::vector<int> parsed;
        if (!json_get_devices(doc[dev_key], parsed)) {
            error = std::string("spec: invalid '") + dev_key + "'";
            return false;
        }
        if (!opts.cli_set.devices) opts.devices = std::move(parsed);
    }
    const char* tp_key = doc.contains("tensor_parallel") ? "tensor_parallel"
                       : (doc.contains("tp") ? "tp" : nullptr);
    if (tp_key != nullptr) {
        int tp = 0;
        if (!json_get_int(doc[tp_key], tp) || (tp != 1 && tp != 2 && tp != 4)) {
            error = std::string("spec: invalid '") + tp_key + "'";
            return false;
        }
        if (!opts.cli_set.tp) opts.tp = tp;
    }
    const char* ep_key = doc.contains("expert_parallel") ? "expert_parallel"
                       : (doc.contains("ep") ? "ep" : nullptr);
    if (ep_key != nullptr) {
        int ep = 0;
        if (!json_get_int(doc[ep_key], ep) || (ep != 1 && ep != 2 && ep != 4)) {
            error = std::string("spec: invalid '") + ep_key + "'";
            return false;
        }
        if (!opts.cli_set.ep) opts.ep = ep;
    }
    if (doc.contains("backbone_tp")) {
        int btp = 0;
        if (!json_get_int(doc["backbone_tp"], btp) || (btp != 0 && btp != 1 && btp != 2)) {
            error = "spec: invalid 'backbone_tp'";
            return false;
        }
        if (!opts.cli_set.backbone_tp) opts.backbone_tp = btp;
    }
    if (doc.contains("arena_gib")) {
        const auto& v = doc["arena_gib"];
        if (v.is_string() && v.get<std::string>() == "auto") {
            if (!opts.cli_set.arena_gib) {
                opts.arena_auto = true;
                opts.arena_gib = 0.0;
            }
        } else {
            double gib = 0.0;
            if (!json_get_double(v, gib) || !valid_arena_gib(gib)) {
                error = "spec: invalid 'arena_gib'";
                return false;
            }
            if (!opts.cli_set.arena_gib) {
                opts.arena_auto = false;
                opts.arena_gib = gib;
            }
        }
    }
    if (doc.contains("page_tokens")) {
        int pt = 0;
        if (!json_get_int(doc["page_tokens"], pt) || pt < 1) {
            error = "spec: invalid 'page_tokens'";
            return false;
        }
        if (!opts.cli_set.page_tokens) opts.page_tokens = pt;
    }
    if (doc.contains("kv_cache_dtype")) {
        if (!doc["kv_cache_dtype"].is_string()) {
            error = "spec: 'kv_cache_dtype' must be a string";
            return false;
        }
        const std::string raw = doc["kv_cache_dtype"].get<std::string>();
        shelf::kernel::KVCacheDType dtype = shelf::kernel::KVCacheDType::BF16;
        shelf::kernel::RotG4KVCacheFormat fmt{};
        if (!parse_kv_cache_dtype(raw, dtype, fmt)) {
            error = "spec: invalid 'kv_cache_dtype': " + raw;
            return false;
        }
        if (!opts.cli_set.kv_cache_dtype) {
            opts.kv_cache_dtype = raw;
            opts.rotg4_format = fmt;
        }
    }
    if (doc.contains("kv_vram_tokens")) {
        const auto& v = doc["kv_vram_tokens"];
        if (!v.is_number_integer() || v.get<int64_t>() < 0 || v.get<int64_t>() > UINT32_MAX) {
            error = "spec: 'kv_vram_tokens' must be a uint32";
            return false;
        }
        if (!opts.cli_set.kv_vram_tokens) opts.kv_vram_tokens = static_cast<uint32_t>(v.get<int64_t>());
    }
    if (doc.contains("kv_vram_sink_tokens")) {
        const auto& v = doc["kv_vram_sink_tokens"];
        if (!v.is_number_integer() || v.get<int64_t>() < 0 ||
            static_cast<uint64_t>(v.get<int64_t>()) >= shelf::state::kDefaultVramSinkTokens) {
            error = "spec: 'kv_vram_sink_tokens' must be a uint32";
            return false;
        }
        if (!opts.cli_set.kv_vram_sink_tokens) opts.kv_vram_sink_tokens = static_cast<uint32_t>(v.get<int64_t>());
    }
    if (doc.contains("kv_l2_cache_mb")) {
        std::string raw;
        if (doc["kv_l2_cache_mb"].is_string()) {
            raw = doc["kv_l2_cache_mb"].get<std::string>();
        } else if (doc["kv_l2_cache_mb"].is_number_integer()) {
            raw = std::to_string(doc["kv_l2_cache_mb"].get<int64_t>());
        } else {
            error = "spec: 'kv_l2_cache_mb' must be 'auto' or an integer";
            return false;
        }
        shelf::state::FarLruConfig parsed{};
        if (!shelf::state::parse_kv_l2_cache_mb(raw.c_str(), parsed)) {
            error = "spec: invalid 'kv_l2_cache_mb': " + raw;
            return false;
        }
        if (!opts.cli_set.kv_l2_cache) opts.kv_l2_cache = parsed;
    }
    if (doc.contains("rope_factor")) {
        std::string rf;
        if (!json_get_rope_factor(doc["rope_factor"], rf)) {
            error = "spec: invalid 'rope_factor'";
            return false;
        }
        if (!opts.cli_set.rope_factor) opts.rope_factor = rf;
    }
    if (doc.contains("prefill_chunk")) {
        int v = 0;
        if (!json_get_int(doc["prefill_chunk"], v) || v < 0) {
            error = "spec: invalid 'prefill_chunk'";
            return false;
        }
        if (!opts.cli_set.prefill_chunk) opts.prefill_chunk = v;
    }
    if (doc.contains("max_seq_len")) {
        int v = 0;
        if (!json_get_int(doc["max_seq_len"], v) || v < 0) {
            error = "spec: invalid 'max_seq_len'";
            return false;
        }
        if (!opts.cli_set.max_seq_len) opts.max_seq_len = v;
    }
    if (doc.contains("max_num_batched_tokens")) {
        int v = 0;
        if (!json_get_int(doc["max_num_batched_tokens"], v) || v < 1) {
            error = "spec: invalid 'max_num_batched_tokens'";
            return false;
        }
        if (!opts.cli_set.max_num_batched_tokens) opts.max_num_batched_tokens = v;
    }
    if (doc.contains("max_concurrent_requests")) {
        int v = 0;
        if (!json_get_int(doc["max_concurrent_requests"], v) || v < 0 || v > 64) {
            error = "spec: invalid 'max_concurrent_requests'";
            return false;
        }
        if (!opts.cli_set.max_concurrent_requests) opts.max_concurrent_requests = v;
    }
    if (doc.contains("prefill_decode_interval")) {
        int v = 0;
        if (!json_get_int(doc["prefill_decode_interval"], v) || v < 0) {
            error = "spec: invalid 'prefill_decode_interval'";
            return false;
        }
        if (!opts.cli_set.prefill_decode_interval) opts.prefill_decode_interval = v;
    }
    if (doc.contains("prefix_cache")) {
        bool b = false;
        if (!json_get_bool(doc["prefix_cache"], b)) {
            error = "spec: invalid 'prefix_cache'";
            return false;
        }
        if (!opts.cli_set.prefix_cache) opts.prefix_cache = b;
    }
    if (doc.contains("ple_dir")) {
        if (!doc["ple_dir"].is_string()) {
            error = "spec: 'ple_dir' must be a string";
            return false;
        }
        if (!opts.cli_set.ple_dir) opts.ple_dir = doc["ple_dir"].get<std::string>();
    }
    const char* tf_key = doc.contains("tokens_file") ? "tokens_file"
                       : (doc.contains("token_file") ? "token_file" : nullptr);
    if (tf_key != nullptr) {
        if (!doc[tf_key].is_string()) {
            error = std::string("spec: '") + tf_key + "' must be a string";
            return false;
        }
        if (!opts.cli_set.tokens_file) opts.tokens_file = doc[tf_key].get<std::string>();
    }
    if (doc.contains("tokens_offset")) {
        int off = 0;
        if (!json_get_int(doc["tokens_offset"], off) || off < 0) {
            error = "spec: invalid 'tokens_offset'";
            return false;
        }
        if (!opts.cli_set.tokens_offset) opts.tokens_offset = off;
    }
    if (doc.contains("decode_backend")) {
        shelf::runtime::DecodeBackend backend = shelf::runtime::DecodeBackend::Hip;
        if (!doc["decode_backend"].is_string() ||
            !shelf::runtime::parse_decode_backend(
                doc["decode_backend"].get<std::string>().c_str(), &backend)) {
            error = "spec: invalid 'decode_backend'";
            return false;
        }
        if (!opts.cli_set.decode_backend) opts.decode_backend = backend;
    }
    if (doc.contains("mtp")) {
        bool b = false;
        if (!json_get_bool(doc["mtp"], b)) {
            error = "spec: invalid 'mtp'";
            return false;
        }
        if (!opts.cli_set.mtp) opts.mtp = b;
    }
    if (doc.contains("mtp_dir")) {
        if (!doc["mtp_dir"].is_string()) {
            error = "spec: 'mtp_dir' must be a string";
            return false;
        }
        if (!opts.cli_set.mtp_dir) opts.mtp_dir = doc["mtp_dir"].get<std::string>();
    }
    if (doc.contains("mtp_drafts")) {
        int v = 0;
        if (!json_get_int(doc["mtp_drafts"], v) || v < 0 || v > 16) {
            error = "spec: invalid 'mtp_drafts'";
            return false;
        }
        if (!opts.cli_set.mtp_drafts) opts.mtp_drafts = v;
    }
    if (doc.contains("mtp_window")) {
        int v = 0;
        if (!json_get_int(doc["mtp_window"], v) || v < 0) {
            error = "spec: invalid 'mtp_window'";
            return false;
        }
        if (!opts.cli_set.mtp_window) opts.mtp_window = v;
    }
    if (doc.contains("mtp_sink")) {
        int v = 0;
        if (!json_get_int(doc["mtp_sink"], v) || v < 0) {
            error = "spec: invalid 'mtp_sink'";
            return false;
        }
        if (!opts.cli_set.mtp_sink) opts.mtp_sink = v;
    }
    if (doc.contains("ngram")) {
        bool b = false;
        if (!json_get_bool(doc["ngram"], b)) {
            error = "spec: invalid 'ngram'";
            return false;
        }
        if (!opts.cli_set.ngram) opts.ngram = b;
    }
    if (doc.contains("ngram_drafts")) {
        int v = 0;
        if (!json_get_int(doc["ngram_drafts"], v) || v < 1 || v > 32) {
            error = "spec: invalid 'ngram_drafts'";
            return false;
        }
        if (!opts.cli_set.ngram_drafts) opts.ngram_drafts = v;
    }
    if (doc.contains("ngram_min_match")) {
        int v = 0;
        if (!json_get_int(doc["ngram_min_match"], v) || v < 0) {
            error = "spec: invalid 'ngram_min_match'";
            return false;
        }
        if (!opts.cli_set.ngram_min_match) opts.ngram_min_match = v;
    }
    if (doc.contains("ngram_max_match")) {
        int v = 0;
        if (!json_get_int(doc["ngram_max_match"], v) || v < 1) {
            error = "spec: invalid 'ngram_max_match'";
            return false;
        }
        if (!opts.cli_set.ngram_max_match) opts.ngram_max_match = v;
    }
    const char* df2_key = doc.contains("dflash2_model_dir") ? "dflash2_model_dir"
                        : (doc.contains("dflash2_dir") ? "dflash2_dir" : nullptr);
    if (df2_key != nullptr) {
        if (!doc[df2_key].is_string()) {
            error = std::string("spec: '") + df2_key + "' must be a string";
            return false;
        }
        if (!opts.cli_set.dflash2_model_dir) opts.dflash2_model_dir = doc[df2_key].get<std::string>();
    }
    if (doc.contains("dflash2_drafts")) {
        int v = 0;
        if (!json_get_int(doc["dflash2_drafts"], v) || v < 1 || v > 15) {
            error = "spec: invalid 'dflash2_drafts'";
            return false;
        }
        if (!opts.cli_set.dflash2_drafts) opts.dflash2_drafts = v;
    }
    if (doc.contains("dflash2_adaptive")) {
        bool b = false;
        if (!json_get_bool(doc["dflash2_adaptive"], b)) {
            error = "spec: invalid 'dflash2_adaptive'";
            return false;
        }
        if (!opts.cli_set.dflash2_adaptive) opts.dflash2_adaptive = b;
    }
    if (doc.contains("dflash2_max_sessions")) {
        int v = 0;
        if (!json_get_int(doc["dflash2_max_sessions"], v) || v < 0) {
            error = "spec: invalid 'dflash2_max_sessions'";
            return false;
        }
        if (!opts.cli_set.dflash2_max_sessions) opts.dflash2_max_sessions = v;
    }
    if (doc.contains("engram_dir")) {
        if (!doc["engram_dir"].is_string()) {
            error = "spec: 'engram_dir' must be a string";
            return false;
        }
        if (!opts.cli_set.engram_dir) opts.engram_dir = doc["engram_dir"].get<std::string>();
    }
    if (doc.contains("placement")) {
        if (!doc["placement"].is_string()) {
            error = "spec: 'placement' must be a string";
            return false;
        }
        if (!opts.cli_set.placement) opts.placement = doc["placement"].get<std::string>();
    }
    if (doc.contains("dfly_dir")) {
        if (!doc["dfly_dir"].is_string()) {
            error = "spec: 'dfly_dir' must be a string";
            return false;
        }
        if (!opts.cli_set.dfly_dir) opts.dfly_dir = doc["dfly_dir"].get<std::string>();
    }
    if (doc.contains("dfly_drafts")) {
        int v = 0;
        if (!json_get_int(doc["dfly_drafts"], v) || (v != 0 && (v < 2 || v > 5))) {
            error = "spec: invalid 'dfly_drafts'";
            return false;
        }
        if (!opts.cli_set.dfly_drafts) opts.dfly_drafts = v;
    }
    if (doc.contains("dfly_adaptive")) {
        bool b = false;
        if (!json_get_bool(doc["dfly_adaptive"], b)) {
            error = "spec: invalid 'dfly_adaptive'";
            return false;
        }
        if (!opts.cli_set.dfly_adaptive) opts.dfly_adaptive = b;
    }
    if (doc.contains("spec_verify_budget")) {
        int v = 0;
        if (!json_get_int(doc["spec_verify_budget"], v) || v < 0 || v > 8192) {
            error = "spec: invalid 'spec_verify_budget'";
            return false;
        }
        if (!opts.cli_set.spec_verify_budget) opts.spec_verify_budget = v;
    }
    if (doc.contains("spec_budget_policy")) {
        shelf::runtime::SpecBudgetPolicy p = shelf::runtime::SpecBudgetPolicy::Auto;
        if (!doc["spec_budget_policy"].is_string() ||
            !shelf::runtime::parse_spec_budget_policy(doc["spec_budget_policy"].get<std::string>(), p)) {
            error = "spec: invalid 'spec_budget_policy'";
            return false;
        }
        if (!opts.cli_set.spec_budget_policy) opts.spec_budget_policy = p;
    }
    if (doc.contains("kv_pool_tokens")) {
        uint64_t v = 0;
        if (!json_get_u64(doc["kv_pool_tokens"], v)) {
            error = "spec: invalid 'kv_pool_tokens'";
            return false;
        }
        if (!opts.cli_set.kv_pool_tokens) opts.kv_pool_tokens = v;
    }
    if (doc.contains("loop_adapter")) {
        if (!doc["loop_adapter"].is_string()) {
            error = "spec: 'loop_adapter' must be a string";
            return false;
        }
        if (!opts.cli_set.loop_adapter) opts.loop_adapter = doc["loop_adapter"].get<std::string>();
    }
    if (doc.contains("loop_depth")) {
        int ld = 0;
        if (!json_get_int(doc["loop_depth"], ld) || ld <= 0 || ld > 32) {
            error = "spec: invalid 'loop_depth'";
            return false;
        }
        if (!opts.cli_set.loop_depth) opts.loop_depth = ld;
    }
    if (doc.contains("loop_gate")) {
        shelf::runtime::LoopGateMode gate = shelf::runtime::LoopGateMode::Think;
        if (!doc["loop_gate"].is_string() ||
            !shelf::runtime::parse_loop_gate_mode(doc["loop_gate"].get<std::string>(), gate)) {
            error = "spec: invalid 'loop_gate'";
            return false;
        }
        if (!opts.cli_set.loop_gate) opts.loop_gate = doc["loop_gate"].get<std::string>();
    }
    if (doc.contains("loop_cd_alpha")) {
        double alpha = -1.0;
        if (!json_get_double(doc["loop_cd_alpha"], alpha) || alpha > 2.0 ||
            !std::isfinite(static_cast<float>(alpha))) {
            error = "spec: invalid 'loop_cd_alpha'";
            return false;
        }
        if (!opts.cli_set.loop_cd_alpha) opts.loop_cd_alpha = alpha;
    }

    if (doc.contains("cases")) {
        if (!doc["cases"].is_array()) {
            error = "spec: 'cases' must be a JSON array";
            return false;
        }
        for (const auto& item : doc["cases"]) {
            SuiteCaseSpec spec;
            if (!parse_case_object(item, opts, opts.cases.size(), spec, error)) {
                return false;
            }
            opts.cases.push_back(std::move(spec));
        }
    }
    return true;
}

bool parse_suite_cli_cases(SuiteOptions& opts, std::string& error) {
    for (const std::string& raw : opts.cli_cases) {
        json obj;
        if (!parse_shorthand_to_json(raw, obj, error)) {
            return false;
        }
        SuiteCaseSpec spec;
        if (!parse_case_object(obj, opts, opts.cases.size(), spec, error)) {
            return false;
        }
        opts.cases.push_back(std::move(spec));
    }
    return true;
}

bool finalize_suite_options(SuiteOptions& opts, std::string& error) {
    if (opts.model_dir.empty()) {
        error = "--model-dir (or spec model_dir) is required";
        return false;
    }
    const int world_size = opts.tp * opts.ep;
    if (world_size < 1 || world_size > 4) {
        error = "tensor_parallel * expert_parallel must be between 1 and 4";
        return false;
    }
    if (opts.ep == 1 && opts.backbone_tp > 1) {
        error = "--backbone-tp > 1 requires --expert-parallel > 1";
        return false;
    }
    if (opts.devices.size() != static_cast<std::size_t>(world_size)) {
        error = "--device expects " + std::to_string(world_size) +
                " entries for tp=" + std::to_string(opts.tp) +
                " ep=" + std::to_string(opts.ep) + ", got " +
                std::to_string(opts.devices.size());
        return false;
    }
    {
        std::vector<int> sorted = opts.devices;
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
            error = "--device entries must be unique";
            return false;
        }
    }
    if (opts.loop_depth > 1 && opts.loop_adapter.empty()) {
        error = "--loop-depth > 1 requires --loop-adapter";
        return false;
    }
    if (opts.loop_depth == 0) {
        opts.loop_depth = opts.loop_adapter.empty() ? 1 : 2;
    }
    if (opts.cases.empty()) {
        error = "suite requires at least one case via --spec or --case";
        return false;
    }

    bool any_dfly2 = false;
    bool any_qwen_spec = false;
    bool any_non_serve = false;
    const auto set_kv = [&opts](auto& options) {
        options.kv_vram_tokens = opts.kv_vram_tokens;
        options.kv_vram_sink_tokens = opts.kv_vram_sink_tokens;
        options.kv_l2_cache = opts.kv_l2_cache;
    };
    for (std::size_t i = 0; i < opts.cases.size(); ++i) {
        auto& c = opts.cases[i];
        const std::string ctx = "case[" + std::to_string(i) + "]";
        switch (c.kind) {
            case SuiteCaseKind::Pp:
                any_non_serve = true;
                set_kv(c.pp);
                c.pp.model_dir = opts.model_dir;
                c.pp.devices = opts.devices;
                c.pp.tp = opts.tp;
                break;
            case SuiteCaseKind::Tg:
                any_non_serve = true;
                set_kv(c.tg);
                c.tg.model_dir = opts.model_dir;
                c.tg.devices = opts.devices;
                c.tg.tp = opts.tp;
                c.tg.ep = opts.ep;
                c.tg.backbone_tp = opts.backbone_tp;
                break;
            case SuiteCaseKind::Batch:
                any_non_serve = true;
                set_kv(c.batch);
                c.batch.model_dir = opts.model_dir;
                c.batch.devices = opts.devices;
                c.batch.tp = opts.tp;
                break;
            case SuiteCaseKind::Quality:
                any_non_serve = true;
                set_kv(c.quality);
                c.quality.model_dir = opts.model_dir;
                c.quality.devices = opts.devices;
                c.quality.tp = opts.tp;
                c.quality.ep = opts.ep;
                c.quality.backbone_tp = opts.backbone_tp;
                break;
            case SuiteCaseKind::Serve:
                if (c.serve.mode == ServeMode::DFlash2) {
                    any_qwen_spec = true;
                    if (c.serve.dflash2_model_dir.empty()) {
                        error = ctx + " (serve): mode=dflash2 requires dflash2_model_dir";
                        return false;
                    }
                } else if (c.serve.mode == ServeMode::Mtp) {
                    any_qwen_spec = true;
                } else if (c.serve.mode == ServeMode::DFly2) {
                    any_dfly2 = true;
                    if (c.serve.dfly_dir.empty()) {
                        error = ctx + " (serve): mode=dfly2 requires dfly_dir";
                        return false;
                    }
                    for (int conc : c.serve.concurrencies) {
                        if (conc > 32) {
                            error = ctx + " (serve): mode=dfly2 supports concurrency <= 32";
                            return false;
                        }
                    }
                }
                break;
        }
    }
    if (any_dfly2 && (any_qwen_spec || any_non_serve)) {
        error = "mode=dfly2 cannot be mixed with pp/tg/batch/quality/mtp/dflash2 cases in one suite";
        return false;
    }

    if (world_size > 1 && !any_dfly2 && opts.engram_dir.empty()) {
        std::string ref_kv;
        int ref_page = 0;
        std::string ref_rope;
        auto check_shared_kv = [&](const std::string& kv, int page, const std::string& rope,
                                   std::size_t idx) -> bool {
            if (ref_kv.empty()) {
                ref_kv = kv;
                ref_page = page;
                ref_rope = rope;
                return true;
            }
            if (kv != ref_kv || page != ref_page || rope != ref_rope) {
                error = "case[" + std::to_string(idx) +
                        "]: multi-GPU single-load suite requires identical kv_cache_dtype, "
                        "page_tokens, and rope_factor across all cases";
                return false;
            }
            return true;
        };
        for (std::size_t i = 0; i < opts.cases.size(); ++i) {
            const auto& c = opts.cases[i];
            switch (c.kind) {
                case SuiteCaseKind::Pp:
                    if (!check_shared_kv(c.pp.kv_cache_dtype, c.pp.page_tokens, c.pp.rope_factor, i))
                        return false;
                    break;
                case SuiteCaseKind::Tg:
                    if (!check_shared_kv(c.tg.kv_cache_dtype, c.tg.page_tokens, c.tg.rope_factor, i))
                        return false;
                    break;
                case SuiteCaseKind::Batch:
                    if (!check_shared_kv(c.batch.kv_cache_dtype, c.batch.page_tokens,
                                         c.batch.rope_factor, i))
                        return false;
                    break;
                case SuiteCaseKind::Quality:
                    if (!check_shared_kv(c.quality.kv_cache_dtype, c.quality.page_tokens,
                                         c.quality.rope_factor, i))
                        return false;
                    break;
                case SuiteCaseKind::Serve:
                    if (!check_shared_kv(c.serve.kv_cache_dtype, c.serve.page_tokens,
                                         c.serve.rope_factor, i))
                        return false;
                    break;
            }
        }
    }

    if (!opts.ple_dir.empty()) {
        opts.env_overrides.emplace_back("SHELF_PLE_DIR", opts.ple_dir);
    }
    return true;
}

std::string serialize_suite_report_json(const SuiteReport& report) {
    json root = json::object();
    root["schema_version"] = 1;
    root["model_dir"] = report.model_dir;
    root["devices"] = report.devices;
    root["tp"] = report.tp;
    root["ep"] = report.ep;
    root["backbone_tp"] = report.backbone_tp;
    root["model_loads"] = report.model_loads;
    root["model_load_ms"] = report.model_load_ms;
    root["total_wall_ms"] = report.total_wall_ms;
    root["weight_arena_used_bytes"] = report.weight_arena_used_bytes;
    root["weight_arena_committed_bytes"] = report.weight_arena_committed_bytes;

    json arr = json::array();
    for (const auto& c : report.cases) {
        json entry = json::object();
        entry["index"] = c.index;
        entry["name"] = c.name;
        entry["kind"] = suite_case_kind_name(c.kind);
        entry["ok"] = c.ok;
        entry["exit_code"] = c.exit_code;
        entry["case_wall_ms"] = c.case_wall_ms;
        entry["case_arena_capacity_bytes"] = c.case_arena_capacity_bytes;

        json m = json::object();
        if (c.kind == SuiteCaseKind::Pp) {
            const auto& r = c.pp;
            m["prompt_tokens"] = r.prompt_tokens;
            m["prefill_chunk"] = r.prefill_chunk;
            m["mode"] = r.mode;
            m["kv_cache_dtype"] = r.kv_cache_dtype;
            m["page_tokens"] = r.page_tokens;
            m["runs"] = r.runs;
            m["warmup"] = r.warmup;
            m["gpu_ms_median"] = r.gpu_ms_median;
            m["gpu_ms_min"] = r.gpu_ms_min;
            m["gpu_ms_p10"] = r.gpu_ms_p10;
            m["gpu_ms_p90"] = r.gpu_ms_p90;
            m["gpu_ms_stddev"] = r.gpu_ms_stddev;
            m["wall_ms_median"] = r.wall_ms_median;
            m["gpu_us_per_token"] = r.gpu_us_per_token;
            m["wall_us_per_token"] = r.wall_us_per_token;
            m["gpu_tokens_per_sec"] = r.gpu_tokens_per_sec;
            m["wall_tokens_per_sec"] = r.wall_tokens_per_sec;
            m["run_gpu_ms"] = r.run_gpu_ms;
            m["run_wall_ms"] = r.run_wall_ms;
            m["kv_reserved_bytes"] = r.kv_reserved_bytes;
            m["execution_workspace_bytes"] = r.execution_workspace_bytes;
            m["arena_used_bytes"] = r.arena_used_bytes;
            m["arena_committed_bytes"] = r.arena_committed_bytes;
        } else if (c.kind == SuiteCaseKind::Tg) {
            const auto& r = c.tg;
            m["mode"] = r.mode;
            m["context"] = r.context;
            m["tokens"] = r.tokens;
            m["warmup"] = r.warmup;
            m["compute_logits"] = r.compute_logits;
            m["page_tokens"] = r.page_tokens;
            m["kv_cache_dtype"] = r.kv_cache_dtype;
            m["gpu_ms"] = r.gpu_ms;
            m["wall_ms"] = r.wall_ms;
            m["gpu_us_per_token"] = r.gpu_us_per_token;
            m["wall_us_per_token"] = r.wall_us_per_token;
            m["gpu_tokens_per_sec"] = r.gpu_tokens_per_sec;
            m["gpu_us_per_token_p50"] = r.gpu_us_per_token_p50;
            m["gpu_tokens_per_sec_p50"] = r.gpu_tokens_per_sec_p50;
            m["wall_tokens_per_sec"] = r.wall_tokens_per_sec;
            m["final_position"] = r.final_position;
            m["kv_used_pages"] = r.kv_used_pages;
            m["kv_reserved_bytes"] = r.kv_reserved_bytes;
            m["arena_used_bytes"] = r.arena_used_bytes;
            m["arena_committed_bytes"] = r.arena_committed_bytes;
            if (r.has_logits_summary) {
                m["logits_argmax"] = r.logits_argmax;
                m["logits_max"] = r.logits_max;
                m["logits_sum"] = r.logits_sum;
            }
            if (r.has_greedy_tokens) {
                m["greedy_token_sum"] = r.greedy_token_sum;
                m["sampled_tokens"] = r.sampled_tokens;
            }
        } else if (c.kind == SuiteCaseKind::Batch) {
            const auto& r = c.batch;
            m["prefix_tokens"] = r.prefix_tokens;
            m["suffix_tokens"] = r.suffix_tokens;
            m["max_new_tokens"] = r.max_new_tokens;
            m["requests"] = r.requests;
            m["warmup"] = r.warmup;
            m["max_sched_tokens"] = r.max_sched_tokens;
            m["same_suffix"] = r.same_suffix;
            m["page_tokens"] = r.page_tokens;
            m["kv_cache_dtype"] = r.kv_cache_dtype;
            m["step_tokens"] = r.step_tokens;
            m["steps"] = r.steps;
            m["wall_ms"] = r.wall_ms;
            m["tokens_per_sec"] = r.tokens_per_sec;
            m["generated"] = r.generated;
            m["kv_reserved_bytes"] = r.kv_reserved_bytes;
            m["arena_used_bytes"] = r.arena_used_bytes;
            m["arena_committed_bytes"] = r.arena_committed_bytes;
        } else if (c.kind == SuiteCaseKind::Quality) {
            const auto& r = c.quality;
            m["positions"] = r.positions;
            m["context"] = r.context;
            m["batch_size"] = r.batch_size;
            m["score_start"] = r.score_start;
            m["vocab"] = r.vocab;
            m["kv_cache_dtype"] = r.kv_cache_dtype;
            m["arena_used_bytes"] = r.arena_used_bytes;
            m["arena_committed_bytes"] = r.arena_committed_bytes;
            if (!r.dump_path.empty()) {
                m["dump_path"] = r.dump_path;
                m["dump_positions"] = r.dump_positions;
            }
            if (r.has_compare) {
                m["compare_path"] = r.compare_path;
                m["ppl_baseline"] = r.ppl_baseline;
                m["ppl_candidate"] = r.ppl_candidate;
                m["ppl_delta_pct"] = r.ppl_delta_pct;
                m["nll_delta_mean"] = r.nll_delta_mean;
                m["kl_mean"] = r.kl_mean;
                m["top1_agreement"] = r.top1_agreement;
                m["top5_overlap"] = r.top5_overlap;
                m["logit_max_abs_delta"] = r.logit_max_abs_delta;
            }
        } else if (c.kind == SuiteCaseKind::Serve) {
            const auto& r = c.serve;
            m["mode"] = serve_mode_name(r.mode);
            m["kv_cache_dtype"] = r.kv_cache_dtype;
            m["prompt_tokens"] = r.prompt_tokens;
            m["max_new_tokens"] = r.max_new_tokens;
            m["prefix_cache"] = r.prefix_cache;
            m["ignore_eos"] = r.ignore_eos;
            m["min_tok_s_per_user"] = r.min_tok_s_per_user;
            if (r.mode == ServeMode::Mtp) {
                m["mtp_drafts"] = r.mtp_drafts;
                m["ngram"] = r.ngram;
            } else if (r.mode == ServeMode::DFlash2) {
                m["dflash2_drafts"] = r.dflash2_drafts;
                m["dflash2_adaptive"] = r.dflash2_adaptive;
            } else if (r.mode == ServeMode::DFly2) {
                m["dfly_drafts"] = r.dfly_drafts;
                m["dfly_adaptive"] = r.dfly_adaptive;
            }
            if (r.mode != ServeMode::Ar) {
                m["spec_verify_budget"] = r.spec_verify_budget;
                m["spec_budget_policy"] = shelf::runtime::spec_budget_policy_name(r.spec_budget_policy);
            }
            json runs_arr = json::array();
            for (const auto& run : r.runs) {
                json robj = json::object();
                robj["concurrency"] = run.concurrency;
                robj["skipped"] = run.skipped;
                if (run.skipped) {
                    robj["skip_reason"] = run.skip_reason;
                } else {
                    robj["requests"] = run.requests;
                    robj["prompt_tokens_total"] = run.prompt_tokens_total;
                    robj["generated_tokens_total"] = run.generated_tokens_total;
                    robj["early_eos_count"] = run.early_eos_count;
                    robj["wall_ms"] = run.wall_ms;
                    robj["decode_tok_s_total"] = run.decode_tok_s_total;
                    robj["decode_tok_s_per_user"] = run.decode_tok_s_per_user;
                    robj["prefill_tok_s"] = run.prefill_tok_s;
                    robj["ttft_p50_ms"] = run.ttft_p50_ms;
                    robj["ttft_max_ms"] = run.ttft_max_ms;
                    robj["vram_peak_gib"] = run.vram_peak_gib;
                    robj["vram_after_gib"] = run.vram_after_gib;
                    robj["kv_used_pages_after"] = run.kv_used_pages_after;
                    robj["arena_used_bytes"] = run.arena_used_bytes;
                    if (run.has_spec_stats) {
                        robj["spec_rounds"] = run.spec_rounds;
                        robj["spec_lane_rounds"] = run.spec_lane_rounds;
                        robj["proposed_drafts"] = run.proposed_drafts;
                        robj["accepted_drafts"] = run.accepted_drafts;
                        robj["accept_rate"] = run.accept_rate;
                        robj["mean_accepted"] = run.mean_accepted;
                    }
                    robj["output_token_ids_sha256"] = run.output_token_ids_sha256;
                    robj["lane0_output_token_ids_sha256"] = run.lane0_output_token_ids_sha256;
                    robj["generated_token_counts"] = run.generated_token_counts;
                    if (!run.lane0_generated_ids.empty()) {
                        robj["lane0_generated_ids"] = run.lane0_generated_ids;
                    }
                }
                runs_arr.push_back(std::move(robj));
            }
            if (r.runs.size() == 1u && !r.runs[0].skipped) {
                const auto& run = r.runs[0];
                m["decode_tok_s_total"] = run.decode_tok_s_total;
                m["decode_tok_s_per_user"] = run.decode_tok_s_per_user;
                m["prefill_tok_s"] = run.prefill_tok_s;
                m["ttft_p50_ms"] = run.ttft_p50_ms;
                m["ttft_max_ms"] = run.ttft_max_ms;
                m["vram_peak_gib"] = run.vram_peak_gib;
                m["early_eos_count"] = run.early_eos_count;
                m["output_token_ids_sha256"] = run.output_token_ids_sha256;
                if (run.has_spec_stats) {
                    m["accept_rate"] = run.accept_rate;
                    m["mean_accepted"] = run.mean_accepted;
                }
            }
            m["runs"] = std::move(runs_arr);
        }
        entry["metrics"] = std::move(m);
        arr.push_back(std::move(entry));
    }
    root["cases"] = std::move(arr);
    return root.dump(2) + "\n";
}

}
