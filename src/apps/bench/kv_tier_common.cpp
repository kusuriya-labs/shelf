#include "kv_tier_common.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <linux/io_uring.h>
#include <limits>
#include <sstream>
#include <sys/syscall.h>
#include <unistd.h>

namespace shelf::bench {
namespace {

bool parse_u32_strict(const char* s, uint32_t& out) {
    if (s == nullptr || *s < '0' || *s > '9') return false;
    const char* end = s + std::strlen(s);
    uint32_t v = 0u;
    const auto res = std::from_chars(s, end, v);
    if (res.ec != std::errc{} || res.ptr != end) return false;
    out = v;
    return true;
}

bool parse_u64_strict(const char* s, uint64_t& out) {
    if (s == nullptr || *s < '0' || *s > '9') return false;
    const char* end = s + std::strlen(s);
    uint64_t v = 0u;
    const auto res = std::from_chars(s, end, v);
    if (res.ec != std::errc{} || res.ptr != end) return false;
    out = v;
    return true;
}

bool parse_int_strict(const char* s, int& out) {
    if (s == nullptr || *s == '\0') return false;
    const char* end = s + std::strlen(s);
    int v = 0;
    const auto res = std::from_chars(s, end, v);
    if (res.ec != std::errc{} || res.ptr != end) return false;
    out = v;
    return true;
}

bool parse_kv_dtype_local(const std::string& raw,
                          shelf::kernel::KVCacheDType& dtype,
                          shelf::kernel::RotG4KVCacheFormat& rotg4) {
    rotg4 = shelf::kernel::RotG4KVCacheFormat{};
    if (raw == "bf16") {
        dtype = shelf::kernel::KVCacheDType::BF16;
        return true;
    }
    if (raw == "fp8") {
        dtype = shelf::kernel::KVCacheDType::FP8_E4M3;
        return true;
    }
    if (shelf::kernel::parse_rotg4_kv_cache_format(raw, rotg4)) {
        dtype = shelf::kernel::KVCacheDType::ROTG4;
        return true;
    }
    return false;
}

bool parse_contexts_csv(const std::string& csv,
                        std::vector<uint32_t>& out,
                        std::string& error) {
    out.clear();
    if (csv.empty()) {
        error = "--contexts must not be empty";
        return false;
    }
    std::size_t start = 0u;
    while (start <= csv.size()) {
        const std::size_t comma = csv.find(',', start);
        const std::string item = csv.substr(
            start, comma == std::string::npos ? std::string::npos : comma - start);
        uint32_t v = 0u;
        if (!parse_u32_strict(item.c_str(), v) || v == 0u || (v % 16u) != 0u) {
            error = "invalid --contexts value '" + item +
                    "' (expected positive multiple of 16)";
            return false;
        }
        out.push_back(v);
        if (comma == std::string::npos) break;
        start = comma + 1u;
    }
    if (out.empty()) {
        error = "--contexts must contain at least one value";
        return false;
    }
    return true;
}

}  // namespace

bool BenchScratchDir::create(const std::string& parent, std::string& error) {
    std::error_code ec;
    std::filesystem::create_directories(parent, ec);
    if (ec) {
        error = ec.message();
        return false;
    }
    std::string pattern = (std::filesystem::path(parent) / "shelf-XXXXXX").string();
    if (!::mkdtemp(pattern.data())) {
        error = std::strerror(errno);
        return false;
    }
    path = std::move(pattern);
    return true;
}

bool BenchScratchDir::clean(std::string& error) {
    if (path.empty()) return true;
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
    if (ec) {
        error = ec.message();
        return false;
    }
    path.clear();
    return true;
}

BenchScratchDir::~BenchScratchDir() {
    std::string error;
    if (!clean(error)) std::fprintf(stderr, "L3 cleanup: %s\n", error.c_str());
}

std::string format_context_label(uint32_t tokens) {
    if (tokens >= 1024u && (tokens % 1024u) == 0u) {
        return std::to_string(tokens / 1024u) + "Ki";
    }
    return std::to_string(tokens);
}

std::string probe_io_uring_backend() {
    io_uring_params params{};
    const long fd = ::syscall(SYS_io_uring_setup, 128u, &params);
    if (fd >= 0L) {
        (void)::close(static_cast<int>(fd));
        return "io_uring";
    }
    return "o_direct_sync";
}

double compute_percentile(std::vector<double> vals, double p) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const double clamped_p = std::clamp(p, 0.0, 100.0);
    const double idx = (clamped_p / 100.0) * static_cast<double>(vals.size() - 1u);
    const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
    const std::size_t hi = static_cast<std::size_t>(std::ceil(idx));
    const double frac = idx - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

double round1(double v) {
    return std::round(v * 10.0) / 10.0;
}

double round2(double v) {
    return std::round(v * 100.0) / 100.0;
}

bool load_token_ids_file(const std::string& path,
                         std::vector<int32_t>& out,
                         std::string& error) {
    out.clear();
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        error = "failed to open token corpus file: " + path;
        return false;
    }
    std::string token;
    while (ifs >> token) {
        int32_t id = 0;
        const char* begin = token.data();
        const char* end = token.data() + token.size();
        const auto res = std::from_chars(begin, end, id);
        if (res.ec != std::errc{} || res.ptr != end || id < 0) {
            error = "invalid token id '" + token + "' in " + path;
            out.clear();
            return false;
        }
        out.push_back(id);
    }
    if (out.empty()) {
        error = "token corpus file is empty: " + path;
        return false;
    }
    return true;
}

bool write_text_file_atomic(const std::string& path,
                            const std::string& content,
                            std::string& error) {
    namespace fs = std::filesystem;
    if (path.empty()) {
        error = "output path is empty";
        return false;
    }
    std::error_code ec;
    const fs::path dst(path);
    const fs::path parent = dst.parent_path();
    if (!parent.empty()) {
        fs::create_directories(parent, ec);
        if (ec) {
            error = "failed to create output directory '" + parent.string() +
                    "': " + ec.message();
            return false;
        }
    }
    std::string tmp = (parent / (dst.filename().string() + ".XXXXXX")).string();
    const int fd = ::mkstemp(tmp.data());
    if (fd < 0) {
        error = "failed to create temporary output file: " + std::string(std::strerror(errno));
        return false;
    }
    std::size_t done = 0;
    while (done < content.size()) {
        const auto n = ::write(fd, content.data() + done, content.size() - done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        done += static_cast<std::size_t>(n);
    }
    if (::close(fd) != 0 || done != content.size()) {
        error = "failed to write temporary output file: " + tmp;
        fs::remove(tmp, ec);
        return false;
    }
    fs::rename(tmp, dst, ec);
    if (ec) {
        error = "failed to rename '" + tmp + "' to '" + dst.string() +
                "': " + ec.message();
        fs::remove(tmp, ec);
        return false;
    }
    return true;
}

std::string kv_tier_usage_text() {
    return
        "Usage: shelf-bench kv-tier [options]\n"
        "\n"
        "Measure Cold / L1 VRAM / L2 Host RAM / L3 NVMe SSD prefix-reuse tiers.\n"
        "\n"
        "Options:\n"
        "  --model-dir PATH        model directory (required)\n"
        "  --prompt-corpus PATH    whitespace-separated int32 token IDs (required)\n"
        "  --suffix-corpus PATH    optional suffix token IDs (default: slice after prefix)\n"
        "  --out PATH              output JSON file path (required)\n"
        "  --contexts CSV          comma-separated prefix lengths (default: 16384,131072)\n"
        "  --suffix-tokens N       suffix token count per context (default: 128)\n"
        "  --max-new N             decode tokens per measurement (default: 16)\n"
        "  --kv-cache-dtype SPEC   bf16 | fp8 | rotg4[:FORMAT] (default: rotg4:k4v4:s0;\n"
        "                          kv-tier requires :s0 for RotG4)\n"
        "  --kv-vram-tokens N      cap RotG4 VRAM KV tokens and offload older pages to Host L2 (default 0)\n"
        "  --kv-vram-sink-tokens N  leading sink tokens kept resident in VRAM (default 512)\n"
        "  --kv-l2-cache-mb MODE   far VRAM 8-way LRU cache: auto | 0 | N (default auto)\n"
        "  --l1-checkpoints N      L1 prefix cache checkpoints (default: 4)\n"
        "  --l2-mib N              kv-tier L2 host RAM capacity in MiB (default: 2048)\n"
        "  --l3-mib N              kv-tier L3 NVMe SSD capacity in MiB (default: 8192)\n"
        "  --l3-dir PATH           temporary L3 directory (default: /tmp/shelf_kv_tier_bench)\n"
        "  --device ID             GPU device index (default: 0)\n"
        "  -h, --help              show this help\n";
}

bool parse_kv_tier_cli(int argc, char** argv,
                       KvTierBenchOptions& opts,
                       bool& help_requested,
                       std::string& error) {
    help_requested = false;
    error.clear();
    opts = KvTierBenchOptions{};

    auto require_value = [&](int& idx, const char* flag, const char*& val) -> bool {
        if (idx + 1 >= argc) {
            error = std::string("missing value for ") + flag;
            return false;
        }
        val = argv[++idx];
        return true;
    };

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const char* val = nullptr;
        if (arg == "-h" || arg == "--help") {
            help_requested = true;
            return true;
        } else if (arg == "--model-dir") {
            if (!require_value(i, "--model-dir", val)) return false;
            opts.model_dir = val;
        } else if (arg == "--prompt-corpus") {
            if (!require_value(i, "--prompt-corpus", val)) return false;
            opts.prompt_corpus = val;
        } else if (arg == "--suffix-corpus") {
            if (!require_value(i, "--suffix-corpus", val)) return false;
            opts.suffix_corpus = val;
        } else if (arg == "--out") {
            if (!require_value(i, "--out", val)) return false;
            opts.out_path = val;
        } else if (arg == "--contexts") {
            if (!require_value(i, "--contexts", val)) return false;
            if (!parse_contexts_csv(val, opts.contexts, error)) return false;
        } else if (arg == "--suffix-tokens") {
            if (!require_value(i, "--suffix-tokens", val)) return false;
            if (!parse_u32_strict(val, opts.suffix_tokens) || opts.suffix_tokens == 0u) {
                error = "bad --suffix-tokens (expected positive integer)";
                return false;
            }
        } else if (arg == "--max-new") {
            if (!require_value(i, "--max-new", val)) return false;
            if (!parse_u32_strict(val, opts.max_new) || opts.max_new == 0u) {
                error = "bad --max-new (expected positive integer)";
                return false;
            }
        } else if (arg == "--kv-cache-dtype") {
            if (!require_value(i, "--kv-cache-dtype", val)) return false;
            opts.kv_cache_dtype = val;
            if (!parse_kv_dtype_local(opts.kv_cache_dtype, opts.kv_dtype, opts.rotg4_format)) {
                error = "bad --kv-cache-dtype: " + opts.kv_cache_dtype;
                return false;
            }
        } else if (arg == "--kv-vram-tokens") {
            if (!require_value(i, "--kv-vram-tokens", val)) return false;
            if (!parse_u32_strict(val, opts.kv_vram_tokens)) {
                error = "bad --kv-vram-tokens";
                return false;
            }
        } else if (arg == "--kv-vram-sink-tokens") {
            if (!require_value(i, "--kv-vram-sink-tokens", val)) return false;
            if (!parse_u32_strict(val, opts.kv_vram_sink_tokens)) {
                error = "bad --kv-vram-sink-tokens";
                return false;
            }
        } else if (arg == "--kv-l2-cache-mb") {
            if (!require_value(i, "--kv-l2-cache-mb", val)) return false;
            if (!shelf::state::parse_kv_l2_cache_mb(val, opts.kv_l2_cache)) {
                error = "bad --kv-l2-cache-mb (expected auto, 0, or positive MiB)";
                return false;
            }
        } else if (arg == "--l1-checkpoints") {
            if (!require_value(i, "--l1-checkpoints", val)) return false;
            if (!parse_u32_strict(val, opts.l1_checkpoints) ||
                opts.l1_checkpoints == 0u || opts.l1_checkpoints > 65535u) {
                error = "bad --l1-checkpoints (expected 1..65535)";
                return false;
            }
        } else if (arg == "--l2-mib") {
            if (!require_value(i, "--l2-mib", val)) return false;
            if (!parse_u64_strict(val, opts.l2_mib) || opts.l2_mib == 0u || opts.l2_mib > (UINT64_MAX >> 20)) {
                error = "bad --l2-mib (expected positive integer)";
                return false;
            }
        } else if (arg == "--l3-mib") {
            if (!require_value(i, "--l3-mib", val)) return false;
            if (!parse_u64_strict(val, opts.l3_mib) || opts.l3_mib == 0u || opts.l3_mib > (UINT64_MAX >> 20)) {
                error = "bad --l3-mib (expected positive integer)";
                return false;
            }
        } else if (arg == "--l3-dir") {
            if (!require_value(i, "--l3-dir", val)) return false;
            opts.l3_dir = val;
            if (opts.l3_dir.empty()) {
                error = "--l3-dir must not be empty";
                return false;
            }
        } else if (arg == "--device") {
            if (!require_value(i, "--device", val)) return false;
            if (!parse_int_strict(val, opts.device) || opts.device < 0) {
                error = "bad --device (expected non-negative integer)";
                return false;
            }
        } else {
            error = "unknown argument: " + arg;
            return false;
        }
    }

    if (opts.model_dir.empty()) {
        error = "--model-dir is required";
        return false;
    }
    if (opts.prompt_corpus.empty()) {
        error = "--prompt-corpus is required";
        return false;
    }
    if (opts.out_path.empty()) {
        error = "--out is required";
        return false;
    }
    const uint64_t max_ctx = *std::max_element(opts.contexts.begin(), opts.contexts.end());
    if (max_ctx + opts.suffix_tokens + opts.max_new + 256 > INT32_MAX) {
        error = "context and generation length exceed the supported sequence length";
        return false;
    }
    if (opts.kv_dtype == shelf::kernel::KVCacheDType::ROTG4 &&
        opts.rotg4_format.sink_tokens != 0u) {
        error = "kv-tier requires :s0 for RotG4 KV cache (e.g. rotg4:k4v4:s0); got '" +
                opts.kv_cache_dtype + "'";
        return false;
    }
    return true;
}

std::string serialize_kv_tier_report_json(const KvTierBenchReport& report) {
    nlohmann::json root;
    root["schema_version"] = report.schema_version;
    root["benchmark"] = report.benchmark;
    root["model_dir"] = report.model_dir;
    root["kv_dtype"] = report.kv_dtype;
    root["suffix_tokens"] = report.suffix_tokens;
    root["max_new"] = report.max_new;
    root["l1_checkpoints"] = report.l1_checkpoints;
    root["l2_mib"] = report.l2_mib;
    root["l3_mib"] = report.l3_mib;
    root["io_backend"] = report.io_backend;
    root["geometry"] = {
        {"kv_page_bytes", report.geometry.kv_page_bytes},
        {"page_tokens", report.geometry.page_tokens},
        {"attention_layers", report.geometry.attention_layers},
        {"num_kv_heads", report.geometry.num_kv_heads},
        {"head_dim", report.geometry.head_dim},
        {"kv_total_pages", report.geometry.kv_total_pages},
        {"kv_reserved_bytes", report.geometry.kv_reserved_bytes},
        {"gdn_state_bytes", report.geometry.gdn_state_bytes},
    };
    nlohmann::json contexts = nlohmann::json::array();
    for (const auto& ctx : report.contexts) {
        nlohmann::json tiers = nlohmann::json::array();
        for (const auto& t : ctx.tiers) {
            nlohmann::json tj = {
                {"id", t.id},
                {"label", t.label},
                {"ttft_ms", round1(t.ttft_ms)},
                {"prefill_ms", round1(t.prefill_ms)},
                {"restore_ms", t.restore_ms.has_value()
                    ? nlohmann::json(round2(*t.restore_ms))
                    : nlohmann::json(nullptr)},
                {"restored_tokens", t.restored_tokens},
                {"effective_prefill_tps", t.effective_prefill_tps},
                {"speedup_vs_cold", round1(t.speedup_vs_cold)},
                {"restore_gb_s", t.restore_gb_s.has_value()
                    ? nlohmann::json(round1(*t.restore_gb_s))
                    : nlohmann::json(nullptr)},
                {"parity_exact", t.parity_exact},
                {"l2_hits", t.l2_hits},
                {"l3_hits", t.l3_hits},
                {"l3_bytes_read", t.l3_bytes_read},
                {"crc_failures", t.crc_failures},
                {"active_leases", t.active_leases},
            };
            if (t.parity_vs_l1.has_value()) {
                tj["parity_vs_l1"] = *t.parity_vs_l1;
            }
            tiers.push_back(std::move(tj));
        }
        contexts.push_back({
            {"ctx", ctx.ctx},
            {"prefix_tokens", ctx.prefix_tokens},
            {"suffix_tokens", ctx.suffix_tokens},
            {"transfer_bytes", ctx.transfer_bytes},
            {"logical_kv_bytes", ctx.logical_kv_bytes},
            {"l2_bytes_used_after_seed", ctx.l2_bytes_used_after_seed},
            {"decode_step_ms", round2(ctx.decode_step_ms)},
            {"tiers", std::move(tiers)},
        });
    }
    root["contexts"] = std::move(contexts);
    return root.dump(2) + "\n";
}

std::string multi_turn_usage_text() {
    return
        "Usage: shelf-bench multi-turn [options]\n"
        "\n"
        "Measure multi-turn agentic serving across prefix cache / KV tier modes.\n"
        "\n"
        "Options:\n"
        "  --model-dir PATH            model directory (required)\n"
        "  --prompt-corpus PATH        whitespace-separated int32 token IDs (required)\n"
        "  --suffix-corpus PATH        optional per-turn prompt token IDs\n"
        "  --out PATH                  output JSON file path (required)\n"
        "  --mode MODE                 all | cache_off | l1_only | l1_l2_ram | l1_l2_l3_ssd\n"
        "                              (default: all)\n"
        "  --sessions N                total concurrent-pool sessions (default: 12)\n"
        "  --turns N                   turns per session (default: 8)\n"
        "  --prefix-tokens N           initial prefix length per session (default: 16384)\n"
        "  --turn-prompt-tokens N      appended user tokens per turn > 0 (default: 128)\n"
        "  --turn-gen-tokens N         generated tokens per turn (default: 128)\n"
        "  --max-conc N                concurrent sessions per wave (default: 4)\n"
        "  --l1-checkpoints N          L1 prefix cache checkpoints (default: 4)\n"
        "  --l2-mib N                  kv-tier L2 host RAM capacity in MiB (default: 2048)\n"
        "  --l3-mib N                  kv-tier L3 NVMe SSD capacity in MiB (default: 8192)\n"
        "  --kv-cache-dtype SPEC       bf16 | fp8 | rotg4[:FORMAT] (default: rotg4:k4v4:s0;\n"
        "                              kv-tier modes require :s0 for RotG4)\n"
        "  --kv-vram-tokens N          cap RotG4 VRAM KV tokens and offload older pages to Host L2 (default 0)\n"
        "  --kv-vram-sink-tokens N     leading sink tokens kept resident in VRAM (default 512)\n"
        "  --kv-l2-cache-mb MODE       far VRAM 8-way LRU cache: auto | 0 | N (default auto)\n"
        "  --prefix-cache-policy MODE  geometric | keep-all | tip-only (default: geometric)\n"
        "  --l3-dir PATH               temporary L3 directory (default: /tmp/shelf_multi_turn_bench)\n"
        "  --mtp                       enable MTP speculative decoding (default: off)\n"
        "  --mtp-drafts N              MTP draft tokens per round 1..16 (implies --mtp; default: model default)\n"
        "  --device ID                 GPU device index (default: 0)\n"
        "  -h, --help                  show this help\n";
}

bool parse_multi_turn_cli(int argc, char** argv,
                          MultiTurnBenchOptions& opts,
                          bool& help_requested,
                          std::string& error) {
    help_requested = false;
    error.clear();
    opts = MultiTurnBenchOptions{};

    auto require_value = [&](int& idx, const char* flag, const char*& val) -> bool {
        if (idx + 1 >= argc) {
            error = std::string("missing value for ") + flag;
            return false;
        }
        val = argv[++idx];
        return true;
    };

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const char* val = nullptr;
        if (arg == "-h" || arg == "--help") {
            help_requested = true;
            return true;
        } else if (arg == "--model-dir") {
            if (!require_value(i, "--model-dir", val)) return false;
            opts.model_dir = val;
        } else if (arg == "--prompt-corpus") {
            if (!require_value(i, "--prompt-corpus", val)) return false;
            opts.prompt_corpus = val;
        } else if (arg == "--suffix-corpus") {
            if (!require_value(i, "--suffix-corpus", val)) return false;
            opts.suffix_corpus = val;
        } else if (arg == "--out") {
            if (!require_value(i, "--out", val)) return false;
            opts.out_path = val;
        } else if (arg == "--mode") {
            if (!require_value(i, "--mode", val)) return false;
            opts.mode = val;
            if (opts.mode != "all" && opts.mode != "cache_off" &&
                opts.mode != "l1_only" && opts.mode != "l1_l2_ram" &&
                opts.mode != "l1_l2_l3_ssd") {
                error = "bad --mode: " + opts.mode +
                        " (expected all|cache_off|l1_only|l1_l2_ram|l1_l2_l3_ssd)";
                return false;
            }
        } else if (arg == "--sessions") {
            if (!require_value(i, "--sessions", val)) return false;
            if (!parse_int_strict(val, opts.sessions) || opts.sessions <= 0) {
                error = "bad --sessions (expected positive integer)";
                return false;
            }
        } else if (arg == "--turns") {
            if (!require_value(i, "--turns", val)) return false;
            if (!parse_int_strict(val, opts.turns) || opts.turns <= 0) {
                error = "bad --turns (expected positive integer)";
                return false;
            }
        } else if (arg == "--prefix-tokens") {
            if (!require_value(i, "--prefix-tokens", val)) return false;
            if (!parse_int_strict(val, opts.prefix_tokens) ||
                opts.prefix_tokens < 32 || (opts.prefix_tokens % 16) != 0) {
                error = "bad --prefix-tokens (expected multiple of 16 and >= 32)";
                return false;
            }
        } else if (arg == "--turn-prompt-tokens") {
            if (!require_value(i, "--turn-prompt-tokens", val)) return false;
            if (!parse_int_strict(val, opts.turn_prompt_tokens) || opts.turn_prompt_tokens <= 0) {
                error = "bad --turn-prompt-tokens (expected positive integer)";
                return false;
            }
        } else if (arg == "--turn-gen-tokens") {
            if (!require_value(i, "--turn-gen-tokens", val)) return false;
            if (!parse_int_strict(val, opts.turn_gen_tokens) || opts.turn_gen_tokens <= 0) {
                error = "bad --turn-gen-tokens (expected positive integer)";
                return false;
            }
        } else if (arg == "--max-conc") {
            if (!require_value(i, "--max-conc", val)) return false;
            if (!parse_int_strict(val, opts.max_conc) || opts.max_conc <= 0) {
                error = "bad --max-conc (expected positive integer)";
                return false;
            }
        } else if (arg == "--l1-checkpoints") {
            if (!require_value(i, "--l1-checkpoints", val)) return false;
            if (!parse_int_strict(val, opts.l1_checkpoints) ||
                opts.l1_checkpoints <= 0 || opts.l1_checkpoints > 65535) {
                error = "bad --l1-checkpoints (expected 1..65535)";
                return false;
            }
        } else if (arg == "--l2-mib") {
            if (!require_value(i, "--l2-mib", val)) return false;
            if (!parse_u64_strict(val, opts.l2_mib) || opts.l2_mib == 0u || opts.l2_mib > (UINT64_MAX >> 20)) {
                error = "bad --l2-mib (expected positive integer)";
                return false;
            }
        } else if (arg == "--l3-mib") {
            if (!require_value(i, "--l3-mib", val)) return false;
            if (!parse_u64_strict(val, opts.l3_mib) || opts.l3_mib == 0u || opts.l3_mib > (UINT64_MAX >> 20)) {
                error = "bad --l3-mib (expected positive integer)";
                return false;
            }
        } else if (arg == "--kv-cache-dtype") {
            if (!require_value(i, "--kv-cache-dtype", val)) return false;
            opts.kv_cache_dtype = val;
            if (!parse_kv_dtype_local(opts.kv_cache_dtype, opts.kv_dtype, opts.rotg4_format)) {
                error = "bad --kv-cache-dtype: " + opts.kv_cache_dtype;
                return false;
            }
        } else if (arg == "--kv-vram-tokens") {
            if (!require_value(i, "--kv-vram-tokens", val)) return false;
            if (!parse_u32_strict(val, opts.kv_vram_tokens)) {
                error = "bad --kv-vram-tokens";
                return false;
            }
        } else if (arg == "--kv-vram-sink-tokens") {
            if (!require_value(i, "--kv-vram-sink-tokens", val)) return false;
            if (!parse_u32_strict(val, opts.kv_vram_sink_tokens)) {
                error = "bad --kv-vram-sink-tokens";
                return false;
            }
        } else if (arg == "--kv-l2-cache-mb") {
            if (!require_value(i, "--kv-l2-cache-mb", val)) return false;
            if (!shelf::state::parse_kv_l2_cache_mb(val, opts.kv_l2_cache)) {
                error = "bad --kv-l2-cache-mb (expected auto, 0, or positive MiB)";
                return false;
            }
        } else if (arg == "--prefix-cache-policy") {
            if (!require_value(i, "--prefix-cache-policy", val)) return false;
            opts.prefix_cache_policy_name = val;
            if (!shelf::inference::prefix::parse_prefix_cache_policy(
                    opts.prefix_cache_policy_name, opts.prefix_cache_policy)) {
                error = "bad --prefix-cache-policy (expected geometric, keep-all, or tip-only)";
                return false;
            }
        } else if (arg == "--l3-dir") {
            if (!require_value(i, "--l3-dir", val)) return false;
            opts.l3_dir = val;
            if (opts.l3_dir.empty()) {
                error = "--l3-dir must not be empty";
                return false;
            }
        } else if (arg == "--mtp") {
            opts.mtp = true;
        } else if (arg == "--mtp-drafts") {
            if (!require_value(i, "--mtp-drafts", val)) return false;
            if (!parse_u32_strict(val, opts.mtp_drafts) ||
                opts.mtp_drafts == 0u || opts.mtp_drafts > 16u) {
                error = "bad --mtp-drafts (expected 1..16)";
                return false;
            }
            opts.mtp = true;
        } else if (arg == "--device") {
            if (!require_value(i, "--device", val)) return false;
            if (!parse_int_strict(val, opts.device) || opts.device < 0) {
                error = "bad --device (expected non-negative integer)";
                return false;
            }
        } else {
            error = "unknown argument: " + arg;
            return false;
        }
    }

    if (opts.model_dir.empty()) {
        error = "--model-dir is required";
        return false;
    }
    if (opts.prompt_corpus.empty()) {
        error = "--prompt-corpus is required";
        return false;
    }
    if (opts.out_path.empty()) {
        error = "--out is required";
        return false;
    }
    if (int64_t(opts.prefix_tokens) + int64_t(opts.turns) *
            (int64_t(opts.turn_prompt_tokens) + opts.turn_gen_tokens) + 256 > INT32_MAX ||
        int64_t(opts.sessions) * opts.turns > INT32_MAX ||
        int64_t(opts.sessions) * 97 + 1400 > INT32_MAX) {
        error = "workload exceeds the supported integer range";
        return false;
    }
    const bool needs_tier = (opts.mode == "all" || opts.mode == "l1_l2_ram" ||
                             opts.mode == "l1_l2_l3_ssd");
    if (needs_tier && opts.kv_dtype == shelf::kernel::KVCacheDType::ROTG4 &&
        opts.rotg4_format.sink_tokens != 0u) {
        error = "kv-tier modes require :s0 for RotG4 KV cache (e.g. rotg4:k4v4:s0); got '" +
                opts.kv_cache_dtype + "'";
        return false;
    }
    return true;
}

std::vector<std::string> expand_multi_turn_modes(const std::string& mode) {
    if (mode == "all") {
        return {"cache_off", "l1_only", "l1_l2_ram", "l1_l2_l3_ssd"};
    }
    return {mode};
}

std::vector<std::vector<int>> build_multi_turn_wave_schedule(
    int sessions, int turns_per_session, int max_conc) {
    std::vector<std::vector<int>> waves;
    if (sessions <= 0 || turns_per_session <= 0 || max_conc <= 0) {
        return waves;
    }

    const int group_size = std::min(sessions, max_conc);
    std::vector<std::vector<int>> groups;
    for (int s = 0; s < sessions; s += group_size) {
        std::vector<int> g;
        const int end = std::min(sessions, s + group_size);
        for (int sid = s; sid < end; ++sid) g.push_back(sid);
        groups.push_back(std::move(g));
    }

    // Standard 3-group 24-wave 3-tier burst schedule for the canonical 12x8 c=4 workload.
    if (sessions == 12 && turns_per_session == 8 && max_conc == 4 && groups.size() == 3u) {
        static constexpr int kCanonicalGroups[] = {
            0, 0, 1, 1, 0, 0, 2, 2,
            1, 1, 0, 0, 1, 1, 2, 2,
            0, 0, 1, 1, 2, 2, 2, 2,
        };
        waves.reserve(24u);
        for (int g : kCanonicalGroups) {
            waves.push_back(groups[static_cast<std::size_t>(g)]);
        }
        return waves;
    }

    // Generalized burst schedule:
    // - For 3 groups, mirror the foreground(G0)/warm(G1)/background(G2) cadence in 2-turn bursts.
    // - For other group counts, cycle through groups in 2-turn bursts until all turns complete.
    std::vector<int> remaining(groups.size(), turns_per_session);
    auto emit_burst = [&](std::size_t g) {
        if (g >= groups.size() || remaining[g] <= 0) return;
        const int burst = std::min(2, remaining[g]);
        for (int b = 0; b < burst; ++b) {
            waves.push_back(groups[g]);
            --remaining[g];
        }
    };

    if (groups.size() == 3u) {
        static constexpr std::size_t kPattern[] = {0u, 1u, 0u, 2u, 1u, 0u, 1u, 2u};
        bool progress = true;
        while (progress) {
            progress = false;
            for (std::size_t g : kPattern) {
                if (remaining[g] > 0) {
                    emit_burst(g);
                    progress = true;
                }
            }
        }
    } else {
        bool progress = true;
        while (progress) {
            progress = false;
            for (std::size_t g = 0u; g < groups.size(); ++g) {
                if (remaining[g] > 0) {
                    emit_burst(g);
                    progress = true;
                }
            }
        }
    }
    return waves;
}

std::string serialize_multi_turn_report_json(const MultiTurnBenchReport& report) {
    nlohmann::json root;
    root["schema_version"] = report.schema_version;
    root["benchmark"] = report.benchmark;
    root["model_dir"] = report.model_dir;
    root["kv_dtype"] = report.kv_dtype;
    root["prefix_cache_policy"] = report.prefix_cache_policy;
    root["io_backend"] = report.io_backend;
    root["mtp_enabled"] = report.mtp_enabled;
    root["mtp_drafts"] = report.mtp_drafts;
    root["workload"] = {
        {"sessions", report.workload.sessions},
        {"turns_per_session", report.workload.turns_per_session},
        {"think_time_s", report.workload.think_time_s},
        {"prefix_tokens", report.workload.prefix_tokens},
        {"turn_prompt_tokens", report.workload.turn_prompt_tokens},
        {"turn_gen_tokens", report.workload.turn_gen_tokens},
        {"max_conc", report.workload.max_conc},
        {"l1_checkpoints", report.workload.l1_checkpoints},
        {"l2_mib", report.workload.l2_mib},
        {"l3_mib", report.workload.l3_mib},
        {"kv_page_bytes", report.workload.kv_page_bytes},
        {"gdn_state_bytes", report.workload.gdn_state_bytes},
        {"working_set_gib", round2(report.workload.working_set_gib)},
        {"vram_kv_budget_gib", round2(report.workload.vram_kv_budget_gib)},
        {"overflow_ratio", round2(report.workload.overflow_ratio)},
    };
    nlohmann::json modes = nlohmann::json::array();
    for (const auto& m : report.modes) {
        modes.push_back({
            {"id", m.id},
            {"label", m.label},
            {"short_label", m.short_label},
            {"total_wall_s", round2(m.total_wall_s)},
            {"total_turns", m.total_turns},
            {"total_gen_tokens", m.total_gen_tokens},
            {"total_prompt_tokens", m.total_prompt_tokens},
            {"total_restored_tokens", m.total_restored_tokens},
            {"total_throughput_tps", round1(m.total_throughput_tps)},
            {"p90_interactivity_tps", round1(m.p90_interactivity_tps)},
            {"p50_ttft_ms", round1(m.p50_ttft_ms)},
            {"p90_ttft_ms", round1(m.p90_ttft_ms)},
            {"hit_rate_total_pct", round1(m.hit_rate_total_pct)},
            {"hit_rate_l1_pct", round1(m.hit_rate_l1_pct)},
            {"hit_rate_l2_pct", round1(m.hit_rate_l2_pct)},
            {"hit_rate_l3_pct", round1(m.hit_rate_l3_pct)},
            {"recompute_avoided_pct", round1(m.recompute_avoided_pct)},
            {"counts", {
                {"l1", m.count_l1},
                {"l2", m.count_l2},
                {"l3", m.count_l3},
                {"miss", m.count_miss},
            }},
            {"prefix_stats", {
                {"hits", m.prefix_stats.hits},
                {"misses", m.prefix_stats.misses},
                {"restores", m.prefix_stats.restores},
                {"tier_offloads", m.prefix_stats.tier_offloads},
                {"tier_hits", m.prefix_stats.tier_hits},
                {"tier_restores", m.prefix_stats.tier_restores},
                {"entries_evicted", m.prefix_stats.entries_evicted},
            }},
            {"kv_tier_stats", {
                {"l2_hits", m.kv_tier_stats.l2_hits},
                {"l3_hits", m.kv_tier_stats.l3_hits},
                {"l2_evictions", m.kv_tier_stats.l2_evictions},
                {"l3_bytes_written", m.kv_tier_stats.l3_bytes_written},
                {"l3_bytes_read", m.kv_tier_stats.l3_bytes_read},
                {"crc_failures", m.kv_tier_stats.crc_failures},
                {"active_leases", m.kv_tier_stats.active_leases},
            }},
            {"mtp_mean_accept", round2(m.mtp_mean_accept)},
            {"mtp_accept_rate", round2(m.mtp_accept_rate)},
            {"mtp_stats", {
                {"rounds", m.mtp_rounds},
                {"lane_rounds", m.mtp_lane_rounds},
                {"proposed_drafts", m.mtp_proposed_drafts},
                {"accepted_drafts", m.mtp_accepted_drafts},
            }},
        });
    }
    root["modes"] = std::move(modes);
    return root.dump(2) + "\n";
}

}  // namespace shelf::bench
