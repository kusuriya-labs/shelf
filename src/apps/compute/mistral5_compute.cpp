#include "device_list.h"

#include <shelf/io/token_ids.h>
#include <shelf/models/mistral5/backend.h>
#include <shelf/models/mistral5/cli.h>
#include <shelf/models/mistral5/config.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace shelf::mistral5 {
namespace {

using Json = nlohmann::json;

void reply_json(const Json& ev) {
    std::cout << ev.dump() << std::endl;
}

bool parse_u32(std::string_view s, std::uint32_t& out) {
    const auto r = std::from_chars(s.data(), s.data() + s.size(), out);
    return r.ec == std::errc{} && r.ptr == s.data() + s.size();
}

bool parse_f32(const char* s, float& out) {
    if (s == nullptr || *s == '\0') return false;
    char* end = nullptr;
    const float v = std::strtof(s, &end);
    if (end == s || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

void print_usage(FILE* f) {
    std::fprintf(
        f,
        "usage: shelf-compute mistral5 [serve] --model-dir DIR [options]\n"
        "  --model-dir DIR          Mistral 5 model directory (params.json)\n"
        "  --device LIST            Comma-separated GPU indices (TP=1/2/4)\n"
        "  --max-seq-len N          Maximum sequence length (default: 4096)\n"
        "  --kv-cache-dtype MODE    auto|fp8|bf16 (default: auto)\n"
        "  --dcp MODE               auto|on|off Decode Context Parallelism (default: auto)\n"
        "  --mtp-drafts N           Max MTP draft depth 0..3 (-1=auto via SHELF_MISTRAL5_MTP_DRAFTS)\n"
        "  --dyn-k MODE             auto|on|off Unified Host Dyn-K (default: auto)\n"
        "  --arena-gib G            Fixed VRAM arena per rank in GiB (0=auto)\n"
        "  --input-ids-file PATH    Prompt token IDs file (single request)\n"
        "  --new-tokens N           Number of tokens to generate (default: 32)\n"
        "  --temperature T          Sampling temperature (default: 0.0)\n"
        "  --top-p P                Nucleus sampling top_p (default: 1.0)\n"
        "  --min-p M                Min-p sampling threshold (default: 0.005)\n"
        "  --top-k K                Top-k sampling (default: 0)\n"
        "  --seed S                 RNG seed (default: 0)\n"
        "  --dump-logits PATH       Dump final float32 logits binary to PATH\n"
        "  --resolve-parallel       Print resolved TP/EP JSON and exit\n");
}

std::vector<std::int32_t> parse_tokens(const Json& req, std::uint32_t vocab) {
    const auto& ids = req.at("input_ids");
    if (!ids.is_array()) throw std::invalid_argument("input_ids must be an array");
    for (const auto& id : ids) {
        if (!id.is_number_unsigned() || id.get<std::uint64_t>() >= vocab) {
            throw std::invalid_argument("input_ids contains an invalid token");
        }
    }
    return ids.get<std::vector<std::int32_t>>();
}

int run_serve_loop(Executor& exec, std::uint32_t max_seq_len) {
    reply_json({
        {"event", "ready"},
        {"protocol_version", 1},
        {"backend", "mistral5"},
        {"vocab_size", exec.config().vocab_size},
        {"max_seq_len", max_seq_len},
        {"capabilities", {
            {"prefix_cache", false},
            {"min_p", true},
            {"mtp", exec.mtp_enabled()},
            {"max_mtp_drafts", exec.max_mtp_drafts()},
            {"dyn_k", exec.dyn_k_enabled()},
            {"reasoning_effort", Json::array({"low", "high", "max"})},
        }},
    });

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        Json req;
        try {
            req = Json::parse(line);
        } catch (const std::exception& e) {
            reply_json({{"event", "error"}, {"message", std::string("invalid json: ") + e.what()}});
            continue;
        }
        if (!req.is_object() || !req.contains("op") || !req.at("op").is_string()) {
            reply_json({{"event", "error"}, {"message", "request requires an op string"}});
            continue;
        }
        const std::string op = req.at("op").get<std::string>();
        const auto req_id = req.contains("request_id") ? req.at("request_id") :
            (req.contains("id") ? req.at("id") : Json(0));
        auto reply_request = [&](Json ev) {
            if (req.contains("request_id")) ev["request_id"] = req_id;
            if (ev.contains("token")) ev["token_id"] = ev.at("token");
            reply_json(ev);
        };
        if (op == "ping") {
            reply_json({
                {"event", "pong"},
                {"protocol_version", 1},
                {"capabilities", {{"prefix_cache", false}, {"min_p", true}, {"max_seq_len", max_seq_len}}},
            });
            continue;
        }
        if (op == "shutdown" || op == "quit") {
            reply_json({{"event", "shutdown"}});
            return 0;
        }
        if (op == "stats") {
            Json ranks_json = Json::array();
            std::uint64_t total_arena_used = 0u;
            std::uint64_t total_arena_cap = 0u;
            std::uint64_t total_weights = 0u;
            for (const auto& rr : exec.residency().ranks) {
                const std::uint64_t used = rr.arena ? rr.arena->used() : 0u;
                const std::uint64_t cap = rr.arena ? rr.arena->capacity() : 0u;
                total_arena_used += used;
                total_arena_cap += cap;
                total_weights += rr.weights.total_weight_bytes;
                ranks_json.push_back({
                    {"rank", rr.tp_rank},
                    {"device_id", rr.device_id},
                    {"arena_used_bytes", used},
                    {"arena_capacity_bytes", cap},
                    {"weight_bytes", rr.weights.total_weight_bytes},
                    {"fp8_kv_cache", rr.state.fp8_kv_cache},
                    {"fp8_indexer", rr.state.fp8_indexer},
                });
            }
            const auto& ms = exec.mtp_stats();
            reply_json({
                {"event", "stats"},
                {"max_concurrent_requests", 1},
                {"slot_tokens", max_seq_len},
                {"kv", {{"page_tokens", max_seq_len}, {"total_pages", 1}, {"used_pages", 0},
                        {"free_pages", 1}, {"capacity_tokens", max_seq_len}, {"free_tokens", max_seq_len},
                        {"active_requests", 0}, {"queued_requests", 0}, {"overcommit_pages", 0},
                        {"banker_safe", true}}},
                {"active_requests", 0},
                {"queued_requests", 0},
                {"tp_size", exec.residency().tp_size},
                {"dcp_enabled", exec.residency().dcp_enabled},
                {"dcp_page_size", exec.residency().dcp_page_size},
                {"p2p_enabled", exec.residency().p2p_enabled},
                {"mtp_enabled", exec.mtp_enabled()},
                {"max_mtp_drafts", exec.max_mtp_drafts()},
                {"dyn_k_enabled", exec.dyn_k_enabled()},
                {"mtp_stats", {
                    {"rounds", ms.rounds},
                    {"draft_tokens", ms.draft_tokens},
                    {"accepted_tokens", ms.accepted_tokens},
                    {"emitted_tokens", ms.emitted_tokens},
                    {"avg_accept_len", ms.avg_accept_len()},
                    {"accept_rate", ms.accept_rate()},
                    {"early_stopped_rounds", ms.early_stopped_rounds},
                    {"dyn_k_histogram", Json::array({
                        ms.dyn_k_histogram[0], ms.dyn_k_histogram[1],
                        ms.dyn_k_histogram[2], ms.dyn_k_histogram[3]
                    })},
                }},
                {"arena_used_bytes", total_arena_used},
                {"arena_capacity_bytes", total_arena_cap},
                {"weight_bytes", total_weights},
                {"ranks", ranks_json},
            });
            continue;
        }
        if (op == "forward_logits") {
            try {
                std::vector<std::int32_t> prompt = parse_tokens(req, exec.config().vocab_size);
                const bool all_positions = req.value("all_positions", false);
                const std::string dump_path = req.value("dump_path", std::string());
                if (prompt.empty() || prompt.size() > max_seq_len) {
                    reply_request({{"event", "error"}, {"id", req_id}, {"message", "invalid prompt length"}});
                    continue;
                }
                Status rst = exec.reset();
                if (!rst.ok()) {
                    reply_request({{"event", "error"}, {"id", req_id}, {"message", rst.message()}});
                    continue;
                }
                const auto t0 = std::chrono::steady_clock::now();
                auto lr = all_positions
                    ? exec.forward_all_logits(prompt)
                    : exec.forward_last_logits(prompt);
                const auto t1 = std::chrono::steady_clock::now();
                if (!lr.ok()) {
                    reply_request({{"event", "error"}, {"id", req_id}, {"message", lr.status().message()}});
                    continue;
                }
                const auto& logits = lr.value();
                if (!dump_path.empty()) {
                    std::ofstream out(dump_path, std::ios::binary);
                    if (!out.is_open()) {
                        reply_request({{"event", "error"}, {"id", req_id}, {"message", "cannot open dump_path"}});
                        continue;
                    }
                    out.write(reinterpret_cast<const char*>(logits.data()),
                              static_cast<std::streamsize>(logits.size() * sizeof(float)));
                    out.close();
                    if (!out) throw std::runtime_error("cannot write dump_path");
                }
                const std::size_t vocab = exec.config().vocab_size;
                const std::size_t rows_out = all_positions ? prompt.size() : 1u;
                const float* last_row = logits.data() + (rows_out - 1u) * vocab;
                const std::int32_t last_argmax = static_cast<std::int32_t>(
                    std::distance(last_row, std::max_element(last_row, last_row + vocab)));
                const double elapsed_ms =
                    std::chrono::duration<double, std::milli>(t1 - t0).count();
                reply_request({
                    {"event", "logits_done"},
                    {"id", req_id},
                    {"rows", rows_out},
                    {"vocab_size", vocab},
                    {"last_argmax", last_argmax},
                    {"elapsed_ms", elapsed_ms},
                });
            } catch (const std::exception& e) {
                reply_request({{"event", "error"}, {"id", req_id}, {"message", e.what()}});
            }
            continue;
        }
        if (op == "cancel") {
            continue;
        }
        if (op != "generate") {
            reply_request({{"event", "error"}, {"message", "unsupported op: " + op}});
            continue;
        }

        try {
            std::vector<std::int32_t> prompt = parse_tokens(req, exec.config().vocab_size);
            for (const char* name : {"max_new_tokens", "top_k", "seed"}) {
                if (req.contains(name) && (!req.at(name).is_number_unsigned() ||
                    (std::string_view(name) != "seed" && req.at(name).get<std::uint64_t>() > UINT32_MAX))) {
                    throw std::invalid_argument("invalid unsigned generation parameter");
                }
            }
            const std::uint32_t max_new = req.value("max_new_tokens", 32u);
            const bool ignore_eos = req.value("ignore_eos", false);
            runtime::SamplingConfig sc{};
            sc.temperature = req.value("temperature", 1.0f);
            sc.top_p = req.value("top_p", 1.0f);
            sc.min_p = req.value("min_p", 0.005f);
            sc.top_k = req.value("top_k", 0u);
            sc.seed = req.value("seed", 0ull);
            std::uint64_t rng = sc.seed == 0u ? 0x243f6a8885a308d3ull : sc.seed;

            if (!std::isfinite(sc.temperature) || sc.temperature < 0.0f ||
                !std::isfinite(sc.top_p) || sc.top_p <= 0.0f || sc.top_p > 1.0f ||
                !std::isfinite(sc.min_p) || sc.min_p < 0.0f || sc.min_p > 1.0f) {
                throw std::invalid_argument("invalid sampling parameters");
            }
            if (prompt.empty() || max_new == 0u || prompt.size() + max_new > max_seq_len) {
                reply_request({{"event", "error"}, {"id", req_id}, {"message", "invalid prompt or context length"}});
                continue;
            }
            Status rst = exec.reset();
            if (!rst.ok()) {
                reply_request({{"event", "error"}, {"id", req_id}, {"message", rst.message()}});
                continue;
            }

            std::vector<std::int32_t> generated;
            generated.reserve(max_new);
            std::string finish_reason = "length";
            std::int32_t cur_tok = -1;
            double prefill_ms = 0.0;
            double decode_ms = 0.0;
            exec.reset_mtp_stats();
            if (exec.mtp_enabled()) {
                std::uint64_t sample_idx = 0u;
                const auto p_t0 = std::chrono::steady_clock::now();
                auto first_r = exec.prefill_speculative(prompt, sc, sample_idx);
                const auto p_t1 = std::chrono::steady_clock::now();
                prefill_ms = std::chrono::duration<double, std::milli>(p_t1 - p_t0).count();
                if (!first_r.ok()) {
                    reply_request({{"event", "error"}, {"id", req_id}, {"message", first_r.status().message()}});
                    finish_reason = "error";
                } else {
                    cur_tok = first_r.value();
                    ++sample_idx;
                    generated.push_back(cur_tok);
                    reply_request({{"event", "token"}, {"id", req_id}, {"token", cur_tok}});
                    if (!ignore_eos && cur_tok == kMistral5EosTokenId) {
                        finish_reason = "stop";
                    }
                    while (finish_reason == "length" && generated.size() < max_new) {
                        const std::uint32_t rem = max_new - static_cast<std::uint32_t>(generated.size());
                        const auto d_t0 = std::chrono::steady_clock::now();
                        auto rr_step = exec.speculative_decode_round(cur_tok, rem, sc, sample_idx);
                        const auto d_t1 = std::chrono::steady_clock::now();
                        decode_ms += std::chrono::duration<double, std::milli>(d_t1 - d_t0).count();
                        if (!rr_step.ok()) {
                            reply_request({{"event", "error"}, {"id", req_id}, {"message", rr_step.status().message()}});
                            finish_reason = "error";
                            break;
                        }
                        for (const std::int32_t tok : rr_step.value().emitted_tokens) {
                            cur_tok = tok;
                            ++sample_idx;
                            generated.push_back(cur_tok);
                            reply_request({{"event", "token"}, {"id", req_id}, {"token", cur_tok}});
                            if (!ignore_eos && cur_tok == kMistral5EosTokenId) {
                                finish_reason = "stop";
                                break;
                            }
                            if (generated.size() >= max_new) break;
                        }
                    }
                }
            } else {
                for (std::uint32_t step_i = 0u; step_i < max_new; ++step_i) {
                    const std::span<const std::int32_t> inp = step_i == 0u
                        ? std::span<const std::int32_t>(prompt.data(), prompt.size())
                        : std::span<const std::int32_t>(&cur_tok, 1u);
                    const auto st_t0 = std::chrono::steady_clock::now();
                    if (sc.temperature <= 0.0f) {
                        auto r = exec.forward_last_argmax(inp);
                        if (!r.ok()) {
                            reply_request({{"event", "error"}, {"id", req_id}, {"message", r.status().message()}});
                            finish_reason = "error";
                            break;
                        }
                        cur_tok = r.value();
                    } else {
                        auto r = exec.forward_last_logits(inp);
                        if (!r.ok()) {
                            reply_request({{"event", "error"}, {"id", req_id}, {"message", r.status().message()}});
                            finish_reason = "error";
                            break;
                        }
                        cur_tok = sample_logits_cpu(r.value(), sc, rng);
                    }
                    const auto st_t1 = std::chrono::steady_clock::now();
                    const double step_ms = std::chrono::duration<double, std::milli>(st_t1 - st_t0).count();
                    if (step_i == 0u) {
                        prefill_ms = step_ms;
                    } else {
                        decode_ms += step_ms;
                    }
                    generated.push_back(cur_tok);
                    reply_request({{"event", "token"}, {"id", req_id}, {"token", cur_tok}});
                    if (!ignore_eos && cur_tok == kMistral5EosTokenId) {
                        finish_reason = "stop";
                        break;
                    }
                }
            }
            if (finish_reason != "error") {
                const auto& ms = exec.mtp_stats();
                reply_request({
                    {"event", "done"},
                    {"id", req_id},
                    {"finish_reason", finish_reason},
                    {"generated_tokens", generated.size()},
                    {"prefill_ms", prefill_ms},
                    {"decode_ms", decode_ms},
                    {"mtp_stats", {
                        {"rounds", ms.rounds},
                        {"draft_tokens", ms.draft_tokens},
                        {"accepted_tokens", ms.accepted_tokens},
                        {"emitted_tokens", ms.emitted_tokens},
                        {"accept_rate", ms.accept_rate()},
                        {"early_stopped_rounds", ms.early_stopped_rounds},
                        {"avg_accept_len", ms.avg_accept_len()},
                        {"dyn_k_histogram", Json::array({
                            ms.dyn_k_histogram[0], ms.dyn_k_histogram[1],
                            ms.dyn_k_histogram[2], ms.dyn_k_histogram[3]
                        })},
                    }},
                });
            }
        } catch (const std::exception& e) {
            reply_request({{"event", "error"}, {"id", req_id}, {"message", e.what()}});
        }
    }
    return 0;
}

}

int compute(int argc, char** argv) {
    bool serve_mode = false;
    bool resolve_parallel = false;
    std::uint32_t requested_tp = 0u;
    std::string model_dir;
    std::string device_arg = "0";
    std::string input_ids_file;
    std::string dump_logits_path;
    std::string kv_dtype = "auto";
    std::string dcp_arg = "auto";
    std::string dyn_k_arg = "auto";
    std::int32_t mtp_drafts = -1;
    std::uint32_t max_seq_len = 4096u;
    std::uint32_t new_tokens = 32u;
    float arena_gib = 0.0f;
    runtime::SamplingConfig sc{};
    sc.temperature = 0.0f;
    sc.top_p = 1.0f;
    sc.min_p = 0.005f;
    sc.top_k = 0u;
    sc.seed = 0u;

    int i = 1;
    if (i < argc && std::string_view(argv[i]) == "serve") {
        serve_mode = true;
        ++i;
    }
    for (; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto need = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "mistral5: missing value for %s\n", flag);
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            print_usage(stdout);
            return 0;
        } else if (arg == "--serve-stdio") {
            serve_mode = true;
        } else if (arg == "--resolve-parallel") {
            resolve_parallel = true;
        } else if (arg == "--model-dir") {
            const char* v = need("--model-dir");
            if (v == nullptr) return 2;
            model_dir = v;
        } else if (arg == "--device") {
            const char* v = need("--device");
            if (v == nullptr) return 2;
            device_arg = v;
        } else if (arg == "--input-ids-file") {
            const char* v = need("--input-ids-file");
            if (v == nullptr) return 2;
            input_ids_file = v;
        } else if (arg == "--dump-logits") {
            const char* v = need("--dump-logits");
            if (v == nullptr) return 2;
            dump_logits_path = v;
        } else if (arg == "--kv-cache-dtype") {
            const char* v = need("--kv-cache-dtype");
            if (v == nullptr) return 2;
            kv_dtype = v;
        } else if (arg == "--dcp") {
            const char* v = need("--dcp");
            if (v == nullptr) return 2;
            dcp_arg = v;
        } else if (arg == "--mtp-drafts") {
            const char* v = need("--mtp-drafts");
            if (v == nullptr) return 2;
            char* end = nullptr;
            const long parsed = std::strtol(v, &end, 10);
            if (end == v || *end != '\0' || parsed < -1 || parsed > 3) return 2;
            mtp_drafts = static_cast<std::int32_t>(parsed);
        } else if (arg == "--dyn-k") {
            const char* v = need("--dyn-k");
            if (v == nullptr) return 2;
            dyn_k_arg = v;
        } else if (arg == "--max-seq-len") {
            const char* v = need("--max-seq-len");
            if (v == nullptr || !parse_u32(v, max_seq_len) || max_seq_len == 0u) return 2;
        } else if (arg == "--new-tokens") {
            const char* v = need("--new-tokens");
            if (v == nullptr || !parse_u32(v, new_tokens) || new_tokens == 0u) return 2;
        } else if (arg == "--arena-gib") {
            const char* v = need("--arena-gib");
            if (v == nullptr || !parse_f32(v, arena_gib) || arena_gib < 0.0f) return 2;
        } else if (arg == "--temperature") {
            const char* v = need("--temperature");
            if (v == nullptr || !parse_f32(v, sc.temperature) || sc.temperature < 0.0f) return 2;
        } else if (arg == "--top-p") {
            const char* v = need("--top-p");
            if (v == nullptr || !parse_f32(v, sc.top_p) || sc.top_p <= 0.0f || sc.top_p > 1.0f) return 2;
        } else if (arg == "--min-p") {
            const char* v = need("--min-p");
            if (v == nullptr || !parse_f32(v, sc.min_p) || sc.min_p < 0.0f || sc.min_p > 1.0f) return 2;
        } else if (arg == "--top-k") {
            const char* v = need("--top-k");
            if (v == nullptr || !parse_u32(v, sc.top_k)) return 2;
        } else if (arg == "--seed") {
            const char* v = need("--seed");
            if (v == nullptr) return 2;
            const std::string_view seed(v);
            const auto parsed = std::from_chars(seed.data(), seed.data() + seed.size(), sc.seed);
            if (parsed.ec != std::errc{} || parsed.ptr != seed.data() + seed.size()) return 2;
        } else if (arg == "--tensor-parallel") {
            const char* v = need("--tensor-parallel");
            if (v == nullptr || !parse_u32(v, requested_tp) || requested_tp == 0u) return 2;
        } else if (arg == "--max-concurrent-requests") {
            const char* v = need("--max-concurrent-requests");
            if (v == nullptr || std::string_view(v) != "1") return 2;
        } else {
            std::fprintf(stderr, "mistral5: unknown option %s\n", argv[i]);
            return 2;
        }
    }

    if (kv_dtype != "auto" && kv_dtype != "fp8" && kv_dtype != "bf16") {
        std::fprintf(stderr, "mistral5: invalid --kv-cache-dtype\n");
        return 2;
    }
    if (arena_gib >= static_cast<double>(std::numeric_limits<std::size_t>::max()) / (1ull << 30)) return 2;
    if (model_dir.empty()) {
        print_usage(stderr);
        return 2;
    }

    std::vector<int> devices;
    if (!shelf::app::parse_devices(device_arg, devices) || devices.empty()) {
        std::fprintf(stderr, "mistral5: invalid --device list: %s\n", device_arg.c_str());
        return 2;
    }

    if (requested_tp != 0u && requested_tp != devices.size()) return 2;
    for (auto it = devices.begin(); it != devices.end(); ++it) {
        if (std::find(devices.begin(), it, *it) != it) return 2;
    }
    if (resolve_parallel || kv_dtype == "fp8") {
        auto cfg_res = read_config(model_dir);
        if (!cfg_res.ok()) {
            std::fprintf(stderr, "%s\n", cfg_res.status().message().c_str());
            return 1;
        }
        const std::uint32_t tp = static_cast<std::uint32_t>(devices.size());
        auto plan = plan_tp_sharding(cfg_res.value(), tp, 0u);
        if (!plan.ok()) {
            std::fprintf(stderr, "%s\n", plan.status().message().c_str());
            return 1;
        }
        const auto& cfg = cfg_res.value();
        if (kv_dtype == "fp8" && !(cfg.dsa.enabled && cfg.dsa.fp8_kv_cache && cfg.head_dim == 256u)) {
            std::fprintf(stderr, "mistral5: FP8 KV is unavailable for this model\n");
            return 2;
        }
        if (resolve_parallel) {
            std::printf("{\"tensor_parallel\":%u,\"expert_parallel\":1,\"backbone_tp\":0}\n", tp);
            return 0;
        }
    }

    auto dcp_mode_res = parse_dcp_mode(dcp_arg);
    if (!dcp_mode_res.ok()) {
        std::fprintf(stderr, "%s\n", dcp_mode_res.status().message().c_str());
        return 2;
    }
    auto dyn_k_res = parse_dyn_k_mode(dyn_k_arg);
    if (!dyn_k_res.ok()) {
        std::fprintf(stderr, "%s\n", dyn_k_res.status().message().c_str());
        return 2;
    }

    ResidencyOptions ropts{};
    ropts.devices = devices;
    ropts.max_seq_len = max_seq_len;
    ropts.max_batch_rows = 64u;
    ropts.arena_bytes_per_rank = arena_gib > 0.0f
        ? static_cast<std::size_t>(arena_gib * 1024.0 * 1024.0 * 1024.0)
        : 0u;
    ropts.force_bf16_kv = (kv_dtype == "bf16");
    ropts.enable_mtp = (mtp_drafts != 0);
    ropts.dcp_mode = dcp_mode_res.value();

    auto res = Residency::load(model_dir, ropts);
    if (!res.ok()) {
        std::fprintf(stderr, "%s\n", res.status().message().c_str());
        return 1;
    }
    auto exec_res = Executor::create(res.release());
    if (!exec_res.ok()) {
        std::fprintf(stderr, "%s\n", exec_res.status().message().c_str());
        return 1;
    }
    auto exec = exec_res.release();
    exec->configure_mtp(mtp_drafts, dyn_k_res.value());

    auto finish = [&](int rc) {
        const Status st = exec->shutdown();
        if (!st.ok()) {
            std::fprintf(stderr, "%s\n", st.message().c_str());
            return 1;
        }
        return rc;
    };
    if (serve_mode) {
        const int rc = run_serve_loop(*exec, max_seq_len);
        return finish(rc);
    }

    if (input_ids_file.empty()) {
        std::fprintf(stderr, "mistral5: --input-ids-file is required in single-request mode\n");
        return finish(2);
    }
    const auto ids = io::read_input_ids(input_ids_file);
    if (ids.empty() || ids.size() + new_tokens > max_seq_len) {
        std::fprintf(stderr, "mistral5: invalid prompt or context length\n");
        return finish(2);
    }
    std::vector<std::int32_t> generated;
    generated.reserve(new_tokens);
    std::uint64_t rng = sc.seed == 0u ? 0x243f6a8885a308d3ull : sc.seed;
    std::int32_t cur_tok = -1;
    std::vector<float> last_logits;

    if (exec->mtp_enabled() && dump_logits_path.empty() && new_tokens > 0u) {
        std::uint64_t sample_idx = 0u;
        auto first_r = exec->prefill_speculative(ids, sc, sample_idx);
        if (!first_r.ok()) {
            std::fprintf(stderr, "%s\n", first_r.status().message().c_str());
            return finish(1);
        }
        cur_tok = first_r.value();
        ++sample_idx;
        generated.push_back(cur_tok);
        bool hit_eos = (cur_tok == kMistral5EosTokenId);
        while (!hit_eos && generated.size() < new_tokens) {
            const std::uint32_t rem = new_tokens - static_cast<std::uint32_t>(generated.size());
            auto step_r = exec->speculative_decode_round(cur_tok, rem, sc, sample_idx);
            if (!step_r.ok()) {
                std::fprintf(stderr, "%s\n", step_r.status().message().c_str());
                return finish(1);
            }
            for (const std::int32_t tok : step_r.value().emitted_tokens) {
                cur_tok = tok;
                ++sample_idx;
                generated.push_back(cur_tok);
                if (cur_tok == kMistral5EosTokenId) {
                    hit_eos = true;
                    break;
                }
                if (generated.size() >= new_tokens) break;
            }
        }
    } else {
        for (std::uint32_t s = 0u; s < new_tokens; ++s) {
            const std::span<const std::int32_t> inp = s == 0u
                ? std::span<const std::int32_t>(ids.data(), ids.size())
                : std::span<const std::int32_t>(&cur_tok, 1u);
            if (!dump_logits_path.empty() || sc.temperature > 0.0f) {
                auto lr = exec->forward_last_logits(inp);
                if (!lr.ok()) {
                    std::fprintf(stderr, "%s\n", lr.status().message().c_str());
                    return finish(1);
                }
                last_logits = lr.release();
                cur_tok = sample_logits_cpu(last_logits, sc, rng);
            } else {
                auto ar = exec->forward_last_argmax(inp);
                if (!ar.ok()) {
                    std::fprintf(stderr, "%s\n", ar.status().message().c_str());
                    return finish(1);
                }
                cur_tok = ar.value();
            }
            generated.push_back(cur_tok);
            if (cur_tok == kMistral5EosTokenId) break;
        }
    }

    if (!dump_logits_path.empty() && !last_logits.empty()) {
        std::ofstream out(dump_logits_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(last_logits.data()),
                  static_cast<std::streamsize>(last_logits.size() * sizeof(float)));
        out.close();
        if (!out) return finish(1);
    }

    std::printf("GENERATED_IDS=");
    for (std::size_t idx = 0u; idx < generated.size(); ++idx) {
        std::printf("%s%d", idx ? "," : "", generated[idx]);
    }
    std::printf("\nGENERATED_TOKENS=%zu\n", generated.size());
    if (exec->mtp_enabled()) {
        const auto& ms = exec->mtp_stats();
        std::printf(
            "MTP_ROUNDS=%llu MTP_DRAFT_TOKENS=%llu MTP_ACCEPTED_TOKENS=%llu "
            "MTP_AVG_ACCEPT_LEN=%.4f MTP_DYN_K_HIST=%llu,%llu,%llu,%llu\n",
            static_cast<unsigned long long>(ms.rounds),
            static_cast<unsigned long long>(ms.draft_tokens),
            static_cast<unsigned long long>(ms.accepted_tokens),
            ms.avg_accept_len(),
            static_cast<unsigned long long>(ms.dyn_k_histogram[0]),
            static_cast<unsigned long long>(ms.dyn_k_histogram[1]),
            static_cast<unsigned long long>(ms.dyn_k_histogram[2]),
            static_cast<unsigned long long>(ms.dyn_k_histogram[3]));
    }
    return finish(0);
}

}
