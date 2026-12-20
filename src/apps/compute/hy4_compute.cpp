#include "device_list.h"
#include "cli_help.h"
#include <iterator>
#include <shelf/models/hy4_flash/cli.h>
#include <shelf/models/hy4_flash/residency.h>
#include <shelf/models/hy4_flash/generate.h>
#include <algorithm>
#include <iostream>
#include <nlohmann/json.hpp>
#include <poll.h>
#include <unistd.h>
#include <shelf/io/token_ids.h>
#include <cstdlib>
#include <cerrno>
#include <fstream>
#include <sstream>
#include <cmath>
#include <charconv>
#include <cstdio>
#include <stdexcept>
#include <string_view>

namespace shelf::hy4 {
namespace {
using Json = nlohmann::json;

void reply(const Json &event) {
    std::cout << event.dump() << std::endl;
}

void reply_stats(const Residency &gpu, size_t active, size_t queued, size_t draft_rounds,
                 const Hy4PrefixStats &prefix, int draft_tokens, size_t k_switches, double acc_ema,
                 const Hy4BatchSession *session = nullptr) {
    const bool paged = gpu.kv_pages_total > 0;
    const size_t page_tokens = paged ? kv_page_tokens : gpu.tokens;
    const size_t total_pages = paged ? gpu.kv_pages_total : size_t(gpu.max_slots);
    const size_t used_pages = paged ? gpu.used_kv_pages() : active;
    const size_t free_pages = paged ? gpu.free_kv_pages() : (size_t(gpu.max_slots) - active);
    Json event = {{"event", "stats"}, {"max_concurrent_requests", gpu.max_slots}, {"slot_tokens", gpu.tokens},
           {"active_requests", active}, {"queued_requests", queued}, {"batch_draft_rounds", draft_rounds},
           {"draft_tokens", draft_tokens}, {"k_switches", k_switches}, {"acc_ema", acc_ema}, {"adaptive", gpu.adaptive_draft},
           {"prefix", {{"enabled", prefix.enabled}, {"reuse_slots", prefix.reuse_slots},
                       {"entries", prefix.entries}, {"saves", prefix.saves},
                       {"hits", prefix.hits}, {"misses", prefix.misses},
                       {"restores", prefix.restores}, {"evictions", prefix.evictions}}},
           {"kv", {{"page_tokens", page_tokens}, {"total_pages", total_pages}, {"used_pages", used_pages},
                   {"free_pages", free_pages}, {"capacity_tokens", total_pages * page_tokens},
                   {"free_tokens", free_pages * page_tokens}, {"active_requests", active},
                   {"queued_requests", queued}, {"banker_safe", true}, {"overcommit_pages", 0}}}};
    if (session) {
        Json slots = Json::array();
        for (int slot = 0; slot < gpu.max_slots; ++slot)
            if (auto stats = session->slot_stats(slot))
                slots.push_back({{"slot", slot}, {"draft_tokens", stats->draft_tokens},
                                 {"k_switches", stats->k_switches}, {"acc_ema", stats->acc_ema}});
        event["slots"] = std::move(slots);
    }
    reply(event);
}

std::array<unsigned long long, 2> page_faults() {
    std::ifstream file("/proc/self/stat");
    std::string line, field;
    if (!std::getline(file, line))
        throw std::runtime_error("/proc/self/stat を取得できません");
    auto close = line.rfind(')');
    if (close == std::string::npos)
        throw std::runtime_error("/proc/self/stat の形式が不正です");
    std::istringstream stream(line.substr(close + 1));
    std::array<unsigned long long, 2> faults{};
    for (int i = 3; i <= 12; ++i) {
        if (!(stream >> field))
            throw std::runtime_error("/proc/self/stat の項目が不足しています");
        if (i == 10) faults[0] = std::stoull(field);
        if (i == 12) faults[1] = std::stoull(field);
    }
    return faults;
}

void validate_hy4_serve_request(const Json &request, bool &ignore_eos) {
    if (request.at("op") != "generate" || request.value("grammar", false) ||
        request.value("reasoning_budget_tokens", 0) || request.value("min_p", 0.f) != 0 ||
        request.contains("post_thinking") ||
        (request.contains("reasoning_soft_close_tokens") &&
         !request.at("reasoning_soft_close_tokens").is_null()))
        throw std::invalid_argument("Hy4 の生成経路が対応していない指定です");
    if (request.contains("presence_penalty")) {
        const auto &pp = request.at("presence_penalty");
        if (!pp.is_null() && (!pp.is_number() || pp.get<double>() != 0.0))
            throw std::invalid_argument("Hy4 の生成経路は presence_penalty に対応していません");
    }
    if (request.contains("prefix_cache_checkpoint_position")) {
        const auto &cp = request.at("prefix_cache_checkpoint_position");
        if (!cp.is_number_integer())
            throw std::invalid_argument("prefix_cache_checkpoint_position must be an integer");
        if (cp.get<long long>() != 0)
            throw std::invalid_argument(
                "prefix_cache_checkpoint_position must be 0; prefix reuse is resolved by the compute-side prefix cache");
    }
    ignore_eos = false;
    if (request.contains("ignore_eos")) {
        const auto &ie = request.at("ignore_eos");
        if (!ie.is_boolean())
            throw std::invalid_argument("ignore_eos must be a boolean");
        ignore_eos = ie.get<bool>();
    }
}

void serve(Residency &gpu, int chunk, bool prefix_cache, bool kv_dtype_auto, bool tokens_auto, bool mtp_auto) {
    struct Interrupted {};
    bool stopping = false;
    Hy4PrefixSlot prefix_slot;
    Hy4PrefixStats prefix_stats;
    prefix_stats.enabled = prefix_cache;
    prefix_stats.reuse_slots = gpu.max_slots;
    Hy4DflyStats last_request{gpu.draft_tokens};
    size_t total_draft_rounds = 0, total_k_switches = 0;
    auto control = [&](const Json &request, int active) {
        const auto op = request.at("op").get<std::string>();
        if (op == "ping") {
            const bool dfly_on = gpu.model.has_draft;
            reply({{"event", "pong"}, {"protocol_version", 1},
                   {"capabilities", {{"prefix_cache", prefix_cache},
                                     {"paged_kv", gpu.kv_pages_total > 0},
                                     {"max_seq_len", gpu.tokens},
                                     {"max_seq_len_auto", tokens_auto},
                                     {"kv_cache_dtype", "octave"},
                                     {"kv_cache_dtype_auto", kv_dtype_auto},
                                     {"kv_tier", false},
                                     {"mtp_enabled", false},
                                     {"mtp_auto", mtp_auto},
                                     {"mtp_drafts", 0},
                                     {"spec_mode", dfly_on ? "dfly2" : "off"},
                                     {"spec_drafts", dfly_on ? gpu.draft_tokens : 0},
                                     {"spec_adaptive", dfly_on && gpu.adaptive_draft},
                                     {"ngram_enabled", false}}}});
        } else if (op == "stats")
            reply_stats(gpu, active >= 0, 0, total_draft_rounds, prefix_stats, last_request.draft_tokens,
                        total_k_switches, last_request.acc_ema);
        else if (op == "shutdown") {
            stopping = true;
            reply({{"event", "shutdown"}});
            if (active >= 0) throw Interrupted{};
        } else if (op == "cancel") {
            if (active >= 0 && request.at("request_id") == active) throw Interrupted{};
        } else
            return false;
        return true;
    };
    std::setvbuf(stdin, nullptr, _IONBF, 0);
    std::string line;
    while (!stopping && std::getline(std::cin, line)) {
        int id = -1;
        try {
            const auto request = Json::parse(line);
            if (control(request, -1)) continue;
            id = request.at("request_id").get<int>();
            bool ignore_eos = false;
            validate_hy4_serve_request(request, ignore_eos);
            auto ids = request.at("input_ids").get<std::vector<int>>();
            int count = request.at("max_new_tokens").get<int>();
            float temp = request.value("temperature", 0.f);
            if (count <= 0 || ids.empty() || ids.size() + count > gpu.tokens ||
                !std::isfinite(temp) || temp < 0 ||
                std::any_of(ids.begin(), ids.end(), [](int t) { return t < 0 || t >= 120832; }))
                throw std::invalid_argument("入力 ID、生成長、または温度が範囲外です");
            auto emit = [&](int token) {
                pollfd input{STDIN_FILENO, POLLIN, 0};
                while (poll(&input, 1, 0) > 0) {
                    if (!std::getline(std::cin, line)) { stopping = true; throw Interrupted{}; }
                    auto cmd = Json::parse(line);
                    if (!control(cmd, id))
                        reply({{"event", "error"}, {"request_id", cmd.value("request_id", -1)},
                               {"message", "Hy4 は一度に 1 件の生成を処理します"}});
                }
                reply({{"event", "token"}, {"request_id", id}, {"token_id", token}});
            };
            fprintf(stderr, "hy4_request=%d input=%zu limit=%d temperature=%.3f top_p=%.3f top_k=%d ignore_eos=%d\n",
                    id, ids.size(), count, temp, request.value("top_p", 1.f), request.value("top_k", 0),
                    static_cast<int>(ignore_eos));
            const auto profile = std::getenv("SHELF_HY4_PROFILE_ENGRAM");
            bool profiling = profile && std::string_view(profile) == "1";
            std::array<unsigned long long, 2> before{};
            if (profiling) {
                gpu.model.report_engram_residency("request_before");
                before = page_faults();
            }
            Hy4DflyStats dfly_stats{gpu.draft_tokens, 0, 0, 0};
            size_t restored = 0;
            auto result = generate(gpu, ids, count, chunk, temp, request.value("seed", uint64_t{}), {},
                                   request.value("top_k", 0), request.value("top_p", 1.f), emit,
                                   ignore_eos, &prefix_slot, &prefix_stats, &restored, 0, gpu.adaptive_draft, &dfly_stats);
            last_request = dfly_stats;
            total_draft_rounds += dfly_stats.draft_rounds;
            total_k_switches += dfly_stats.k_switches;
            if (profiling) {
                auto after = page_faults();
                fprintf(stderr, "hy4_faults request=%d minor=%llu major=%llu\n", id,
                        after[0] - before[0], after[1] - before[1]);
                gpu.model.report_engram_residency("request_after");
            }
            reply({{"event", "done"}, {"request_id", id}, {"generated_ids", result},
                   {"prompt_tokens", ids.size()}, {"restored_tokens", restored},
                   {"prefill_tokens", ids.size() - restored}, {"cache_checkpoint_tokens", 0},
                   {"draft_tokens", dfly_stats.draft_tokens}, {"k_switches", dfly_stats.k_switches}, {"acc_ema", dfly_stats.acc_ema},
                   {"finish_reason", (ignore_eos || result.back() != 120025) ? "length" : "stop"}});
        } catch (const Interrupted &) {
            reply({{"event", "done"}, {"request_id", id}, {"restored_tokens", 0},
                   {"prefill_tokens", 0}, {"cache_checkpoint_tokens", 0}, {"finish_reason", "cancelled"}});
        } catch (const std::invalid_argument &e) {
            reply({{"event", "error"}, {"request_id", id}, {"code", "invalid_argument"}, {"message", e.what()}});
        } catch (const Json::exception &e) {
            reply({{"event", "error"}, {"request_id", id}, {"code", "invalid_argument"}, {"message", e.what()}});
        }
    }
}
void serve_batch(Residency &gpu, int chunk, bool prefix_cache, int prefill_decode_interval,
                 bool kv_dtype_auto, bool tokens_auto, bool mtp_auto) {
    bool stopping = false, eof = false;
    std::string pending;
    Hy4BatchSession *session_ptr = nullptr;
    Hy4BatchSession session(gpu,
        [](int id, int token) { reply({{"event", "token"}, {"request_id", id}, {"token_id", token}}); },
        [&](int id, const std::vector<int> &ids, const char *reason) {
            size_t prompt = session_ptr ? session_ptr->last_prompt_tokens() : 0;
            size_t restored = session_ptr ? session_ptr->last_restored_tokens() : 0;
            auto dfly = session_ptr->last_request_stats();
            reply({{"event", "done"}, {"request_id", id}, {"generated_ids", ids},
                   {"prompt_tokens", prompt}, {"restored_tokens", restored},
                   {"prefill_tokens", prompt >= restored ? prompt - restored : 0},
                   {"draft_tokens", dfly.draft_tokens}, {"k_switches", dfly.k_switches}, {"acc_ema", dfly.acc_ema},
                   {"cache_checkpoint_tokens", 0}, {"finish_reason", reason}});
        });
    session_ptr = &session;
    session.set_prefix_cache(prefix_cache);
    if (prefill_decode_interval >= 0)
        session.set_prefill_decode_interval(prefill_decode_interval);
    auto handle = [&](const std::string &line) {
        int id = -1;
        try {
            auto request = Json::parse(line);
            auto op = request.at("op").get<std::string>();
            if (op == "ping") {
                const bool dfly_on = gpu.model.has_draft && gpu.batch_draft;
                reply({{"event", "pong"}, {"protocol_version", 1},
                       {"capabilities", {{"prefix_cache", prefix_cache},
                                         {"paged_kv", gpu.kv_pages_total > 0},
                                         {"prefill_decode_interval", session.prefill_decode_interval()},
                                         {"max_seq_len", gpu.tokens},
                                         {"max_seq_len_auto", tokens_auto},
                                         {"kv_cache_dtype", "octave"},
                                         {"kv_cache_dtype_auto", kv_dtype_auto},
                                         {"kv_tier", false},
                                         {"mtp_enabled", false},
                                         {"mtp_auto", mtp_auto},
                                         {"mtp_drafts", 0},
                                         {"spec_mode", dfly_on ? "dfly2" : "off"},
                                         {"spec_drafts", dfly_on ? gpu.draft_tokens : 0},
                                         {"spec_adaptive", dfly_on && gpu.adaptive_draft},
                                         {"ngram_enabled", false}}}});
            } else if (op == "stats")
                reply_stats(gpu, session.active(), session.queued(), session.draft_rounds(),
                            session.prefix_stats(), session.draft_tokens(), session.k_switches(), session.acceptance_ema(), &session);
            else if (op == "shutdown") { stopping = true; reply({{"event", "shutdown"}}); }
            else if (op == "cancel") session.cancel(request.at("request_id").get<int>());
            else {
                id = request.at("request_id").get<int>();
                bool ignore_eos = false;
                validate_hy4_serve_request(request, ignore_eos);
                Hy4Request item{id, request.at("input_ids").get<std::vector<int>>(),
                    request.at("max_new_tokens").get<int>(),
                    {chunk, request.value("temperature", 0.f), request.value("seed", uint64_t{}),
                     request.value("top_k", 0), request.value("top_p", 1.f), ignore_eos}};
                session.admit(std::move(item));
            }
        } catch (const std::invalid_argument &e) {
            reply({{"event", "error"}, {"request_id", id}, {"code", "invalid_argument"}, {"message", e.what()}});
        } catch (const Json::exception &e) {
            reply({{"event", "error"}, {"request_id", id}, {"code", "invalid_argument"}, {"message", e.what()}});
        }
    };
    while (!stopping && !eof) {
        pollfd input{STDIN_FILENO, POLLIN, 0};
        int ready = poll(&input, 1, session.active() || session.queued() ? 0 : -1);
        if (ready < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("標準入力の監視に失敗しました");
        }
        if (ready && (input.revents & (POLLIN | POLLHUP))) {
            char buffer[16384];
            auto count = read(STDIN_FILENO, buffer, sizeof(buffer));
            if (count < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("標準入力を読み取れません");
            }
            if (!count) eof = true;
            else pending.append(buffer, size_t(count));
            size_t end;
            while ((end = pending.find('\n')) != std::string::npos) {
                auto line = pending.substr(0, end);
                pending.erase(0, end + 1);
                handle(line);
                if (stopping) break;
            }
        }
        if (!stopping && !eof && (session.active() || session.queued())) session.step();
    }
    session.shutdown();
}

}
void print_hy4_usage(bool all) {
    static constexpr shelf::app::CliHelpEntry entries[] = {
        {"--model-dir PATH", "Hy4-flash model directory", shelf::app::CliHelpTier::Basic},
        {"--engram-dir PATH", "Hy4-flash FP8 Engram directory", shelf::app::CliHelpTier::Basic},
        {"--dfly-dir PATH", "Hy4-flash DFly2 draft model directory", shelf::app::CliHelpTier::Basic},
        {"--dfly-drafts N", "DFly2 draft tokens per round (default 4)", shelf::app::CliHelpTier::Basic},
        {"--dfly-adaptive", "adaptively adjust DFly2 draft tokens", shelf::app::CliHelpTier::Basic},
        {"--device N|N,M", "distinct GPU indices", shelf::app::CliHelpTier::Basic},
        {"--resolve-parallel", "print TP as JSON and exit", shelf::app::CliHelpTier::Basic},
        {"--kv-cache-dtype auto|octave", "KV cache format (default auto)", shelf::app::CliHelpTier::Basic},
        {"--max-seq-len N|auto", "maximum sequence length or auto", shelf::app::CliHelpTier::Basic},
        {"--kv-pool-tokens N", "shared KV page pool capacity", shelf::app::CliHelpTier::Basic},
        {"--input-ids-file PATH", "prompt token IDs file", shelf::app::CliHelpTier::Basic},
        {"--max-new-tokens N", "maximum generated tokens", shelf::app::CliHelpTier::Basic},
        {"--chunk N", "prefill chunk size", shelf::app::CliHelpTier::Basic},
        {"--temperature T", "sampling temperature", shelf::app::CliHelpTier::Basic},
        {"--seed N", "sampling seed", shelf::app::CliHelpTier::Basic},
        {"--tensor-parallel N", "tensor parallel degree", shelf::app::CliHelpTier::Basic},
        {"--max-concurrent-requests N", "concurrent serving slots", shelf::app::CliHelpTier::Basic},
        {"--prefix-cache 0|1", "enable prefix cache (default 1)", shelf::app::CliHelpTier::Basic},
        {"--spec-verify-budget N", "total speculative verify row budget", shelf::app::CliHelpTier::Basic},
        {"-h, --help", "show Basic options", shelf::app::CliHelpTier::Basic},
        {"--help-all", "show all help tiers", shelf::app::CliHelpTier::Basic},
        {"--placement PATH", "Hy4-flash expert placement JSON", shelf::app::CliHelpTier::Advanced},
        {"--moe-cpu", "use AVX2 cold experts", shelf::app::CliHelpTier::Advanced},
        {"--moe-host-experts N", "routed experts kept in host memory", shelf::app::CliHelpTier::Advanced},
        {"--prefill-decode-interval N", "prioritize decode after N consecutive prefills", shelf::app::CliHelpTier::Advanced},
        {"--spec-budget-policy MODE", "auto | concentrate | balanced", shelf::app::CliHelpTier::Advanced},
        {"--batch-input-files PATH1,PATH2,...", "batch prompt token ID files", shelf::app::CliHelpTier::Advanced},
        {"--batch-max-new-tokens N1,N2,...", "per-input generated token limits", shelf::app::CliHelpTier::Advanced},
        {"--repeats N", "generation repeats", shelf::app::CliHelpTier::Advanced},
        {"--batch-size N", "batch size", shelf::app::CliHelpTier::Advanced},
        {"--no-mtp", "disable MTP drafting", shelf::app::CliHelpTier::Advanced},
        {"--mtp-drafts 0", "disable automatic MTP drafting (only 0 is supported)", shelf::app::CliHelpTier::Advanced},
        {"--presence-penalty P", "presence penalty (only 0 is supported)", shelf::app::CliHelpTier::Advanced},
        {"--dump-logits PATH", "dump logits binary to PATH", shelf::app::CliHelpTier::Debug},
    };
    std::printf("usage: shelf-compute hy4 [inspect|reserve|generate|serve] --model-dir PATH --engram-dir PATH [options]\n\n");
    shelf::app::print_cli_help_entries(stdout, entries, std::size(entries), all);
}

int compute(int argc, char **argv) {
    try {
        if (argc == 1) {
            print_hy4_usage(false);
            return 0;
        }
        bool implicit = std::string_view(argv[1]).starts_with("--");
        std::string_view mode = implicit ? "generate" : argv[1];
        Path model, engram, draft, placement;
        size_t tokens = mode == "reserve" ? 2097152 : (mode == "serve" ? 131072 : 4096);
        bool tokens_auto = (mode == "serve");
        bool kv_dtype_auto = true;
        bool mtp_auto = true;
        size_t kv_pool_tokens = 0;
        Path input, logits_file;
        int count = 32, chunk = 64, repeats = 1, tp = 1, batch_size = 1, max_concurrent = 1,
            dfly_drafts = 0, prefix_cache = 1, prefill_decode_interval = -1, moe_host_experts = 0;
        bool tp_explicit = false, parallel_auto = false, resolve_only = false;
        uint32_t spec_verify_budget = 0;
        runtime::SpecBudgetPolicy spec_budget_policy = runtime::SpecBudgetPolicy::Auto;
        bool dfly_adaptive = false, moe_cpu = false;
        std::string batch_files, batch_counts;
        std::vector<int> devices;
        float temperature = 0;
        uint64_t seed = 0;
        for (int i = implicit ? 1 : 2; i < argc;) {
            std::string_view key = argv[i];
            if (key == "--help-all") {
                print_hy4_usage(true);
                return 0;
            }
            if (key == "--help" || key == "-h") {
                print_hy4_usage(false);
                return 0;
            }
            if (key == "--resolve-parallel") {
                resolve_only = true;
                ++i;
                continue;
            }
            if (key == "--dfly-adaptive") {
                dfly_adaptive = true;
                ++i;
                continue;
            }
            if (key == "--moe-cpu") {
                moe_cpu = true;
                ++i;
                continue;
            }
            if (key == "--mtp-drafts" && i + 1 < argc && std::string_view(argv[i + 1]) == "0") {
                mtp_auto = false;
                i += 2;
                continue;
            }
            if (key == "--no-mtp") {
                mtp_auto = false;
                ++i;
                continue;
            }
            if (key == "--mtp") {
                throw std::runtime_error("Hy4-flash は --mtp に対応していません（--dfly-dir を使用してください）");
            }
            if (key == "--ja-langmix-guard") {
                throw std::runtime_error("Hy4-flash は --ja-langmix-guard に対応していません");
            }
            if (key == "--logit-bias-file") {
                throw std::runtime_error("Hy4-flash は --logit-bias-file に対応していません");
            }
            if (i + 1 >= argc)
                throw std::runtime_error("引数の値がありません");
            std::string_view value = argv[i + 1];
            i += 2;
            if (key == "--model-dir")
                model = value;
            else if (key == "--engram-dir")
                engram = value;
            else if (key == "--dfly-dir")
                draft = value;
            else if (key == "--dfly-drafts")
                dfly_drafts = Residency::parse_draft_tokens(value);
            else if (key == "--spec-verify-budget") {
                uint32_t parsed = 0;
                auto end = value.data() + value.size();
                auto [p, err] = std::from_chars(value.data(), end, parsed);
                if (p != end || err != std::errc{} || parsed > 8192u)
                    throw std::runtime_error("spec-verify-budget の値が不正です");
                spec_verify_budget = parsed;
            } else if (key == "--spec-budget-policy") {
                if (!runtime::parse_spec_budget_policy(value, spec_budget_policy))
                    throw std::runtime_error("spec-budget-policy の値が不正です");
            }
            else if (key == "--presence-penalty") {
                double penalty = 0.0;
                auto end = value.data() + value.size();
                auto [p, err] = std::from_chars(value.data(), end, penalty);
                if (p != end || err != std::errc{} || penalty != 0.0)
                    throw std::runtime_error("Hy4-flash の --presence-penalty は 0 のみ指定できます");
            } else if (key == "--temperature") {
                auto [p, err] = std::from_chars(value.data(), value.data() + value.size(), temperature);
                if (p != value.data() + value.size() || err != std::errc{} || !std::isfinite(temperature) ||
                    temperature < 0)
                    throw std::runtime_error("温度が不正です");
            } else if (key == "--seed") {
                auto [p, err] = std::from_chars(value.data(), value.data() + value.size(), seed);
                if (p != value.data() + value.size() || err != std::errc{})
                    throw std::runtime_error("乱数 seed が不正です");
            } else if (key == "--dump-logits")
                logits_file = value;
            else if (key == "--batch-input-files")
                batch_files = value;
            else if (key == "--batch-max-new-tokens")
                batch_counts = value;
            else if (key == "--input-ids-file")
                input = value;
            else if (key == "--device") {
                if (!app::parse_devices(value, devices) || devices.size() > 4u)
                    throw std::runtime_error("--device は 1〜4 台の GPU を指定してください");
                auto unique = devices;
                std::sort(unique.begin(), unique.end());
                if (std::adjacent_find(unique.begin(), unique.end()) != unique.end())
                    throw std::runtime_error("device の値が重複しています");
            } else if (key == "--tensor-parallel") {
                auto [p, err] = std::from_chars(value.data(), value.data() + value.size(), tp);
                if (p != value.data() + value.size() || err != std::errc{} || tp < 1 || tp > 4)
                    throw std::runtime_error("TP の値が不正です");
                tp_explicit = true;
            } else if (key == "--max-new-tokens" || key == "--chunk" || key == "--repeats" || key == "--batch-size" || key == "--max-concurrent-requests") {
                auto &dest = key == "--chunk" ? chunk : key == "--repeats" ? repeats :
                             key == "--batch-size" ? batch_size : key == "--max-concurrent-requests" ? max_concurrent : count;
                auto [p, err] = std::from_chars(value.data(), value.data() + value.size(), dest);
                if (p != value.data() + value.size() || err != std::errc{} || dest <= 0)
                    throw std::runtime_error("長さが不正です");
            } else if (key == "--prefix-cache") {
                auto [p, err] = std::from_chars(value.data(), value.data() + value.size(), prefix_cache);
                if (p != value.data() + value.size() || err != std::errc{} || (prefix_cache != 0 && prefix_cache != 1))
                    throw std::runtime_error("prefix-cache の値が不正です");
            } else if (key == "--prefill-decode-interval") {
                auto [p, err] = std::from_chars(value.data(), value.data() + value.size(), prefill_decode_interval);
                if (p != value.data() + value.size() || err != std::errc{} || prefill_decode_interval < 0)
                    throw std::runtime_error("prefill-decode-interval の値が不正です");
            } else if (key == "--kv-pool-tokens") {
                auto end = value.data() + value.size();
                auto [p, err] = std::from_chars(value.data(), end, kv_pool_tokens);
                if (p != end || err != std::errc{} || !kv_pool_tokens)
                    throw std::runtime_error("kv-pool-tokens の値が不正です");
            } else if (key == "--moe-host-experts") {
                auto [p, err] = std::from_chars(value.data(), value.data() + value.size(), moe_host_experts);
                if (p != value.data() + value.size() || err != std::errc{} || moe_host_experts < 0 ||
                    moe_host_experts > 511)
                    throw std::runtime_error("moe-host-experts の値が不正です");
            } else if (key == "--placement")
                placement = value;
            else if (key == "--kv-cache-dtype") {
                if (value == "auto") {
                    kv_dtype_auto = true;
                } else if (value == "octave") {
                    kv_dtype_auto = false;
                } else {
                    throw std::runtime_error("Hy4-flash の MLA KV は auto または octave のみ指定できます");
                }
            } else if (key == "--max-seq-len") {
                if (value == "auto") {
                    tokens = 131072;
                    tokens_auto = true;
                } else {
                    auto end = value.data() + value.size();
                    auto [p, err] = std::from_chars(value.data(), end, tokens);
                    if (p != end || err != std::errc{} || !tokens || tokens > 2097152)
                        throw std::runtime_error("予約長が不正です");
                    tokens_auto = false;
                }
            } else
                throw std::runtime_error("未知の引数です: " + std::string(key));
        }
        if (mode != "inspect" && mode != "reserve" && mode != "generate" && mode != "serve")
            throw std::runtime_error("未知の動作です");
        if (!resolve_only && (model.empty() || engram.empty()))
            throw std::runtime_error("重みと Engram が必要です");
        if (batch_size > 32 || max_concurrent > 32 || (max_concurrent != 1 && mode != "serve" && mode != "reserve"))
            throw std::invalid_argument("スロット数または動作の指定が不正です");
        dfly_drafts = Residency::resolve_draft_tokens(dfly_drafts);
        dfly_adaptive = Residency::resolve_adaptive_draft(dfly_adaptive);
        const int slots = mode == "generate" ? batch_size : max_concurrent;
        int visible = 0;
        if (resolve_only && devices.empty())
            throw std::runtime_error("--resolve-parallel には --device が必要です");
        if (!resolve_only && (hipGetDeviceCount(&visible) != hipSuccess || visible < 1))
            throw std::runtime_error("R9700 を 1〜4 台指定してください");
        if (devices.empty()) {
            if (visible > 4)
                throw std::runtime_error("R9700 を 1〜4 台指定してください");
            devices.reserve(static_cast<std::size_t>(visible));
            for (int d = 0; d < visible; ++d) devices.push_back(d);
        } else if (!resolve_only) {
            for (int d : devices) {
                if (d < 0 || d >= visible)
                    throw std::runtime_error("--device の番号が可視 GPU 範囲外です");
            }
        }
        const int target_devices = static_cast<int>(devices.size());
        if (placement.empty() && target_devices > 1)
            throw std::runtime_error("Hy4-flash の複数 GPU 構成には --placement が必要です");
        Owners owners{};
        int highest_owner = 0;
        if (!placement.empty()) {
            owners = read_owners(placement);
            for (const auto &row : owners)
                highest_owner = std::max(highest_owner, *std::max_element(row.begin(), row.end()));
        }
        auto resolved_parallel = Residency::resolve_parallel_topology(
            target_devices, tp_explicit, tp, tp, parallel_auto, highest_owner);
        if (!resolved_parallel.ok())
            throw std::runtime_error(resolved_parallel.message());
        auto topology = Residency::check_batch_topology(tp, slots);
        if (!topology.ok())
            throw std::runtime_error(topology.message());
        if (parallel_auto)
            fprintf(stderr, "AUTO_PARALLEL: devices=%d tp=%d\n", target_devices, tp);
        if (resolve_only) {
            reply({{"tensor_parallel", tp}});
            return 0;
        }
        Checkpoint checkpoint(model, engram, draft, owners, tp, moe_host_experts, moe_cpu, devices);
        if (mode == "serve" && (tokens > 2097152 || chunk > max_prefill_chunk))
            throw std::invalid_argument("サーバーの予約長または chunk が範囲外です");
        fprintf(mode == "serve" ? stderr : stdout, "DFly=%d weight_bytes=%zu,%zu,%zu,%zu\n", checkpoint.has_draft, checkpoint.bytes[0],
               checkpoint.bytes[1], checkpoint.bytes[2], checkpoint.bytes[3]);
        if (mode == "inspect")
            return 0;
        std::vector<std::vector<int>> prompts;
        std::vector<int> counts;
        auto split = [](const std::string &value) {
            std::vector<std::string> parts;
            std::istringstream stream(value);
            std::string part;
            while (std::getline(stream, part, ',')) {
                if (part.empty()) throw std::invalid_argument("バッチ指定に空の項目があります");
                parts.push_back(part);
            }
            if (!value.empty() && value.back() == ',') throw std::invalid_argument("バッチ指定に空の項目があります");
            return parts;
        };
        if (mode == "generate") {
            if (!batch_files.empty()) {
                for (const auto &file : split(batch_files)) prompts.push_back(io::read_input_ids(file));
                if (batch_size != 1 && size_t(batch_size) != prompts.size())
                    throw std::invalid_argument("バッチサイズと入力ファイル数が一致しません");
                batch_size = int(prompts.size());
                if (batch_size > 32) throw std::invalid_argument("バッチの上限は 32 です");
            } else {
                prompts.assign(batch_size, io::read_input_ids(input.string()));
            }
            counts.assign(batch_size, count);
            if (!batch_counts.empty()) {
                auto parts = split(batch_counts);
                if (parts.size() != counts.size()) throw std::invalid_argument("バッチの生成長数が一致しません");
                for (size_t i = 0; i < parts.size(); ++i) {
                    auto [p, err] = std::from_chars(parts[i].data(), parts[i].data() + parts[i].size(), counts[i]);
                    if (err != std::errc{} || p != parts[i].data() + parts[i].size() || counts[i] <= 0)
                        throw std::invalid_argument("バッチの生成長が不正です");
                }
            }
            if (batch_size > 1 && !logits_file.empty())
                throw std::invalid_argument("バッチ生成では logits 出力を使用できません");
            for (size_t i = 0; i < prompts.size(); ++i)
                if (prompts[i].empty() || prompts[i].size() + counts[i] > tokens || tokens > 1048576 ||
                    chunk > max_prefill_chunk || std::any_of(prompts[i].begin(), prompts[i].end(),
                    [](int id) { return id < 0 || id >= 120832; }))
                    throw std::runtime_error("入力列または生成長が不正です");
        } else if (batch_size != 1 || !batch_files.empty() || !batch_counts.empty())
            throw std::invalid_argument("バッチ指定は generate 専用です");
        for (;;) {
            Residency gpu(checkpoint, tokens, mode == "generate" ? batch_size : max_concurrent, kv_pool_tokens,
                          dfly_drafts, dfly_adaptive, tokens_auto);
            gpu.spec_verify_budget = spec_verify_budget;
            gpu.spec_budget_policy = spec_budget_policy;
            try {
                auto status = gpu.reserve();
                if (!status.ok())
                    throw std::runtime_error(status.message());
                tokens = gpu.tokens;
                for (size_t i = 0; i < prompts.size(); ++i) {
                    if (prompts[i].size() + counts[i] > tokens)
                        throw std::invalid_argument("入力と生成の合計が確定した予約長を超えています");
                }
                if (mode == "serve") {
                    gpu.upload();
                    auto populate = std::getenv("SHELF_HY4_ENGRAM_POPULATE");
                    auto locked = std::getenv("SHELF_HY4_ENGRAM_MLOCK");
                    bool lock = locked && std::string_view(locked) == "1";
                    if (lock && populate && std::string_view(populate) == "0")
                        throw std::invalid_argument("Engram の読み込みを無効にしたまま固定できません");
                    if (populate ? std::string_view(populate) != "0" : (lock || checkpoint.host_experts == 0))
                        checkpoint.populate_engram(lock);
                    if (auto profile = std::getenv("SHELF_HY4_PROFILE_ENGRAM");
                        profile && std::string_view(profile) == "1")
                        checkpoint.report_engram_residency("ready");
                    if (max_concurrent == 1) serve(gpu, chunk, prefix_cache != 0, kv_dtype_auto, tokens_auto, mtp_auto);
                    else serve_batch(gpu, chunk, prefix_cache != 0, prefill_decode_interval, kv_dtype_auto, tokens_auto, mtp_auto);
                } else if (mode == "generate") {
                    gpu.upload();
                    auto populate = std::getenv("SHELF_HY4_ENGRAM_POPULATE");
                    if (populate && std::string_view(populate) == "1")
                        checkpoint.populate_engram(false);
                    for (int pass = 0; pass < repeats; ++pass) {
                        if (batch_size > 1) {
                            Hy4BatchOptions batch_opts{chunk, temperature, seed};
                            batch_opts.spec_verify_budget = spec_verify_budget;
                            batch_opts.spec_budget_policy = spec_budget_policy;
                            auto results = generate_batch(gpu, prompts, counts, batch_opts);
                            for (size_t slot = 0; slot < results.size(); ++slot) {
                                printf("GENERATED_IDS[%zu]=", slot);
                                for (size_t i = 0; i < results[slot].size(); ++i)
                                    printf("%s%d", i ? "," : "", results[slot][i]);
                                puts("");
                            }
                            continue;
                        }
                        auto result = generate(gpu, prompts.front(), counts.front(), chunk, temperature, seed, pass ? Path{} : logits_file);
                        printf("GENERATED_IDS=");
                        for (size_t i = 0; i < result.size(); ++i)
                            printf("%s%d", i ? "," : "", result[i]);
                        puts("");
                    }
                }
            } catch (...) {
                gpu.shutdown();
                throw;
            }
            gpu.shutdown();
            break;
        }
        if (mode == "reserve")
            printf("reserved_tokens=%zu\n", tokens);
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "Hy4-flash: %s\n", e.what());
        return 1;
    }
}
}

#ifdef SHELF_HY4_ONLY
int main(int argc, char **argv) {
    if (argc > 1 && std::string_view(argv[1]) == "hy4")
        return shelf::hy4::compute(argc - 1, argv + 1);
    return shelf::hy4::compute(argc, argv);
}
#endif
