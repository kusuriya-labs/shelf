#include "device_list.h"
#include "cli_help.h"
#include <iterator>
#include "jsonl_input.h"
#include "mistral5_serve_request.h"
#include "stdio_mask.h"
#include "stdio_request_parse.h"
#include "stdio_request_state.h"
#include "stdio_wire.h"

#include <shelf/runtime/runtime_request.h>

#include <shelf/engine/mm_payload.h>
#include <shelf/io/token_ids.h>
#include <shelf/models/model_policy.h>
#include <shelf/models/mistral5/backend.h>
#include <shelf/models/mistral5/serve_state.h>
#include <shelf/models/mistral5/cli.h>
#include <shelf/models/mistral5/config.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <deque>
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
    shelf::app::emit_stdio_json(ev);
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

void print_usage(FILE* f, bool all = false) {
    static constexpr shelf::app::CliHelpEntry entries[] = {
        {"--model-dir DIR", "Mistral 5 model directory (params.json)", shelf::app::CliHelpTier::Basic},
        {"--device LIST", "comma-separated GPU indices (one per TP rank)", shelf::app::CliHelpTier::Basic},
        {"--tensor-parallel N", "tensor parallel degree (must match --device count)", shelf::app::CliHelpTier::Basic},
        {"--max-seq-len N|auto", "maximum sequence length or auto (default auto, up to 4096)", shelf::app::CliHelpTier::Basic},
        {"--max-batch-rows N", "prefill chunk batch rows (default: 1024)", shelf::app::CliHelpTier::Basic},
        {"--kv-cache-dtype MODE", "auto|fp8|bf16|rotg4[:k4v4|k5v4][:s16] (default auto)", shelf::app::CliHelpTier::Basic},
        {"--dcp MODE", "auto|on|off Decode Context Parallelism (default auto)", shelf::app::CliHelpTier::Basic},
        {"--mtp", "force-enable embedded MTP drafter (default auto)", shelf::app::CliHelpTier::Basic},
        {"--no-mtp", "disable embedded MTP drafter", shelf::app::CliHelpTier::Basic},
        {"--mtp-drafts N", "maximum MTP draft depth 0..3 (-1=auto)", shelf::app::CliHelpTier::Basic},
        {"--spec-verify-budget N", "total verify rows per step (0..8192, default 0=auto)", shelf::app::CliHelpTier::Basic},
        {"--presence-penalty P", "generated-token presence penalty (-2..2, default 0)", shelf::app::CliHelpTier::Basic},
        {"--dyn-k MODE", "auto|on|off Unified Host Dyn-K (default auto)", shelf::app::CliHelpTier::Basic},
        {"--max-concurrent-requests N", "concurrent continuous-batching slots 1..32 (default 1)", shelf::app::CliHelpTier::Basic},
        {"--prefix-cache 0|1", "share complete prefix pages in serve mode (default 1)", shelf::app::CliHelpTier::Basic},
        {"--arena-gib G", "fixed VRAM arena per rank in GiB (0=auto)", shelf::app::CliHelpTier::Basic},
        {"--moe-vram-experts N", "EXL3 routed experts kept in VRAM per layer (-1=auto)", shelf::app::CliHelpTier::Advanced},
        {"--moe-cpu-threads N", "CPU threads per rank for offloaded EXL3 experts (0=auto)", shelf::app::CliHelpTier::Advanced},
        {"--input-ids-file PATH", "prompt token IDs file (single request)", shelf::app::CliHelpTier::Basic},
        {"--max-new-tokens N", "number of tokens to generate (default 32)", shelf::app::CliHelpTier::Basic},
        {"--temperature T", "sampling temperature (default 0.0)", shelf::app::CliHelpTier::Basic},
        {"--top-p P", "nucleus sampling top_p (default 1.0)", shelf::app::CliHelpTier::Basic},
        {"--min-p M", "min-p sampling threshold (default 0.005)", shelf::app::CliHelpTier::Basic},
        {"--top-k K", "top-k sampling (default 0)", shelf::app::CliHelpTier::Basic},
        {"--seed S", "RNG seed (default 0)", shelf::app::CliHelpTier::Basic},
        {"--serve-stdio", "serve JSON Lines generation requests", shelf::app::CliHelpTier::Basic},
        {"-h, --help", "show Basic options", shelf::app::CliHelpTier::Basic},
        {"--help-all", "show all help tiers", shelf::app::CliHelpTier::Basic},
        {"--mtp-kv-cache-dtype MODE", "MTP KV format: auto|fp8|bf16|rotg4[...] (default auto)", shelf::app::CliHelpTier::Advanced},
        {"--spec-budget-policy P", "auto|concentrate|balanced (default auto)", shelf::app::CliHelpTier::Advanced},
        {"--vision", "accept SHLFMM01 image embeddings in serve mode (default off)", shelf::app::CliHelpTier::Advanced},
        {"--vision-device auto|gpu|cpu", "Vision device selection (auto|gpu|cpu, SHLFMM01)", shelf::app::CliHelpTier::Advanced},
        {"--prefix-cache-save-interval N", "checkpoint interval, multiple of 16 (default 4096)", shelf::app::CliHelpTier::Advanced},
        {"--prefix-cache-max-entries N", "maximum host checkpoints (default 128)", shelf::app::CliHelpTier::Advanced},
        {"--resolve-parallel", "print resolved TP JSON and exit", shelf::app::CliHelpTier::Advanced},
        {"--mistral5-mcu MODE", "off|on|auto GPU-MCU v2 non-coop AQL control plane (default auto=off)", shelf::app::CliHelpTier::Advanced},
        {"--dump-logits PATH", "dump final float32 logits binary to PATH", shelf::app::CliHelpTier::Debug},
    };
    std::fprintf(f, "usage: shelf-compute mistral5 [serve] --model-dir DIR [options]\n\n");
    shelf::app::print_cli_help_entries(f, entries, std::size(entries), all);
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

Json mtp_stats_to_json(const MtpStats& ms) {
    return {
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
        {"pos_drafted", Json::array({
            ms.pos_drafted[0], ms.pos_drafted[1], ms.pos_drafted[2]
        })},
        {"pos_accepted", Json::array({
            ms.pos_accepted[0], ms.pos_accepted[1], ms.pos_accepted[2]
        })},
        {"pos_accept_rate", Json::array({
            ms.pos_accept_rate(0u), ms.pos_accept_rate(1u), ms.pos_accept_rate(2u)
        })},
        {"mtp_src_drafts", ms.mtp_src_drafts},
        {"mtp_src_accepted", ms.mtp_src_accepted},
        {"mtp_src_accept_rate", ms.mtp_src_accept_rate()},
        {"ngram_src_drafts", ms.ngram_src_drafts},
        {"ngram_src_accepted", ms.ngram_src_accepted},
        {"ngram_src_accept_rate", ms.ngram_src_accept_rate()},
        {"ngram_consulted_rounds", ms.ngram_consulted_rounds},
        {"ngram_hit_rounds", ms.ngram_hit_rounds},
        {"ngram_hit_rate", ms.ngram_hit_rate()},
        {"ngram_skip_mtp_rounds", ms.ngram_skip_mtp_rounds},
        {"ngram_tail_ext_rounds", ms.ngram_tail_ext_rounds},
        {"ngram_replace_rounds", ms.ngram_replace_rounds},
    };
}

struct PendingRequest {
    Json req_id;
    bool has_request_id = false;
    std::vector<std::int32_t> prompt;
    std::string mm_payload_path;
    std::uint32_t max_new = 32u;
    bool ignore_eos = false;
    scheduling::SamplingConfig sampling{};
    runtime::ThinkingBudget thinking{};
    scheduling::PostThinkingSampling post{};
    bool grammar = false;
    bool delayed = false;
    std::vector<std::uint32_t> mask;
};

struct ActiveRequest {
    PendingRequest req;
    std::uint32_t slot_id = 0u;
    std::vector<std::int32_t> generated;
    std::int32_t cur_tok = -1;
    std::uint64_t sample_idx = 0u;
    std::uint32_t restored = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    MtpStats mtp_stats{};
    scheduling::PostThinkingSamplingState post{};
    bool closed = false;
    bool waiting = false;
    std::uint32_t soft_index = 0;

    SamplingContext context() const {
        return {generated, req.delayed ? std::span<const std::uint32_t>{} : std::span(req.mask)};
    }

    std::uint32_t remaining() const {
        if (req.grammar || req.post.enabled || req.thinking.tokens) return 1u;
        return req.max_new - static_cast<std::uint32_t>(generated.size());
    }
};

void emit_token_batch(const std::vector<Json>& token_events, bool batch_frames) {
    shelf::app::emit_stdio_token_batch(token_events, batch_frames);
}

Json commit_token(ActiveRequest& ar, std::int32_t token) {
    auto& req = ar.req;
    shelf::app::StdioTokenState st{};
    st.thinking = req.thinking;
    st.post_config = req.post;
    st.post_state = ar.post;
    st.grammar = req.grammar;
    st.delayed_grammar = req.delayed;
    st.thinking_closed = ar.closed;
    st.waiting_mask = ar.waiting;
    st.soft_close_index = ar.soft_index;
    st.max_new_tokens = req.max_new;
    st.last_token = ar.cur_tok;
    st.sample_index = ar.sample_idx;
    st.generated = std::move(ar.generated);
    Json ev = shelf::app::commit_stdio_token(st, req.req_id, req.has_request_id,
                                             kMistral5EosTokenId, token);
    ar.post = st.post_state;
    req.delayed = st.delayed_grammar;
    ar.closed = st.thinking_closed;
    ar.waiting = st.waiting_mask;
    ar.soft_index = st.soft_close_index;
    ar.cur_tok = st.last_token;
    ar.sample_idx = st.sample_index;
    ar.generated = std::move(st.generated);
    return ev;
}

bool read_mask(const Json& req, std::uint32_t vocab, std::vector<std::uint32_t>& words) {
    return shelf::app::read_grammar_bitmask_field(req, vocab, words);
}

void parse_generation(const Json& req, PendingRequest& pr, std::uint32_t vocab) {
    app::StdioParseError error{};
    app::StdioParsedThinking thinking{};
    thinking.open_token = 34;
    thinking.close_token = 35;
    pr.sampling.temperature = 1.0f;
    pr.sampling.min_p = 0.005f;
    if (!app::parse_stdio_sampling(req, pr.sampling, error) ||
        !app::parse_stdio_thinking(req, pr.max_new, vocab, thinking, error) ||
        !app::parse_stdio_post_thinking(req, pr.sampling, thinking, pr.post, error)) {
        throw std::invalid_argument(error.message);
    }
    if (thinking.open_token != 34 || thinking.close_token != 35 ||
        std::find(thinking.soft_close_tokens.begin(), thinking.soft_close_tokens.end(),
                  kMistral5EosTokenId) != thinking.soft_close_tokens.end()) {
        throw std::invalid_argument("invalid Tekken reasoning tokens");
    }
    pr.thinking = {thinking.tokens, thinking.close_token, std::move(thinking.soft_close_tokens)};
    pr.grammar = req.value("grammar", false);
    pr.delayed = req.value("grammar_after_reasoning", false);
    if (pr.grammar ? (pr.ignore_eos || (thinking.tokens && !pr.delayed) || !read_mask(req, vocab, pr.mask))
                   : (pr.delayed || req.contains("bitmask"))) {
        throw std::invalid_argument("invalid grammar configuration or bitmask");
    }
}

Json make_done_event(const ActiveRequest& ar, const std::string& finish_reason) {
    Json ev{
        {"event", "done"},
        {"id", ar.req.req_id},
        {"finish_reason", finish_reason},
        {"prompt_tokens", ar.req.prompt.size()},
        {"restored_tokens", ar.restored},
        {"prefix_cache_hit_tokens", ar.restored},
        {"prefix_cache_miss_tokens", ar.req.prompt.size() - ar.restored},
        {"prefix_cache_hits", ar.restored ? 1 : 0},
        {"generated_tokens", ar.generated.size()},
        {"generated_ids", ar.generated},
        {"prefill_ms", ar.prefill_ms},
        {"decode_ms", ar.decode_ms},
        {"mtp_stats", mtp_stats_to_json(ar.mtp_stats)},
    };
    if (ar.req.has_request_id) ev["request_id"] = ar.req.req_id;
    return ev;
}

Json make_cancelled_pending_event(const PendingRequest& req) {
    Json ev{
        {"event", "done"},
        {"id", req.req_id},
        {"finish_reason", "cancelled"},
        {"prompt_tokens", req.prompt.size()},
        {"restored_tokens", 0},
        {"prefix_cache_hit_tokens", 0},
        {"prefix_cache_miss_tokens", 0},
        {"prefix_cache_hits", 0},
        {"generated_tokens", 0u},
        {"generated_ids", Json::array()},
        {"prefill_ms", 0.0},
        {"decode_ms", 0.0},
        {"mtp_stats", mtp_stats_to_json(MtpStats{})},
    };
    if (req.has_request_id) ev["request_id"] = req.req_id;
    return ev;
}

Json make_error_event(const PendingRequest& req, const std::string& message) {
    return shelf::app::make_stdio_error_event(req.req_id, message, {}, true, req.has_request_id);
}

constexpr int kFatalServeExit = 3;

struct Mistral5ServeMeta {
    std::uint32_t max_seq_len = 4096u;
    bool max_seq_len_auto = true;
    bool vision = false;
    bool kv_dtype_auto = true;
    bool mtp_auto = true;
    std::uint32_t verify_budget = 0;
    runtime::SpecBudgetPolicy budget_policy = runtime::SpecBudgetPolicy::Auto;
    float presence_penalty = 0;
};

int run_serve_loop(Executor& exec, const Mistral5ServeMeta& meta) {
    const std::uint32_t max_seq_len = meta.max_seq_len;
    const std::uint32_t max_conc = exec.max_concurrent_requests();
    const auto& cache = exec.slot_pool().prefix_config();
    const bool use_multi_slot = max_conc > 1u || cache.max_entries;
    std::uint64_t hit_tokens = 0, miss_tokens = 0, hits = 0;
    const auto& state = exec.residency().ranks.front().state;
    const auto kv_dtype = format_kv_cache_dtype(state.kv_format);
    const auto mtp_kv_dtype = exec.residency().mtp_loaded
        ? format_kv_cache_dtype(state.mtp_kv_format) : "disabled";
    bool batch_frames = false;
    bool shutdown_requested = false;
    ServeFatalState fatal_state;
    auto observe_fatal = [&](const Status& status = Status::make_ok()) {
        return fatal_state.observe(status, exec.p2p_aborted(), exec.mcu_poisoned());
    };

    shelf::app::ScopedNonBlockingStdin io_guard(STDIN_FILENO);
    auto restore_io = [&]() { io_guard.restore(); };

    auto make_capabilities = [&]() -> Json {
        const bool mtp_on = exec.mtp_enabled();
        const bool ng_on = exec.ngram_enabled() && !use_multi_slot;
        const std::uint32_t mtp_d = mtp_on ? exec.max_mtp_drafts() : 0u;
        return {
            {"vision_supported", meta.vision},
            {"vision_gpu", false},
            {"vision_payload_format", meta.vision ? "SHLFMM01" : "none"},
            {"prefix_cache", cache.max_entries != 0},
            {"prefix_cache_checkpoints", cache.max_entries},
            {"prefix_cache_checkpoints_auto", false},
            {"prefix_cache_policy", "lru"},
            {"prefix_cache_host_bytes", cache.max_entries ? cache.host_bytes : 0},
            {"prefix_cache_save_interval", cache.save_interval},
            {"min_p", true},
            {"presence_penalty", true},
            {"reasoning_budget_tokens", true},
            {"post_thinking", true},
            {"grammar", true},
            {"spec_verify_budget", meta.verify_budget},
            {"spec_budget_policy", runtime::spec_budget_policy_name(meta.budget_policy)},
            {"batch_frames", true},
            {"max_seq_len", max_seq_len},
            {"max_seq_len_auto", meta.max_seq_len_auto},
            {"max_concurrent_requests", max_conc},
            {"reconfigure", true},
            {"kv_cache_dtype", kv_dtype},
            {"mtp_kv_cache_dtype", mtp_kv_dtype},
            {"kv_cache_dtype_auto", meta.kv_dtype_auto},
            {"kv_tier", false},
            {"mtp", mtp_on},
            {"mtp_enabled", mtp_on},
            {"mtp_auto", meta.mtp_auto},
            {"mtp_drafts", mtp_d},
            {"max_mtp_drafts", exec.max_mtp_drafts()},
            {"dyn_k", exec.dyn_k_enabled()},
            {"spec_mode", mtp_on ? "mtp" : (ng_on ? "ngram" : "off")},
            {"spec_drafts", mtp_d},
            {"ngram_enabled", ng_on},
            {"mistral5_mcu", exec.mcu_v2_enabled()},
            {"reasoning_effort", Json::array({"low", "high", "max"})},
        };
    };

    reply_json({
        {"event", "ready"},
        {"protocol_version", 1},
        {"backend", "mistral5"},
        {"vocab_size", exec.config().vocab_size},
        {"max_seq_len", max_seq_len},
        {"max_concurrent_requests", max_conc},
        {"capabilities", make_capabilities()},
    });

    shelf::app::JsonlInput input{STDIN_FILENO};
    std::deque<PendingRequest> queued;
    std::vector<ActiveRequest> active;
    active.reserve(max_conc);

    auto emit_stats = [&]() {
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
                {"kv_cache_dtype", kv_dtype},
                {"mtp_kv_cache_dtype", mtp_kv_dtype},
                {"fp8_indexer", rr.state.fp8_indexer},
            });
        }
        const SlotPoolStats ps = exec.slot_pool().stats();
        const std::uint32_t page_tokens = use_multi_slot ? ps.page_tokens : max_seq_len;
        const std::uint32_t total_pages = use_multi_slot ? ps.total_pages : 1u;
        const std::uint32_t used_pages = use_multi_slot ? ps.used_pages : (active.empty() ? 0u : 1u);
        const std::uint32_t free_pages = use_multi_slot ? ps.free_pages : (active.empty() ? 1u : 0u);
        const std::uint32_t cap_tokens = use_multi_slot ? (ps.total_pages * ps.page_tokens) : max_seq_len;
        const std::uint32_t free_tokens = use_multi_slot ? (ps.free_pages * ps.page_tokens) : (active.empty() ? max_seq_len : 0u);
        reply_json({
            {"event", "stats"},
            {"prefix_cache_hit_tokens", hit_tokens},
            {"prefix_cache_miss_tokens", miss_tokens},
            {"prefix_cache_hits", hits},
            {"prefix_cache_entries", exec.slot_pool().prefix_entries()},
            {"prefix_cache_bytes", exec.slot_pool().prefix_bytes()},
            {"prefix_cache_evictions", exec.slot_pool().prefix_evictions()},
            {"max_concurrent_requests", max_conc},
            {"slot_tokens", max_seq_len},
            {"kv", {
                {"page_tokens", page_tokens},
                {"total_pages", total_pages},
                {"used_pages", used_pages},
                {"cached_pages", ps.cached_pages},
                {"free_pages", free_pages},
                {"capacity_tokens", cap_tokens},
                {"free_tokens", free_tokens},
                {"active_requests", active.size()},
                {"queued_requests", queued.size()},
                {"overcommit_pages", ps.overcommit_pages},
                {"banker_safe", ps.banker_safe},
            }},
            {"active_requests", active.size()},
            {"queued_requests", queued.size()},
            {"tp_size", exec.residency().tp_size},
            {"dcp_enabled", exec.residency().dcp_enabled},
            {"dcp_page_size", exec.residency().dcp_page_size},
            {"p2p_enabled", exec.residency().p2p_enabled},
            {"graph_enabled", exec.residency().graph_enabled},
            {"mk_enabled", exec.residency().mk_enabled},
            {"mistral5_mcu_enabled", exec.mcu_v2_enabled()},
            {"mistral5_mcu_stats", {
                {"epochs", exec.mcu_v2_stats().epochs},
                {"burst_steps", exec.mcu_v2_stats().burst_steps},
                {"mtp_epochs", exec.mcu_v2_stats().mtp_epochs},
                {"mtp_rounds", exec.mcu_v2_stats().mtp_rounds},
                {"sampling_epochs", exec.mcu_v2_stats().sampling_epochs},
                {"kicks", exec.mcu_v2_stats().kicks},
                {"plan_builds", exec.mcu_v2_stats().plan_builds},
                {"plan_hits", exec.mcu_v2_stats().plan_hits},
                {"fallbacks", exec.mcu_v2_stats().fallbacks},
                {"active_variants", exec.mcu_v2_stats().active_variants},
                {"vram_bytes_per_rank", exec.mcu_v2_stats().vram_bytes_per_rank},
                {"shared_wgp", exec.mcu_v2_stats().shared_wgp},
            }},
            {"graph_captures", exec.graph_cache().captures()},
            {"graph_replays", exec.graph_cache().replays()},
            {"graph_fallbacks", exec.graph_cache().fallbacks()},
            {"mtp_enabled", exec.mtp_enabled()},
            {"max_mtp_drafts", exec.max_mtp_drafts()},
            {"dyn_k_enabled", exec.dyn_k_enabled()},
            {"ngram_enabled", exec.ngram_enabled() && !use_multi_slot},
            {"mtp_stats", mtp_stats_to_json(exec.mtp_stats())},
            {"arena_used_bytes", total_arena_used},
            {"arena_capacity_bytes", total_arena_cap},
            {"weight_bytes", total_weights},
            {"ranks", ranks_json},
        });
    };

    auto release = [&](std::uint32_t slot) {
        if (!use_multi_slot) return;
        const Status st = exec.release_slot(slot);
        if (!st.ok()) {
            std::fprintf(stderr, "%s\n", st.message().c_str());
            input.error = true;
        }
    };

    auto cancel_by_id = [&](const Json& target_id) {
        for (auto it = queued.begin(); it != queued.end(); ++it) {
            if (it->req_id == target_id) {
                reply_json(make_cancelled_pending_event(*it));
                queued.erase(it);
                return;
            }
        }
        for (auto it = active.begin(); it != active.end(); ++it) {
            if (it->req.req_id == target_id) {
                reply_json(make_done_event(*it, "cancelled"));
                release(it->slot_id);
                active.erase(it);
                return;
            }
        }
    };

    auto drain_stdin = [&](bool block) {
        shelf::app::jsonl_poll_and_read(input, block);
        std::string line;
        while (shelf::app::jsonl_take_line(input, line)) {
            if (observe_fatal()) break;
            if (line.empty()) continue;
            Json req;
            try {
                req = Json::parse(line);
            } catch (const std::exception& e) {
                reply_json({{"event", "error"}, {"message", std::string("invalid json: ") + e.what()}});
                continue;
            }
            std::string op;
            std::string op_err;
            if (!extract_serve_op(req, op, op_err)) {
                reply_json({{"event", "error"}, {"message", op_err}});
                continue;
            }
            const bool has_req_id = req.contains("request_id");
            const Json req_id = has_req_id ? req.at("request_id")
                : (req.contains("id") ? req.at("id") : Json(0u));
            auto reply_request = [&](Json ev) {
                if (has_req_id) ev["request_id"] = req_id;
                if (ev.contains("token")) ev["token_id"] = ev.at("token");
                reply_json(ev);
            };
            if (op == "ping") {
                if (req.contains("batch_frames") && req.at("batch_frames").is_boolean()) {
                    batch_frames = req.at("batch_frames").get<bool>();
                }
                reply_json({
                    {"event", "pong"},
                    {"protocol_version", 1},
                    {"capabilities", make_capabilities()},
                });
                continue;
            }
            if (op == "shutdown" || op == "quit") {
                shutdown_requested = true;
                break;
            }
            if (op == "stats") {
                emit_stats();
                continue;
            }
            if (!valid_request_id(req_id) || (has_req_id && req.contains("id") && req.at("id") != req_id) ||
                (op == "cancel" && !has_req_id && !req.contains("id"))) {
                reply_json({{"event", "error"}, {"message", "invalid or missing request id"}});
                continue;
            }
            if (op == "cancel") {
                cancel_by_id(req_id);
                continue;
            }
            if (op == "mask") {
                auto it = std::find_if(active.begin(), active.end(),
                    [&](const auto& ar) { return ar.req.req_id == req_id; });
                if (it == active.end() || !it->waiting) {
                    reply_request({{"event", "error"}, {"id", req_id}, {"message", "unexpected grammar mask"}});
                } else if (!read_mask(req, exec.config().vocab_size, it->req.mask)) {
                    reply_request({{"event", "error"}, {"id", req_id}, {"message", "invalid grammar mask"}});
                    release(it->slot_id);
                    active.erase(it);
                } else {
                    it->waiting = false;
                }
                continue;
            }
            if (op == "reconfigure") {
                if (!active.empty() || !queued.empty()) {
                    reply_request({{"event", "error"}, {"id", req_id}, {"message", "reconfigure requires idle server"}});
                    continue;
                }
                ReconfigureRequest patch{};
                std::string err_msg;
                if (!parse_reconfigure_request(
                        req, exec.residency().mtp_loaded,
                        exec.mtp_enabled() ? exec.max_mtp_drafts() : 0u,
                        exec.dyn_k_configured(), patch, err_msg)) {
                    reply_request({{"event", "error"}, {"id", req_id}, {"message", err_msg}});
                    continue;
                }
                Status rst = exec.reset();
                if (!rst.ok()) {
                    const bool fatal = observe_fatal(rst);
                    reply_request({{"event", "error"}, {"id", req_id},
                                   {"message", fatal ? fatal_state.message() : rst.message()}});
                    if (fatal) break;
                    continue;
                }
                hit_tokens = miss_tokens = hits = 0;
                exec.configure_mtp(patch.mtp_drafts, patch.dyn_k_mode);
                exec.reset_mtp_stats();
                reply_request({
                    {"event", "reconfigured"},
                    {"id", req_id},
                    {"ok", true},
                    {"mtp_enabled", exec.mtp_enabled()},
                    {"max_mtp_drafts", exec.max_mtp_drafts()},
                    {"dyn_k_enabled", exec.dyn_k_enabled()},
                    {"ngram_enabled", exec.ngram_enabled() && !use_multi_slot},
                });
                continue;
            }
            if (std::any_of(queued.begin(), queued.end(), [&](const auto& q) { return q.req_id == req_id; }) ||
                std::any_of(active.begin(), active.end(), [&](const auto& a) { return a.req.req_id == req_id; })) {
                reply_json({{"event", "error"}, {"id", req_id}, {"message", "duplicate request id"}});
                continue;
            }
            if (req.contains("mm_payload_path") && (!meta.vision || op != "generate" ||
                    !req.at("mm_payload_path").is_string() ||
                    req.at("mm_payload_path").get_ref<const std::string&>().empty() ||
                    req.at("mm_payload_path").get_ref<const std::string&>().find('\0') != std::string::npos)) {
                reply_request({{"event", "error"}, {"id", req_id}, {"message", "unsupported or invalid mm_payload_path"}});
                continue;
            }
            if (op == "forward_logits") {
                if (!active.empty() || !queued.empty()) {
                    reply_request({{"event", "error"}, {"id", req_id}, {"message", "forward_logits requires idle server"}});
                    continue;
                }
                try {
                    std::vector<std::int32_t> prompt = parse_tokens(req, exec.config().vocab_size);
                    const bool all_positions = req.value("all_positions", false);
                    const std::string dump_path = req.value("dump_path", std::string());
                    if (prompt.empty() || prompt.size() > max_seq_len) {
                        reply_request({{"event", "error"}, {"id", req_id}, {"message", "invalid prompt length"}});
                        continue;
                    }
                    std::uint32_t restored = 0;
                    const auto t0 = std::chrono::steady_clock::now();
                    auto lr = [&]() -> Result<std::vector<float>> {
                        if (!cache.max_entries || all_positions || prompt.size() == max_seq_len) {
                            const auto rst = exec.reset();
                            if (!rst.ok()) return rst;
                            return all_positions ? exec.forward_all_logits(prompt) : exec.forward_last_logits(prompt);
                        }
                        auto slot = exec.acquire_slot(static_cast<std::uint32_t>(prompt.size()), 1);
                        if (!slot.ok()) return slot.status();
                        std::vector<float> logits;
                        auto result = exec.prefill_slot(slot.value(), prompt, {}, 0, exec.mtp_enabled(), &logits);
                        restored = exec.slot_pool().slot(slot.value()).restored_tokens;
                        const auto released = exec.release_slot(slot.value());
                        if (!result.ok()) return result.status();
                        if (!released.ok()) return released;
                        return logits;
                    }();
                    const auto t1 = std::chrono::steady_clock::now();
                    if (!lr.ok()) {
                        const bool fatal = observe_fatal(lr.status());
                        reply_request({{"event", "error"}, {"id", req_id},
                                       {"message", fatal ? fatal_state.message() : lr.status().message()}});
                        if (fatal) break;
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
                        {"restored_tokens", restored},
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
            if (op != "generate") {
                reply_request({{"event", "error"}, {"message", "unsupported op: " + op}});
                continue;
            }
            try {
                PendingRequest pr{};
                pr.req_id = req_id;
                pr.has_request_id = has_req_id;
                pr.prompt = parse_tokens(req, exec.config().vocab_size);
                pr.mm_payload_path = req.value("mm_payload_path", std::string{});
                if (!valid_generation_fields(req)) {
                    throw std::invalid_argument("invalid generation fields or per-request MTP override");
                }
                pr.max_new = req.value("max_new_tokens", 32u);
                pr.ignore_eos = req.value("ignore_eos", false);
                pr.sampling.presence_penalty = meta.presence_penalty;
                parse_generation(req, pr, exec.config().vocab_size);
                if (pr.prompt.empty() || pr.max_new == 0u || pr.prompt.size() + pr.max_new > max_seq_len) {
                    reply_request({{"event", "error"}, {"id", req_id}, {"message", "invalid prompt or context length"}});
                    continue;
                }
                queued.push_back(std::move(pr));
            } catch (const std::exception& e) {
                reply_request({{"event", "error"}, {"id", req_id}, {"message", e.what()}});
            }
        }
    };

    while (!shutdown_requested && !input.error && !std::ferror(stdout) && !fatal_state.fatal()) {
        observe_fatal();
        if (fatal_state.fatal()) break;
        drain_stdin(active.empty() && queued.empty());
        if (observe_fatal() || shutdown_requested || input.error || std::ferror(stdout)) break;
        if (input.eof && active.empty() && queued.empty()) break;

        while (!queued.empty() && active.size() < max_conc && !shutdown_requested && !input.error && !fatal_state.fatal()) {
            const PendingRequest& front = queued.front();
            if (use_multi_slot && !exec.slot_pool().can_admit(
                    static_cast<std::uint32_t>(front.prompt.size()), front.max_new)) {
                break;
            }
            PendingRequest req = std::move(queued.front());
            queued.pop_front();

            ActiveRequest ar{};
            ar.req = std::move(req);
            ar.generated.reserve(ar.req.max_new);
            ar.post.reset_for_prompt(ar.req.post, ar.req.prompt.data(), ar.req.prompt.size());
            const auto sampling = ar.post.resolve(ar.req.sampling);
            engine::MmPayloadHostData payload;
            ImageRows images{};
            if (!ar.req.mm_payload_path.empty()) {
                engine::MmPayloadExpectation expected{};
                expected.seq_len = static_cast<std::uint32_t>(ar.req.prompt.size());
                expected.hidden_size = exec.config().dim;
                std::string error;
                if (!engine::load_mm_payload_host(ar.req.mm_payload_path, expected, payload, error)) {
                    Json ev{{"event", "error"}, {"id", ar.req.req_id}, {"message", error}};
                    if (ar.req.has_request_id) ev["request_id"] = ar.req.req_id;
                    reply_json(ev);
                    continue;
                }
                images = {payload.embed_positions, payload.embeds_bf16};
            }

            if (use_multi_slot) {
                auto slot_r = exec.acquire_slot(
                    static_cast<std::uint32_t>(ar.req.prompt.size()), ar.req.max_new);
                if (!slot_r.ok()) {
                    const bool fatal = observe_fatal(slot_r.status());
                    Json ev{{"event", "error"}, {"id", ar.req.req_id},
                            {"message", fatal ? fatal_state.message() : slot_r.status().message()}};
                    if (ar.req.has_request_id) ev["request_id"] = ar.req.req_id;
                    reply_json(ev);
                    if (fatal) break;
                    continue;
                }
                ar.slot_id = slot_r.value();
                const auto p_t0 = std::chrono::steady_clock::now();
                auto first_r = exec.prefill_slot(
                    ar.slot_id, ar.req.prompt, sampling, ar.sample_idx, exec.mtp_enabled(), nullptr, ar.context(), images);
                const auto p_t1 = std::chrono::steady_clock::now();
                ar.prefill_ms = std::chrono::duration<double, std::milli>(p_t1 - p_t0).count();
                if (!first_r.ok()) {
                    release(ar.slot_id);
                    const bool fatal = observe_fatal(first_r.status());
                    Json ev{{"event", "error"}, {"id", ar.req.req_id},
                            {"message", fatal ? fatal_state.message() : first_r.status().message()}};
                    if (ar.req.has_request_id) ev["request_id"] = ar.req.req_id;
                    reply_json(ev);
                    if (fatal) break;
                    continue;
                }
                ar.cur_tok = first_r.value();
            } else {
                Status rst = exec.reset();
                if (!rst.ok()) {
                    const bool fatal = observe_fatal(rst);
                    Json ev{{"event", "error"}, {"id", ar.req.req_id},
                            {"message", fatal ? fatal_state.message() : rst.message()}};
                    if (ar.req.has_request_id) ev["request_id"] = ar.req.req_id;
                    reply_json(ev);
                    if (fatal) break;
                    continue;
                }
                exec.reset_mtp_stats();
                const auto p_t0 = std::chrono::steady_clock::now();
                auto first_r = exec.prefill_speculative(ar.req.prompt, sampling, ar.sample_idx, ar.context(), images);
                const auto p_t1 = std::chrono::steady_clock::now();
                ar.prefill_ms = std::chrono::duration<double, std::milli>(p_t1 - p_t0).count();
                if (!first_r.ok()) {
                    const bool fatal = observe_fatal(first_r.status());
                    Json ev{{"event", "error"}, {"id", ar.req.req_id},
                            {"message", fatal ? fatal_state.message() : first_r.status().message()}};
                    if (ar.req.has_request_id) ev["request_id"] = ar.req.req_id;
                    reply_json(ev);
                    if (fatal) break;
                    continue;
                }
                ar.cur_tok = first_r.value();
            }

            if (use_multi_slot) ar.restored = exec.slot_pool().slot(ar.slot_id).restored_tokens;
            hit_tokens += ar.restored;
            miss_tokens += ar.req.prompt.size() - ar.restored;
            hits += ar.restored != 0;
            reply_json(commit_token(ar, ar.cur_tok));
            const bool hit_eos = (!ar.req.ignore_eos && ar.cur_tok == kMistral5EosTokenId);
            if (hit_eos || ar.generated.size() >= ar.req.max_new) {
                reply_json(make_done_event(ar, hit_eos ? "stop" : "length"));
                release(ar.slot_id);
            } else {
                active.push_back(std::move(ar));
            }
            drain_stdin(false);
            if (observe_fatal()) break;
        }

        if (fatal_state.fatal()) break;
        if (active.empty() || shutdown_requested || input.error) continue;

        if (std::all_of(active.begin(), active.end(), [](const auto& ar) { return ar.waiting; })) {
            if (input.eof) break;
            drain_stdin(true);
            if (observe_fatal()) break;
            continue;
        }
        if (!use_multi_slot) {
            ActiveRequest& ar = active[0];
            const auto d_t0 = std::chrono::steady_clock::now();
            std::vector<std::int32_t> emitted;
            Status step_st = Status::make_ok();
            auto rr_step = exec.speculative_decode_round(
                ar.cur_tok, ar.remaining(), ar.post.resolve(ar.req.sampling), ar.sample_idx,
                ar.context(), ar.req.ignore_eos, queued.empty());
            if (!rr_step.ok()) {
                step_st = rr_step.status();
            } else {
                const auto& sr = rr_step.value();
                if (exec.mtp_enabled() || sr.ngram_consulted) {
                    if (!sr.round_summaries.empty()) {
                        for (const auto& rs : sr.round_summaries) {
                            ar.mtp_stats.record_round(
                                rs.planned_k, rs.drafted, rs.accepted, rs.emitted_n, rs.early_stopped);
                        }
                    } else {
                        ar.mtp_stats.record_round(
                            sr.planned_k, sr.drafted, sr.accepted,
                            static_cast<std::uint32_t>(sr.emitted_tokens.size()), sr.early_stopped,
                            sr.mtp_src_drafted, sr.mtp_src_accepted,
                            sr.ngram_src_drafted, sr.ngram_src_accepted,
                            sr.ngram_consulted, sr.ngram_hit, sr.ngram_skip_mtp,
                            sr.ngram_tail_ext, sr.ngram_replace);
                    }
                }
                emitted = sr.emitted_tokens;
            }
            const auto d_t1 = std::chrono::steady_clock::now();
            ar.decode_ms += std::chrono::duration<double, std::milli>(d_t1 - d_t0).count();
            if (!step_st.ok()) {
                if (observe_fatal(step_st)) break;
                Json ev{{"event", "error"}, {"id", ar.req.req_id}, {"message", step_st.message()}};
                if (ar.req.has_request_id) ev["request_id"] = ar.req.req_id;
                reply_json(ev);
                active.clear();
                continue;
            }
            std::vector<Json> tok_events;
            tok_events.reserve(emitted.size());
            std::string finish_reason;
            for (const std::int32_t tok : emitted) {
                tok_events.push_back(commit_token(ar, tok));
                if (!ar.req.ignore_eos && ar.cur_tok == kMistral5EosTokenId) {
                    finish_reason = "stop";
                    break;
                }
                if (ar.generated.size() >= ar.req.max_new) {
                    finish_reason = "length";
                    break;
                }
            }
            emit_token_batch(tok_events, batch_frames);
            if (!finish_reason.empty()) {
                reply_json(make_done_event(ar, finish_reason));
                active.clear();
            }
            continue;
        }

        std::vector<BatchDecodeLaneInput> lanes;
        lanes.reserve(active.size());
        for (const auto& ar : active) {
            if (ar.waiting) continue;
            lanes.push_back({ar.slot_id, ar.cur_tok, ar.remaining(), ar.post.resolve(ar.req.sampling),
                             ar.sample_idx, ar.context(), ar.req.ignore_eos});
        }
        const bool allow_batch_burst = queued.empty();
        const auto d_t0 = std::chrono::steady_clock::now();
        auto step_r = exec.mtp_enabled()
            ? exec.batched_speculative_decode_round(lanes, allow_batch_burst)
            : exec.batched_ar_decode_step(lanes, allow_batch_burst);
        const auto d_t1 = std::chrono::steady_clock::now();
        const double step_ms = std::chrono::duration<double, std::milli>(d_t1 - d_t0).count();
        if (!step_r.ok()) {
            if (observe_fatal(step_r.status())) break;
            for (const auto& ar : active) {
                Json ev{{"event", "error"}, {"id", ar.req.req_id}, {"message", step_r.status().message()}};
                if (ar.req.has_request_id) ev["request_id"] = ar.req.req_id;
                reply_json(ev);
                release(ar.slot_id);
            }
            active.clear();
            continue;
        }

        const auto& outs = step_r.value();
        std::vector<Json> tok_events;
        std::vector<std::pair<ActiveRequest, std::string>> finished;
        std::vector<ActiveRequest> still_active;
        still_active.reserve(active.size());
        std::size_t idx = 0;
        for (auto& ar : active) {
            if (ar.waiting) {
                still_active.push_back(std::move(ar));
                continue;
            }
            const auto& out = outs[idx++];
            ar.decode_ms += step_ms;
            if (exec.mtp_enabled()) {
                if (!out.round_summaries.empty()) {
                    for (const auto& rs : out.round_summaries) {
                        ar.mtp_stats.record_round(
                            rs.planned_k, rs.drafted, rs.accepted, rs.emitted_n, rs.early_stopped);
                    }
                } else {
                    ar.mtp_stats.record_round(
                        out.planned_k, out.drafted, out.accepted,
                        static_cast<std::uint32_t>(out.emitted_tokens.size()), out.early_stopped);
                }
            }
            std::string finish_reason;
            for (const std::int32_t tok : out.emitted_tokens) {
                tok_events.push_back(commit_token(ar, tok));
                if (!ar.req.ignore_eos && ar.cur_tok == kMistral5EosTokenId) {
                    finish_reason = "stop";
                    break;
                }
                if (ar.generated.size() >= ar.req.max_new) {
                    finish_reason = "length";
                    break;
                }
            }
            if (!finish_reason.empty()) {
                finished.emplace_back(std::move(ar), std::move(finish_reason));
            } else {
                still_active.push_back(std::move(ar));
            }
        }
        emit_token_batch(tok_events, batch_frames);
        for (const auto& [ar, reason] : finished) {
            reply_json(make_done_event(ar, reason));
            release(ar.slot_id);
        }
        active = std::move(still_active);
    }

    observe_fatal();
    if (fatal_state.fatal()) {
        for (const auto& req : queued) {
            if (!std::ferror(stdout)) reply_json(make_error_event(req, fatal_state.message()));
        }
        for (const auto& ar : active) {
            if (!std::ferror(stdout)) reply_json(make_error_event(ar.req, fatal_state.message()));
        }
        queued.clear();
        active.clear();
        exec.clear_prefix_cache();
        restore_io();
        std::fprintf(stderr, "mistral5: unrecoverable P2P abort; serve loop exiting: %s\n",
                     fatal_state.message().c_str());
        return kFatalServeExit;
    }

    for (const auto& req : queued) {
        if (!std::ferror(stdout)) reply_json(make_cancelled_pending_event(req));
    }
    queued.clear();
    for (const auto& ar : active) {
        if (!std::ferror(stdout)) reply_json(make_done_event(ar, "cancelled"));
        release(ar.slot_id);
    }
    active.clear();
    if (shutdown_requested && !std::ferror(stdout)) {
        reply_json({{"event", "shutdown"}});
    }
    restore_io();
    exec.clear_prefix_cache();
    const SlotPoolStats final_stats = exec.slot_pool().stats();
    std::fprintf(
        stderr, "SERVE_POOL_USAGE kv=%u seq=%u gdn=%u\n",
        final_stats.used_pages, final_stats.active_slots, final_stats.active_slots);
    return (input.error || std::ferror(stdout)) ? 1 : 0;
}

}

int compute(int argc, char** argv) {
    bool serve_mode = false;
    RadixConfig cache{128};
    std::uint32_t enable_cache = 1;
    bool resolve_parallel = false;
    std::uint32_t requested_tp = 0u;
    std::string model_dir;
    std::string device_arg = "0";
    std::string input_ids_file;
    std::string dump_logits_path;
    std::string kv_dtype = "auto";
    std::string mtp_kv_dtype = "auto";
    std::string dcp_arg = "auto";
    std::string dyn_k_arg = "auto";
    std::string mcu_arg = "auto";
    shelf::models::MtpMode mtp_mode = shelf::models::MtpMode::Auto;
    std::int32_t mtp_drafts = -1;
    bool mtp_drafts_explicit = false;
    std::uint32_t verify_budget = 0;
    runtime::SpecBudgetPolicy budget_policy = runtime::SpecBudgetPolicy::Auto;
    std::uint32_t max_seq_len = 4096u;
    bool max_seq_len_auto = true;
    std::uint32_t max_batch_rows = kDefaultMistral5MaxBatchRows;
    if (const char* env_br = std::getenv("SHELF_MISTRAL5_MAX_BATCH_ROWS");
        env_br != nullptr && *env_br != '\0') {
        std::uint32_t parsed = 0u;
        if (parse_u32(env_br, parsed) && parsed > 0u) {
            max_batch_rows = parsed;
        }
    }
    bool vision = false;
    const char* vision_device_env = std::getenv("SHELF_VISION_DEVICE");
    std::string vision_device = vision_device_env != nullptr ? vision_device_env : "auto";
    std::uint32_t max_concurrent_requests = 1u;
    std::uint32_t new_tokens = 32u;
    float arena_gib = 0.0f;
    std::int32_t moe_vram_experts = -1;
    std::uint32_t moe_cpu_threads = 0u;
    scheduling::SamplingConfig sc{};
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
        if (arg == "--help-all") {
            print_usage(stdout, true);
            return 0;
        } else if (arg == "--help" || arg == "-h") {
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
        } else if (arg == "--mtp-kv-cache-dtype") {
            const char* v = need("--mtp-kv-cache-dtype");
            if (v == nullptr) return 2;
            mtp_kv_dtype = v;
        } else if (arg == "--dcp") {
            const char* v = need("--dcp");
            if (v == nullptr) return 2;
            dcp_arg = v;
        } else if (arg == "--mistral5-mcu") {
            const char* v = need("--mistral5-mcu");
            if (v == nullptr) return 2;
            mcu_arg = v;

        } else if (arg == "--mtp") {
            mtp_mode = shelf::models::MtpMode::ForceOn;
        } else if (arg == "--no-mtp") {
            mtp_mode = shelf::models::MtpMode::ForceOff;
        } else if (arg == "--mtp-drafts") {
            const char* v = need("--mtp-drafts");
            if (v == nullptr) return 2;
            char* end = nullptr;
            const long parsed = std::strtol(v, &end, 10);
            if (end == v || *end != '\0' || parsed < -1 || parsed > 3) return 2;
            mtp_drafts = static_cast<std::int32_t>(parsed);
            mtp_drafts_explicit = (parsed >= 0);
        } else if (arg == "--spec-verify-budget") {
            const char* v = need("--spec-verify-budget");
            if (!v || !parse_u32(v, verify_budget) || verify_budget > 8192) return 2;
        } else if (arg == "--spec-budget-policy") {
            const char* v = need("--spec-budget-policy");
            if (!v || !runtime::parse_spec_budget_policy(v, budget_policy)) return 2;
        } else if (arg == "--presence-penalty") {
            const char* v = need("--presence-penalty");
            if (!parse_f32(v, sc.presence_penalty) || std::abs(sc.presence_penalty) > 2.0f) return 2;
        } else if (arg == "--dyn-k") {
            const char* v = need("--dyn-k");
            if (v == nullptr) return 2;
            dyn_k_arg = v;
        } else if (arg == "--max-seq-len") {
            const char* v = need("--max-seq-len");
            if (v == nullptr) return 2;
            if (std::string_view(v) == "auto") {
                max_seq_len_auto = true;
            } else {
                if (!parse_u32(v, max_seq_len) || max_seq_len == 0u) return 2;
                max_seq_len_auto = false;
            }
        } else if (arg == "--vision") {
            vision = true;
        } else if (arg == "--vision-device") {
            const char* value = need("--vision-device");
            if (value == nullptr) return 2;
            if (std::string_view(value) != "auto" && std::string_view(value) != "gpu" &&
                std::string_view(value) != "cpu") {
                std::fprintf(stderr, "mistral5: invalid --vision-device %s (expected auto, gpu, or cpu)\n", value);
                return 2;
            }
            vision_device = value;
        } else if (arg == "--prefix-cache") {
            const char* v = need("--prefix-cache");
            if (!v || !parse_u32(v, enable_cache) || enable_cache > 1) return 2;
        } else if (arg == "--prefix-cache-save-interval") {
            const char* v = need("--prefix-cache-save-interval");
            if (!v || !parse_u32(v, cache.save_interval) || cache.save_interval > 65536 ||
                cache.save_interval % kDcpPageSize) return 2;
        } else if (arg == "--prefix-cache-max-entries") {
            const char* v = need("--prefix-cache-max-entries");
            if (!v || !parse_u32(v, cache.max_entries) || !cache.max_entries || cache.max_entries > 65535) return 2;
        } else if (arg == "--max-batch-rows") {
            const char* v = need("--max-batch-rows");
            if (v == nullptr || !parse_u32(v, max_batch_rows) || max_batch_rows == 0u) return 2;
        } else if (arg == "--max-new-tokens") {
            const char* v = need("--max-new-tokens");
            if (v == nullptr || !parse_u32(v, new_tokens) || new_tokens == 0u) return 2;
        } else if (arg == "--arena-gib") {
            const char* v = need("--arena-gib");
            if (v == nullptr || !parse_f32(v, arena_gib) || arena_gib < 0.0f) return 2;
        } else if (arg == "--moe-vram-experts") {
            const char* v = need("--moe-vram-experts");
            if (v == nullptr) return 2;
            moe_vram_experts = std::atoi(v);
        } else if (arg == "--moe-cpu-threads") {
            const char* v = need("--moe-cpu-threads");
            if (v == nullptr || !parse_u32(v, moe_cpu_threads)) return 2;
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
            if (v == nullptr) return 2;
            if (!parse_u32(v, requested_tp) ||
                !shelf::models::is_power_of_two_degree(requested_tp)) {
                std::fprintf(stderr,
                             "mistral5: --tensor-parallel must be a power of two (1, 2, 4, 8, ...)\n");
                return 2;
            }
        } else if (arg == "--max-concurrent-requests") {
            const char* v = need("--max-concurrent-requests");
            if (v == nullptr || !parse_u32(v, max_concurrent_requests) ||
                max_concurrent_requests == 0u || max_concurrent_requests > kMistral5MaxConcurrentRequests) {
                std::fprintf(stderr, "mistral5: --max-concurrent-requests must be in 1..%u\n",
                             kMistral5MaxConcurrentRequests);
                return 2;
            }
        } else {
            std::fprintf(stderr, "mistral5: unknown option %s\n", argv[i]);
            return 2;
        }
    }

    if (serve_mode && enable_cache) {
        if (const char* env = std::getenv("SHELF_MISTRAL5_PREFIX_CACHE_MIB")) {
            std::uint32_t mib = 0;
            if (!parse_u32(env, mib) || !mib) return 2;
            cache.host_bytes = static_cast<std::size_t>(mib) << 20;
        }
    } else {
        cache.max_entries = 0;
    }
    if (mtp_drafts_explicit && mtp_drafts == 0 && mtp_mode == shelf::models::MtpMode::ForceOn) {
        std::fprintf(stderr, "mistral5: --mtp and --mtp-drafts 0 are mutually exclusive\n");
        return 2;
    }
    if (mtp_drafts_explicit && mtp_drafts > 0 && mtp_mode == shelf::models::MtpMode::ForceOff) {
        std::fprintf(stderr, "mistral5: --no-mtp and --mtp-drafts > 0 are mutually exclusive\n");
        return 2;
    }
    if (!dump_logits_path.empty()) {
        if (mtp_mode == shelf::models::MtpMode::ForceOn || mtp_drafts > 0) {
            std::fprintf(stderr, "mistral5: --mtp and --dump-logits are mutually exclusive\n");
            return 2;
        }
        mtp_mode = shelf::models::MtpMode::ForceOff;
    }
    if (mtp_mode == shelf::models::MtpMode::ForceOff) {
        mtp_drafts = 0;
    } else if (mtp_mode == shelf::models::MtpMode::Auto) {
        if (mtp_drafts_explicit && mtp_drafts == 0) {
            mtp_mode = shelf::models::MtpMode::ForceOff;
        } else if (mtp_drafts_explicit && mtp_drafts > 0) {
            mtp_mode = shelf::models::MtpMode::ForceOn;
        }
    }

    auto kv_spec_res = parse_kv_cache_dtype(kv_dtype);
    if (!kv_spec_res.ok()) {
        std::fprintf(stderr, "%s\n", kv_spec_res.status().message().c_str());
        return 2;
    }
    KvCacheSpec kv_spec = kv_spec_res.value();
    if (const Status mtp_kv_st = parse_mtp_kv_cache_dtype(mtp_kv_dtype, kv_spec); !mtp_kv_st.ok()) {
        std::fprintf(stderr, "%s\n", mtp_kv_st.message().c_str());
        return 2;
    }
    const bool kv_dtype_auto = (kv_dtype == "auto");
    if (arena_gib >= static_cast<double>(std::numeric_limits<std::size_t>::max()) / (1ull << 30)) return 2;
    if (vision && !serve_mode) return 2;
    if (vision && vision_device != "auto" && vision_device != "gpu" && vision_device != "cpu") {
        std::fprintf(stderr, "mistral5: Vision requires --vision-device auto, gpu, or cpu\n");
        return 2;
    }
    if (model_dir.empty()) {
        print_usage(stderr);
        return 2;
    }

    std::vector<int> devices;
    if (!shelf::app::parse_devices(device_arg, devices) || devices.empty()) {
        std::fprintf(stderr, "mistral5: invalid --device list: %s\n", device_arg.c_str());
        return 2;
    }

    if (requested_tp != 0u && requested_tp != devices.size()) {
        std::fprintf(stderr,
                     "mistral5: --tensor-parallel %u does not match --device count %zu\n",
                     requested_tp, devices.size());
        return 2;
    }
    if (devices.size() > 1u &&
        !shelf::models::is_power_of_two_degree(static_cast<std::uint32_t>(devices.size()))) {
        std::fprintf(stderr,
                     "mistral5: --device count must be a power of two (1, 2, 4, 8, ...)\n");
        return 2;
    }
    for (auto it = devices.begin(); it != devices.end(); ++it) {
        if (std::find(devices.begin(), it, *it) != it) {
            std::fprintf(stderr, "mistral5: --device entries must be unique\n");
            return 2;
        }
    }
    {
        auto cfg_res = read_config(model_dir);
        if (!cfg_res.ok()) {
            std::fprintf(stderr, "%s\n", cfg_res.status().message().c_str());
            return 1;
        }
        const auto& cfg = cfg_res.value();
        auto main_kv_r = resolve_main_kv_format(cfg, kv_spec, false);
        if (!main_kv_r.ok()) {
            std::fprintf(stderr, "%s\n", main_kv_r.status().message().c_str());
            return 2;
        }
        auto mtp_kv_r = resolve_mtp_kv_format(cfg, kv_spec, false, main_kv_r.value());
        if (!mtp_kv_r.ok()) {
            std::fprintf(stderr, "%s\n", mtp_kv_r.status().message().c_str());
            return 2;
        }
        if (resolve_parallel) {
            const std::uint32_t tp = static_cast<std::uint32_t>(devices.size());
            auto plan = plan_tp_sharding(cfg, tp, 0u);
            if (!plan.ok()) {
                std::fprintf(stderr, "%s\n", plan.status().message().c_str());
                return 1;
            }
            std::printf("{\"tensor_parallel\":%u}\n", tp);
            return 0;
        }
        if (mtp_mode == shelf::models::MtpMode::ForceOn && mtp_drafts < 0) {
            mtp_drafts = static_cast<std::int32_t>(std::min<std::uint32_t>(cfg.mtp.depth, 3u));
        }
        if (max_seq_len_auto) {
            max_seq_len = cfg.max_position_embeddings > 0u
                ? std::min<std::uint32_t>(cfg.max_position_embeddings, 4096u)
                : 4096u;
        }
        if (mtp_mode == shelf::models::MtpMode::ForceOn &&
            (!cfg.mtp.enabled || cfg.mtp.n_layers == 0u || cfg.mtp.depth == 0u)) {
            std::fprintf(stderr, "mistral5: MTP requested (--mtp) but checkpoint has no MTP weights\n");
            return 1;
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
    auto mcu_res = mcu_v2::parse_mistral5_mcu_mode(mcu_arg);
    if (!mcu_res.ok()) {
        std::fprintf(stderr, "%s\n", mcu_res.status().message().c_str());
        return 2;
    }
    ResidencyOptions ropts{};
    ropts.devices = devices;
    ropts.max_seq_len = max_seq_len;
    ropts.max_batch_rows = max_batch_rows;
    ropts.max_concurrent_requests = max_concurrent_requests;
    ropts.arena_bytes_per_rank = arena_gib > 0.0f
        ? static_cast<std::size_t>(arena_gib * 1024.0 * 1024.0 * 1024.0)
        : 0u;
    ropts.kv_cache_spec = kv_spec;
    ropts.enable_mtp = (mtp_mode != shelf::models::MtpMode::ForceOff && mtp_drafts != 0);
    ropts.dcp_mode = dcp_mode_res.value();
    ropts.mcu_mode = mcu_res.value();
    ropts.moe_vram_experts = moe_vram_experts;
    ropts.moe_cpu_threads = moe_cpu_threads;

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
    exec->set_verify_budget(verify_budget, budget_policy);

    auto finish = [&](int rc) {
        if (rc == kFatalServeExit || exec->p2p_aborted() || exec->mcu_poisoned()) {
            std::fprintf(stderr, "mistral5: fatal MCU or P2P abort; skipping blocking GPU cleanup\n");
            std::cout.flush();
            std::cerr.flush();
            std::fflush(nullptr);
            std::_Exit(1);
        }
        if (exec->mcu_v2_enabled()) {
            const auto ms = exec->mcu_v2_stats();
            std::fprintf(stderr,
                         "MISTRAL5_MCU_V2_STATS epochs=%llu burst_steps=%llu mtp_epochs=%llu "
                         "mtp_rounds=%llu sampling_epochs=%llu kicks=%llu "
                         "plan_builds=%llu plan_hits=%llu fallbacks=%llu variants=%u vram_mib=%.2f shared_wgp=%d\n",
                         static_cast<unsigned long long>(ms.epochs),
                         static_cast<unsigned long long>(ms.burst_steps),
                         static_cast<unsigned long long>(ms.mtp_epochs),
                         static_cast<unsigned long long>(ms.mtp_rounds),
                         static_cast<unsigned long long>(ms.sampling_epochs),
                         static_cast<unsigned long long>(ms.kicks),
                         static_cast<unsigned long long>(ms.plan_builds),
                         static_cast<unsigned long long>(ms.plan_hits),
                         static_cast<unsigned long long>(ms.fallbacks),
                         ms.active_variants,
                         static_cast<double>(ms.vram_bytes_per_rank) / (1024.0 * 1024.0),
                         ms.shared_wgp ? 1 : 0);
        }
        const Status st = exec->shutdown();
        if (!st.ok()) {
            std::fprintf(stderr, "%s\n", st.message().c_str());
            return 1;
        }
        return rc;
    };
    if (mtp_mode == shelf::models::MtpMode::ForceOn && !exec->mtp_enabled()) {
        std::fprintf(stderr, "mistral5: MTP requested (--mtp) but checkpoint has no MTP weights\n");
        return finish(1);
    }
    if (serve_mode) {
        exec->configure_prefix_cache(cache);
        Mistral5ServeMeta serve_meta{};
        serve_meta.vision = vision && exec->config().vision_layers != 0;
        serve_meta.verify_budget = verify_budget;
        serve_meta.budget_policy = budget_policy;
        serve_meta.presence_penalty = sc.presence_penalty;
        serve_meta.max_seq_len = max_seq_len;
        serve_meta.max_seq_len_auto = max_seq_len_auto;
        serve_meta.kv_dtype_auto = kv_dtype_auto;
        serve_meta.mtp_auto = (mtp_mode == shelf::models::MtpMode::Auto);
        const int rc = run_serve_loop(*exec, serve_meta);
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
    std::int32_t cur_tok = -1;
    std::vector<float> last_logits;

    if (dump_logits_path.empty() && new_tokens > 0u) {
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
            auto step_r = exec->speculative_decode_round(
                cur_tok, rem, sc, sample_idx, {generated}, false, true);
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
            auto lr = exec->forward_last_logits(inp);
            if (!lr.ok()) {
                std::fprintf(stderr, "%s\n", lr.status().message().c_str());
                return finish(1);
            }
            last_logits = lr.release();
            auto sampled = sample_logits_cpu(last_logits, sc, s, {generated});
            if (!sampled.ok()) {
                std::fprintf(stderr, "%s\n", sampled.status().message().c_str());
                return finish(1);
            }
            cur_tok = sampled.value();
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
            "MTP_AVG_ACCEPT_LEN=%.4f MTP_DYN_K_HIST=%llu,%llu,%llu,%llu "
            "MTP_POS_ACCEPT_RATE=%.4f,%.4f,%.4f\n",
            static_cast<unsigned long long>(ms.rounds),
            static_cast<unsigned long long>(ms.draft_tokens),
            static_cast<unsigned long long>(ms.accepted_tokens),
            ms.avg_accept_len(),
            static_cast<unsigned long long>(ms.dyn_k_histogram[0]),
            static_cast<unsigned long long>(ms.dyn_k_histogram[1]),
            static_cast<unsigned long long>(ms.dyn_k_histogram[2]),
            static_cast<unsigned long long>(ms.dyn_k_histogram[3]),
            ms.pos_accept_rate(0u),
            ms.pos_accept_rate(1u),
            ms.pos_accept_rate(2u));
    }
    return finish(0);
}

}
