#include "stdio_server.h"
#include "compute_cli.h"
#include "jsonl_input.h"
#include "stdio_request_parse.h"
#include "stdio_mask.h"
#include "stdio_wire.h"

#include <shelf/engine/serve.h>
#include <shelf/models/muse_glimmer/dstreamer.h>
#include <shelf/models/muse_glimmer/franken_ple.h>
#include <shelf/models/muse_glimmer/kv_bank.h>
#include <shelf/models/muse_glimmer/qsa_sidecar.h>
#include <shelf/models/muse_glimmer/sidecar_v6.h>
#include <shelf/components/sampling/muse_reasoning_guard.h>
#include <shelf/runtime/dflash2/dflash2_online_lora.h>
#include <shelf/runtime/runtime_request.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <poll.h>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace shelf::app {
namespace {

using shelf::engine::ServeEvent;

void emit_json(const nlohmann::json& value) {
    emit_stdio_json(value);
}

void emit_error(const nlohmann::json& request_id, const std::string& message) {
    emit_stdio_json(make_stdio_error_event(request_id, message));
}

void emit_error_with_code(const nlohmann::json& request_id, const std::string& code,
                          const std::string& message) {
    emit_stdio_json(make_stdio_error_event(request_id, message, code));
}

void append_serve_event_json(std::string& out, const ServeEvent& event) {
    switch (event.kind) {
        case ServeEvent::Kind::Token:
            out.append("{\"event\":\"token\",\"request_id\":");
            out.append(std::to_string(event.request_id));
            out.append(",\"token_id\":");
            out.append(std::to_string(event.token_id));
            if (!event.need_mask) out.append(",\"need_mask\":false");
            out.push_back('}');
            return;
        case ServeEvent::Kind::Error: {
            nlohmann::json err;
            err["event"] = "error";
            err["request_id"] = event.request_id;
            if (!event.code.empty()) err["code"] = event.code;
            err["message"] = event.message;
            out.append(err.dump());
            return;
        }
        case ServeEvent::Kind::Draft: {
            nlohmann::json draft = {
                {"event", "draft"},
                {"request_id", event.request_id},
                {"round_id", event.round_id},
                {"draft_tokens", event.draft_tokens},
            };
            out.append(draft.dump());
            return;
        }
        case ServeEvent::Kind::Done: {
            nlohmann::json done;
            done["event"] = "done";
            done["request_id"] = event.request_id;
            done["generated_ids"] = event.generated_ids;
            done["finish_reason"] = event.finish_reason;
            done["prompt_tokens"] = event.prompt_tokens;
            done["restored_tokens"] = event.restored_tokens;
            done["prefill_tokens"] = event.prefill_tokens;
            done["cache_checkpoint_tokens"] = event.cache_checkpoint_tokens;
            const auto& stats = event.dflash_stats;
            if (stats.final_k != 0u || stats.adaptive_samples != 0u) {
                done["speculative_stats"] = {
                    {"final_k", stats.final_k}, {"k_switches", stats.k_switches},
                    {"adaptive_samples", stats.adaptive_samples}, {"draft_rounds", stats.draft_rounds},
                    {"proposed_drafts", stats.proposed_drafts}, {"accepted_drafts", stats.accepted_drafts},
                    {"verify_rows", stats.verify_rows}};
                if (stats.adaptive_samples != 0) done["speculative_stats"]["acc_ema"] = stats.acc_ema;
            }
            if (!event.error_message.empty()) done["error_message"] = event.error_message;
            out.append(done.dump());
            return;
        }
    }
}

void emit_events(const std::vector<ServeEvent>& events, bool batch_frames) {
    if (events.empty()) return;
    std::string out;
    out.reserve(std::min<std::size_t>(events.size(), 4096u) * 72u + 8u);
    for (std::size_t i = 0u; i < events.size();) {
        auto end = i;
        if (batch_frames) {
            while (end < events.size() && end - i < 4096u && events[end].kind == ServeEvent::Kind::Token)
                ++end;
        }
        if (end - i > 1u) {
            out.push_back('[');
            for (; i < end; ++i) {
                append_serve_event_json(out, events[i]);
                out.push_back(i + 1u == end ? ']' : ',');
            }
        } else {
            append_serve_event_json(out, events[i++]);
        }
        out.push_back('\n');
        if (out.size() >= 1024u * 1024u || i == events.size()) {
            if (std::fwrite(out.data(), 1, out.size(), stdout) != out.size()) {
                std::perror("serve stdout");
                return;
            }
            out.clear();
        }
    }
    if (std::fflush(stdout) != 0) std::perror("serve stdout");
}

struct MtpPrefillCancel {
    JsonlInput* input = nullptr;
    int64_t external_id = 0;
    bool cancelled = false;
};

bool mtp_prefill_should_stop(void* opaque) {
    auto* cancel = static_cast<MtpPrefillCancel*>(opaque);
    if (cancel->input == nullptr) return false;
    jsonl_poll_and_read(*cancel->input, false);
    const std::string& buffer = cancel->input->buffer;
    std::size_t line_begin = cancel->input->begin;
    while (true) {
        const std::size_t newline = buffer.find('\n', line_begin);
        if (newline == std::string::npos) break;
        std::string line = buffer.substr(line_begin, newline - line_begin);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        bool matches = false;
        if (!line.empty() && line.front() == '{') {
            try {
                const nlohmann::json op = nlohmann::json::parse(line);
                int64_t cancel_id = 0;
                matches = op.value("op", std::string{}) == "cancel" &&
                          parse_stdio_request_id(op, cancel_id) &&
                          cancel_id == cancel->external_id;
            } catch (const nlohmann::json::exception&) {
            }
        }
        if (matches) {
            cancel->input->buffer.erase(line_begin, newline + 1u - line_begin);
            cancel->cancelled = true;
            return true;
        }
        line_begin = newline + 1u;
    }
    return false;
}

bool parse_generate(shelf::engine::ServeController& serve,
                    shelf::engine::ComputeSession& runtime, JsonlInput& input,
                    const nlohmann::json& request, bool batch_frames) {
    int64_t external_request_id = 0;
    if (!parse_stdio_request_id(request, external_request_id)) {
        emit_error(nullptr, "missing or invalid request_id");
        return false;
    }
    const nlohmann::json request_id = external_request_id;
    const bool mtp_path = serve.mtp_enabled() && !request.contains("grammar");
    if (serve.has_request(external_request_id) ||
        serve.is_recent_terminal(external_request_id)) {
        emit_error(request_id, "duplicate request_id");
        return false;
    }

    StdioParsedGenerate parsed;
    StdioParseError parse_error;
    if (!parse_stdio_generate_fields(request, mtp_path,
                                     static_cast<uint64_t>(runtime.config().max_seq_len),
                                     runtime.model_info().vocab_size, parsed, parse_error)) {
        emit_error_with_code(request_id, parse_error.code, parse_error.message);
        return false;
    }

    shelf::engine::ServeRequestSpec spec;
    spec.request_id = external_request_id;
    spec.input_ids = std::move(parsed.input_ids);
    spec.max_new_tokens = parsed.max_new_tokens;
    spec.ignore_eos = parsed.ignore_eos;
    spec.prefix_cache_save_hint = parsed.prefix_cache_save_hint;
    spec.mm_payload_path = std::move(parsed.mm_payload_path);
    spec.mrope_delta = parsed.mrope_delta;
    spec.sampling = parsed.sampling;
    spec.post_thinking = parsed.post_thinking;
    spec.thinking.tokens = parsed.thinking.tokens;
    spec.thinking.close_token = parsed.thinking.close_token;
    spec.thinking.soft_close_tokens = std::move(parsed.thinking.soft_close_tokens);

    if (!mtp_path) {
        spec.grammar = parsed.grammar;
        spec.grammar_delayed = parsed.grammar_delayed;
        spec.grammar_close_token = parsed.grammar_close_token;
        if (spec.grammar) {
            if (!request.contains("bitmask") || !request["bitmask"].is_string()) {
                emit_error_with_code(request_id, "invalid_argument",
                                     "invalid initial bitmask");
                return false;
            }
            const std::size_t expected =
                shelf::engine::token_mask_words(runtime.model_info().vocab_size) * sizeof(uint32_t);
            if (!decode_mask_words(request["bitmask"].get<std::string>(), expected,
                                   spec.token_bitmask)) {
                emit_error_with_code(request_id, "invalid_argument",
                                     "invalid initial bitmask");
                return false;
            }
            spec.has_token_bitmask = true;
        } else if (request.contains("bitmask")) {
            emit_error_with_code(request_id, "invalid_argument", "invalid initial bitmask");
            return false;
        }
    }

    MtpPrefillCancel prefill_cancel;
    prefill_cancel.input = &input;
    prefill_cancel.external_id = external_request_id;
    shelf::engine::ServePrefillHooks hooks;
    hooks.should_stop = [&prefill_cancel]() { return mtp_prefill_should_stop(&prefill_cancel); };
    std::vector<ServeEvent> events;
    auto admitted = serve.admit(spec, hooks, events);
    if (!admitted.ok()) {
        emit_error_with_code(request_id, "internal", admitted.status().message());
        return false;
    }
    if (!admitted.value().accepted) {
        emit_error_with_code(request_id, admitted.value().code, admitted.value().message);
        return false;
    }
    emit_events(events, batch_frames);
    return true;
}

}  // namespace

int run_serve_stdio(shelf::engine::ComputeSession& runtime, DFlashServeContext& dflash) {
    shelf::engine::ServeConfig config;
    config.dflash_enabled = dflash.enabled;
    config.dflash_adaptive = dflash.adaptive;
    config.dflash_config = dflash.config;
    config.dflash_model_dir = dflash.model_dir;
    config.dflash_drafts = dflash.drafts;
    config.spec_verify_budget = dflash.spec_verify_budget;
    config.spec_budget_policy = dflash.spec_budget_policy;
    auto controller_result = shelf::engine::ServeController::create(runtime, config);
    if (!controller_result.ok()) {
        fprintf(stderr, "serve controller create failed: %s\n",
                controller_result.status().message().c_str());
        return 1;
    }
    std::unique_ptr<shelf::engine::ServeController> serve = controller_result.release();
    if (runtime.model_info().family_name == "muse_glimmer") {
        shelf::runtime::MuseSidecarCallbacks cbs{};
        cbs.evaluate_decision = [](bool in_thinking) -> int {
            auto& sv6 = shelf::muse_glimmer::global_muse_sidecar_v6();
            if (!sv6.fast_active()) return shelf::runtime::kMuseSidecarActionContinue;
            return static_cast<int>(sv6.evaluate_autonomous_decision(in_thinking).action);
        };
        cbs.capture_anchor = []() {
            shelf::muse_glimmer::global_muse_sidecar_v6().capture_anchor_snapshot();
        };
        cbs.restore_anchor = []() {
            shelf::muse_glimmer::global_muse_sidecar_v6().restore_anchor_snapshot();
        };
        cbs.on_reasoning_context = [](bool in_thinking, uint32_t generated_tokens, uint32_t max_new_tokens) {
            auto& sv6 = shelf::muse_glimmer::global_muse_sidecar_v6();
            if (sv6.fast_active()) {
                sv6.set_reasoning_context(in_thinking, generated_tokens, max_new_tokens);
            }
        };
        shelf::runtime::register_muse_sidecar_callbacks(std::move(cbs));
    }

    const int flags = ::fcntl(STDIN_FILENO, F_GETFL);
    if (flags < 0 || ::fcntl(STDIN_FILENO, F_SETFL, flags | O_NONBLOCK) < 0) {
        std::perror("serve stdin");
        return 1;
    }
    fprintf(stderr, "SHELF_SERVE_READY\n");
    fflush(stderr);
    JsonlInput input{STDIN_FILENO};
    const auto prior_sigpipe = std::signal(SIGPIPE, SIG_IGN);
    bool batch_frames = false;
    bool exit_requested = false;
    while (!exit_requested && !std::ferror(stdout)) {
        const bool mtp_idle = !serve->mtp_enabled() || !serve->has_mtp_active();
        const bool all_waiting = serve->all_waiting_for_mask();
        jsonl_poll_and_read(input, all_waiting && mtp_idle);
        std::string line;
        while (!std::ferror(stdout) && jsonl_take_line(input, line)) {
            if (line.empty()) continue;
            nlohmann::json request;
            try {
                request = nlohmann::json::parse(line);
            } catch (const std::exception&) {
                emit_error(nullptr, "malformed json");
                continue;
            }
            if (!request.is_object()) {
                emit_error(nullptr, "request must be a json object");
                continue;
            }
            const auto* operation = stdio_operation(request);
            if (operation == nullptr) {
                emit_error(nullptr, "op must be a string");
                continue;
            }
            const std::string& op = *operation;
            if (op == "ping") {
                if (request.contains("batch_frames") && request["batch_frames"].is_boolean()) {
                    batch_frames = request["batch_frames"].get<bool>();
                }
                const auto& cfg = runtime.config();
                const bool mtp_on = serve->mtp_enabled();
                const bool dflash_on = serve->dflash_enabled();
                const bool ngram_on = cfg.ngram.enabled;
                const char* spec_mode = dflash_on
                    ? "dflash2"
                    : (mtp_on ? "mtp" : (ngram_on ? "ngram" : "off"));
                const uint32_t spec_drafts = dflash_on
                    ? serve->dflash_drafts()
                    : (mtp_on ? serve->mtp_drafts()
                              : (ngram_on ? cfg.ngram.num_drafts : 0u));
                const uint32_t c1_auto_drafts = serve->mtp_c1_auto_drafts();
                nlohmann::json capabilities = {
                    {"prefix_cache", runtime.prefix_cache_active()},
                    {"prefix_cache_checkpoints", runtime.prefix_cache_checkpoints()},
                    {"prefix_cache_checkpoints_auto", runtime.prefix_cache_checkpoints_auto()},
                    {"prefix_cache_policy",
                     shelf::runtime::prefix_cache_policy_name(runtime.prefix_cache_policy())},
                    {"prefix_cache_host_bytes", runtime.prefix_cache_host_bytes()},
                    {"max_seq_len", cfg.max_seq_len},
                    {"max_seq_len_auto", cfg.max_seq_len_requested_auto},
                    {"kv_cache_dtype",
                     format_kv_cache_dtype(cfg.kv_cache_dtype, cfg.rotg4_kv_format)},
                    {"kv_cache_dtype_auto", cfg.kv_cache_dtype_auto},
                    {"kv_tier", runtime.kv_tier_active()},
                    {"mtp_enabled", mtp_on},
                    {"mtp_auto", cfg.mtp_auto},
                    {"mtp_drafts", serve->mtp_drafts()},
                    {"mtp_c1_auto_drafts", c1_auto_drafts},
                    {"mtp_c1_dyn_k", c1_auto_drafts > 0u},
                    {"spec_mode", spec_mode},
                    {"spec_drafts", spec_drafts},
                    {"ngram_enabled", ngram_on},
                    {"systemone", runtime.systemone_active()},
                    {"vision_supported", serve->vision_supported()},
                    {"vision_gpu", serve->vision_gpu_active()},
                    {"vision_payload_format",
                     serve->vision_gpu_active() ? "SHLFMM02"
                                                : (serve->vision_supported() ? "SHLFMM01" : "none")},
                    {"batch_frames", true},
                };
                if (runtime.systemone_active()) {
                    capabilities["clef_max_prompt_tokens"] = runtime.clef_max_prompt_tokens();
                    capabilities["clef_max_questions"] = shelf::runtime::kClefMaxQuestions;
                    capabilities["clef_max_options"] = shelf::runtime::kClefMaxOptions;
                    capabilities["clef_max_lex_tokens"] = shelf::runtime::kClefMaxLexTokens;
                }
                emit_json(nlohmann::json{
                    {"event", "pong"},
                    {"protocol_version", 1},
                    {"capabilities", std::move(capabilities)},
                });
                continue;
            }
            if (op == "stats") {
                const shelf::engine::ServeStats stats = serve->stats();
                nlohmann::json prefix = {
                    {"enabled", stats.prefix_enabled},
                    {"reuse_slots", stats.reuse_slots},
                    {"entries", stats.entries},
                    {"saves", stats.saves},
                    {"hits", stats.hits},
                    {"misses", stats.misses},
                    {"restores", stats.restores},
                    {"evictions", stats.evictions},
                    {"pruned", stats.pruned},
                };
                nlohmann::json kv_obj = {
                    {"page_tokens", stats.page_tokens},
                    {"total_pages", stats.total_pages},
                    {"used_pages", stats.used_pages},
                    {"free_pages", stats.free_pages},
                    {"capacity_tokens", stats.total_pages * stats.page_tokens},
                    {"free_tokens", stats.free_pages * stats.page_tokens},
                    {"active_requests", stats.active_requests},
                    {"queued_requests", stats.queued_requests},
                    {"banker_safe", stats.banker_safe},
                    {"overcommit_pages", stats.overcommit_pages},
                };
                if (runtime.kv_tier_adapter()) {
                    const auto tier = runtime.kv_tier_stats();
                    if (tier.ok()) {
                        kv_obj["active_leases"] = tier.value().active_leases;
                        kv_obj["crc_failures"] = tier.value().crc_failures;
                    }
                }
                if (runtime.far_lru_active()) {
                    const auto lru_res = runtime.far_lru_stats();
                    if (lru_res.ok()) {
                        const auto& st = lru_res.value();
                        kv_obj["far_lru"] = {
                            {"enabled", true},
                            {"hits", st.hits},
                            {"misses", st.misses},
                            {"overflow_fallbacks", st.overflow_fallbacks},
                            {"total_lookups", st.total_lookups},
                        };
                    }
                }
                const auto spec = serve->spec_stats();
                emit_json(nlohmann::json{
                    {"event", "stats"},
                    {"speculative", {
                        {"rounds", spec.rounds}, {"lane_rounds", spec.lane_rounds},
                        {"proposed_drafts", spec.proposed_drafts},
                        {"accepted_drafts", spec.accepted_drafts},
                        {"emitted_tokens", spec.emitted_tokens}, {"round_ms", spec.round_ms},
                        {"serve_mcu_mtp_rounds", spec.serve_mcu_mtp_rounds},
                        {"serve_mcu_mtp_verify_rounds", spec.serve_mcu_mtp_verify_rounds},
                    }},
                    {"prefix", std::move(prefix)},
                    {"kv", std::move(kv_obj)},
                });
                continue;
            }
            if (op == "shutdown") {
                std::vector<ServeEvent> events;
                serve->request_shutdown(events);
                emit_events(events, batch_frames);
                emit_json(nlohmann::json{{"event", "shutdown"}});
                exit_requested = true;
                break;
            }
            if (op == "cancel") {
                int64_t id = 0;
                if (!parse_stdio_request_id(request, id)) {
                    emit_error(nullptr, "missing or invalid request_id");
                    continue;
                }
                const nlohmann::json request_id = id;
                std::vector<ServeEvent> events;
                if (serve->cancel(id, events)) {
                    emit_events(events, batch_frames);
                    continue;
                }
                if (serve->is_recent_terminal(id)) continue;
                emit_error(request_id, "unknown or mismatched request_id");
                continue;
            }
            if (op == "draft_masks") {
                int64_t id = 0;
                if (!parse_stdio_request_id(request, id)) {
                    emit_error(nullptr, "missing or invalid request_id");
                    continue;
                }
                const nlohmann::json request_id = id;
                uint64_t round = 0;
                if (!request.contains("round_id") ||
                    !parse_stdio_uint64(request["round_id"], round)) {
                    emit_error_with_code(request_id, "invalid_argument",
                                         "invalid draft round id");
                    std::vector<ServeEvent> events;
                    serve->abandon_inflight(id, events);
                    emit_events(events, batch_frames);
                    continue;
                }
                bool pending = false;
                std::size_t count = 0;
                std::size_t words = 0;
                const shelf::Status shape = serve->draft_mask_request(id, round, pending,
                                                                      count, words);
                if (!shape.ok()) {
                    emit_error_with_code(request_id, "invalid_argument",
                                         "invalid draft masks");
                    continue;
                }
                if (!pending) continue;
                uint32_t prefix = 0;
                bool valid = parse_stdio_draft_masks_header(request, count, prefix);
                std::vector<uint32_t> masks((count + 1u) * words, 0xffffffffu);
                if (valid) {
                    for (size_t row = 0; row <= static_cast<std::size_t>(prefix); ++row) {
                        std::vector<uint32_t> row_words;
                        const auto& encoded = request["bitmasks"][row];
                        if (!encoded.is_string() ||
                            !decode_mask_words(encoded.get<std::string>(),
                                               words * sizeof(uint32_t), row_words)) {
                            valid = false;
                            break;
                        }
                        std::memcpy(masks.data() + row * words, row_words.data(),
                                    row_words.size() * sizeof(uint32_t));
                    }
                }
                if (!valid) {
                    emit_error_with_code(request_id, "invalid_argument",
                                         "invalid draft masks");
                    std::vector<ServeEvent> events;
                    serve->abandon_inflight(id, events);
                    emit_events(events, batch_frames);
                    continue;
                }
                const shelf::Status applied = serve->apply_draft_masks(
                    id, round, masks.data(), words, prefix);
                if (!applied.ok()) {
                    emit_error_with_code(request_id, "invalid_argument",
                                         "invalid draft masks");
                    std::vector<ServeEvent> events;
                    serve->abandon_inflight(id, events);
                    emit_events(events, batch_frames);
                }
                continue;
            }
            if (op == "mask") {
                int64_t id = 0;
                if (!parse_stdio_request_id(request, id)) {
                    emit_error(nullptr, "missing or invalid request_id");
                    continue;
                }
                const nlohmann::json request_id = id;
                if (!request.contains("bitmask") || !request["bitmask"].is_string()) {
                    emit_error_with_code(request_id, "invalid_argument",
                                         "unexpected or invalid bitmask");
                    std::vector<ServeEvent> events;
                    serve->abandon_inflight(id, events);
                    emit_events(events, batch_frames);
                    continue;
                }
                const std::size_t expected =
                    shelf::engine::token_mask_words(runtime.model_info().vocab_size) * sizeof(uint32_t);
                std::vector<uint32_t> words;
                if (!decode_mask_words(request["bitmask"].get<std::string>(), expected,
                                       words)) {
                    emit_error_with_code(request_id, "invalid_argument",
                                         "unexpected or invalid bitmask");
                    std::vector<ServeEvent> events;
                    serve->abandon_inflight(id, events);
                    emit_events(events, batch_frames);
                    continue;
                }
                const shelf::Status applied = serve->apply_token_mask(id, words);
                if (!applied.ok()) {
                    emit_error_with_code(request_id, "invalid_argument",
                                         "unexpected or invalid bitmask");
                    std::vector<ServeEvent> events;
                    serve->abandon_inflight(id, events);
                    emit_events(events, batch_frames);
                }
                continue;
            }
            if (op == "sidecar_v6") {
                auto& sv6 = shelf::muse_glimmer::global_muse_sidecar_v6();
                const std::string action = request.value("action", std::string{"status"});
                if (action == "reset") {
                    sv6.reset_all();
                    shelf::runtime::reset_muse_reasoning_guard_config();
                    shelf::runtime::reset_muse_reasoning_guard_stats();
                    emit_json(nlohmann::json{{"event", "sidecar_v6"}, {"action", "reset"}, {"ok", true}});
                    continue;
                }
                if (action == "reset_episode") {
                    const bool keep_inertia = request.value("keep_inertia", true);
                    sv6.reset_episode(keep_inertia);
                    const auto snap = sv6.snapshot();
                    emit_json(nlohmann::json{
                        {"event", "sidecar_v6"}, {"action", "reset_episode"}, {"ok", true},
                        {"neuromod", {{"ne", snap.neuromod.ne}, {"da", snap.neuromod.da},
                                      {"ht5", snap.neuromod.ht5}, {"ach", snap.neuromod.ach},
                                      {"cort", snap.neuromod.cort}}}});
                    continue;
                }
                if (action == "feedback") {
                    sv6.apply_feedback(
                        request.value("passed", false),
                        request.value("oracle_error", false),
                        request.value("user_correction", false));
                    const auto snap = sv6.snapshot();
                    emit_json(nlohmann::json{
                        {"event", "sidecar_v6"}, {"action", "feedback"}, {"ok", true},
                        {"salience", snap.neuromod.last_salience},
                        {"neuromod", {{"ne", snap.neuromod.ne}, {"da", snap.neuromod.da},
                                      {"ht5", snap.neuromod.ht5}, {"ach", snap.neuromod.ach},
                                      {"cort", snap.neuromod.cort},
                                      {"error_streak", snap.neuromod.error_streak},
                                      {"success_streak", snap.neuromod.success_streak}}}});
                    continue;
                }
                if (action == "set") {
                    if (request.contains("loop_lora_path") || request.contains("sleep_lora_path")) {
                        (void)runtime.release_resident_decode();
                    }
                    if (request.contains("weights_path") && request["weights_path"].is_string()) {
                        const std::string wp = request["weights_path"].get<std::string>();
                        if (!wp.empty()) {
                            const auto st = sv6.load_weights_file(wp);
                            if (!st.ok()) {
                                emit_error_with_code(nullptr, "invalid_argument", st.message());
                                continue;
                            }
                        }
                    }
                    std::vector<int> target_devs = runtime.config().devices;
                    if (target_devs.empty()) target_devs.push_back(0);
                    if (request.contains("loop_lora_path") && request["loop_lora_path"].is_string()) {
                        const std::string lp = request["loop_lora_path"].get<std::string>();
                        if (!lp.empty()) {
                            const auto st = sv6.load_loop_lora_files(lp, target_devs);
                            if (!st.ok()) {
                                emit_error_with_code(nullptr, "invalid_argument", st.message());
                                continue;
                            }
                        }
                    }
                    if (request.contains("sleep_lora_path") && request["sleep_lora_path"].is_string()) {
                        const std::string sp = request["sleep_lora_path"].get<std::string>();
                        if (!sp.empty()) {
                            const auto st = sv6.load_sleep_lora_files(sp, target_devs);
                            if (!st.ok()) {
                                emit_error_with_code(nullptr, "invalid_argument", st.message());
                                continue;
                            }
                        }
                    }
                    shelf::muse_glimmer::SidecarV6ControlConfig cfg = sv6.config();
                    cfg.enabled = request.value("enabled", true);
                    cfg.neuromod_auto = request.value("neuromod_auto", cfg.neuromod_auto);
                    cfg.trace_capture = request.value("trace_capture", cfg.trace_capture);
                    cfg.dynamic_loop_auto = request.value("dynamic_loop_auto", cfg.dynamic_loop_auto);
                    cfg.surgical_loop_mode = request.value("surgical_loop_mode", cfg.surgical_loop_mode);
                    cfg.autonomous_fsm = request.value("autonomous_fsm", cfg.autonomous_fsm);
                    cfg.harness_guard = request.value("harness_guard", cfg.harness_guard);
                    cfg.budget_tokens = request.value("budget_tokens", cfg.budget_tokens);
                    cfg.min_think_steps_for_stop = request.value("min_think_steps_for_stop", cfg.min_think_steps_for_stop);
                    cfg.max_rewind_events = request.value("max_rewind_events", cfg.max_rewind_events);
                    cfg.global_attn_scale_mult = request.value("global_attn_scale_mult", cfg.global_attn_scale_mult);
                    cfg.ach_prompt_bias = request.value("ach_prompt_bias", cfg.ach_prompt_bias);
                    cfg.ach_prompt_end = request.value("ach_prompt_end", cfg.ach_prompt_end);
                    cfg.loop_extra_passes = request.value("loop_extra_passes", cfg.loop_extra_passes);
                    cfg.loop_lora_scale = request.value("loop_lora_scale", cfg.loop_lora_scale);
                    cfg.sleep_lora_scale = request.value("sleep_lora_scale", cfg.sleep_lora_scale);
                    cfg.loop_trigger_th = request.value("loop_trigger_th", cfg.loop_trigger_th);
                    cfg.surgical_margin_th = request.value("surgical_margin_th", cfg.surgical_margin_th);
                    cfg.surgical_tap_cos_th = request.value("surgical_tap_cos_th", cfg.surgical_tap_cos_th);
                    cfg.loop_cooldown_steps = request.value("loop_cooldown_steps", cfg.loop_cooldown_steps);
                    cfg.loop_budget_cutoff = request.value("loop_budget_cutoff", cfg.loop_budget_cutoff);
                    cfg.loop_max_extra_passes = request.value("loop_max_extra_passes", cfg.loop_max_extra_passes);
                    cfg.fork_trigger_th = request.value("fork_trigger_th", cfg.fork_trigger_th);
                    cfg.stop_trigger_th = request.value("stop_trigger_th", cfg.stop_trigger_th);
                    cfg.abstain_trigger_th = request.value("abstain_trigger_th", cfg.abstain_trigger_th);
                    if (request.contains("kv_mask_spans") && request["kv_mask_spans"].is_array()) {
                        std::uint32_t cnt = 0u;
                        for (const auto& sp : request["kv_mask_spans"]) {
                            if (cnt >= shelf::muse_glimmer::kMuseMcuMaxKvMaskSpans) break;
                            if (sp.is_array() && sp.size() == 2u) {
                                cfg.kv_mask_begin[cnt] = sp[0].get<std::uint32_t>();
                                cfg.kv_mask_end[cnt] = sp[1].get<std::uint32_t>();
                                ++cnt;
                            }
                        }
                        cfg.kv_mask_span_count = cnt;
                    }
                    sv6.set_config(cfg);
                    auto rg_cfg = shelf::runtime::muse_reasoning_guard_config();
                    bool rg_changed = false;
                    if (request.contains("stop_to_answer_enabled")) {
                        rg_cfg.stop_to_answer_enabled = request["stop_to_answer_enabled"].get<bool>();
                        rg_changed = true;
                    }
                    if (request.contains("stop_hard_budget_ratio")) {
                        rg_cfg.stop_hard_budget_ratio = request["stop_hard_budget_ratio"].get<float>();
                        rg_changed = true;
                    }
                    if (request.contains("stop_min_answer_reserve")) {
                        rg_cfg.stop_min_answer_reserve = request["stop_min_answer_reserve"].get<std::uint32_t>();
                        rg_changed = true;
                    }
                    if (request.contains("stop_min_t_ratio")) {
                        rg_cfg.stop_min_t_ratio = request["stop_min_t_ratio"].get<float>();
                        rg_changed = true;
                    }
                    if (request.contains("stop_min_think_steps")) {
                        rg_cfg.stop_min_think_steps = request["stop_min_think_steps"].get<std::uint32_t>();
                        rg_changed = true;
                    }
                    if (request.contains("stop_repeat_trigger")) {
                        rg_cfg.stop_repeat_trigger = request["stop_repeat_trigger"].get<std::uint32_t>();
                        rg_changed = true;
                    }
                    if (request.contains("stop_preserve_tool_choice")) {
                        rg_cfg.stop_preserve_tool_choice = request["stop_preserve_tool_choice"].get<bool>();
                        rg_changed = true;
                    }
                    if (request.contains("rollback_enabled")) {
                        rg_cfg.rollback_enabled = request["rollback_enabled"].get<bool>();
                        rg_changed = true;
                    }
                    if (request.contains("rollback_anchor_step")) {
                        rg_cfg.rollback_anchor_step = request["rollback_anchor_step"].get<std::uint32_t>();
                        rg_changed = true;
                    }
                    if (request.contains("rollback_min_step")) {
                        rg_cfg.rollback_min_step = request["rollback_min_step"].get<std::uint32_t>();
                        rg_changed = true;
                    }
                    if (request.contains("rollback_max_step")) {
                        rg_cfg.rollback_max_step = request["rollback_max_step"].get<std::uint32_t>();
                        rg_changed = true;
                    }
                    if (request.contains("rollback_max_events")) {
                        rg_cfg.rollback_max_events = request["rollback_max_events"].get<std::uint32_t>();
                        rg_changed = true;
                    }
                    if (request.contains("rollback_temp_boost")) {
                        rg_cfg.rollback_temp_boost = request["rollback_temp_boost"].get<float>();
                        rg_changed = true;
                    }
                    if (request.contains("rollback_boost_steps")) {
                        rg_cfg.rollback_boost_steps = request["rollback_boost_steps"].get<std::uint32_t>();
                        rg_changed = true;
                    }
                    if (request.contains("rollback_repeat_trigger")) {
                        rg_cfg.rollback_repeat_trigger = request["rollback_repeat_trigger"].get<std::uint32_t>();
                        rg_changed = true;
                    }
                    if (request.contains("rollback_force_at_step")) {
                        rg_cfg.rollback_force_at_step = request["rollback_force_at_step"].get<std::uint32_t>();
                        rg_changed = true;
                    }
                    if (rg_changed) {
                        shelf::runtime::set_muse_reasoning_guard_config(rg_cfg);
                    }
                    if (request.value("reset_guard_stats", false)) {
                        shelf::runtime::reset_muse_reasoning_guard_stats();
                    }
                    if (request.contains("init_neuromod") && request["init_neuromod"].is_object()) {
                        shelf::muse_glimmer::SidecarV6NeuromodState ns{};
                        const auto& jn = request["init_neuromod"];
                        ns.ne = jn.value("ne", ns.ne);
                        ns.da = jn.value("da", ns.da);
                        ns.ht5 = jn.value("ht5", ns.ht5);
                        ns.ach = jn.value("ach", ns.ach);
                        ns.cort = jn.value("cort", ns.cort);
                        sv6.set_neuromod_state(ns);
                    }
                    emit_json(nlohmann::json{{"event", "sidecar_v6"}, {"action", "set"}, {"ok", true}});
                    continue;
                }
                if (action == "drain_trace") {
                    const auto rows = sv6.drain_trace();
                    nlohmann::json arr = nlohmann::json::array();
                    for (const auto& r : rows) {
                        arr.push_back({
                            {"step", r.step},
                            {"token_id", r.token_id},
                            {"margin", r.margin},
                            {"entropy", r.entropy},
                            {"tap_cos_mid_deep", r.tap_cos_mid_deep},
                            {"tap_l2_mid", r.tap_l2_mid},
                            {"tap_l2_deep", r.tap_l2_deep},
                            {"meta", r.meta},
                            {"delta_u", r.delta_u},
                            {"scores", {
                                {"prm_survive", r.scores.prm_survive},
                                {"fork_risk", r.scores.fork_risk},
                                {"stop", r.scores.stop},
                                {"abstain", r.scores.abstain},
                                {"loop_depth", r.scores.loop_depth},
                                {"ne_drive", r.scores.ne_drive},
                            }},
                        });
                    }
                    emit_json(nlohmann::json{
                        {"event", "sidecar_v6"}, {"action", "drain_trace"}, {"rows", std::move(arr)}});
                    continue;
                }
                const auto snap = sv6.snapshot();
                const auto rg_cfg = shelf::runtime::muse_reasoning_guard_config();
                const auto rg_st = shelf::runtime::muse_reasoning_guard_stats();
                emit_json(nlohmann::json{
                    {"event", "sidecar_v6"},
                    {"action", "status"},
                    {"enabled", snap.enabled},
                    {"surgical_loop_mode", snap.surgical_loop_mode},
                    {"weights_loaded", snap.weights_loaded},
                    {"loop_lora_loaded", snap.loop_lora_loaded},
                    {"sleep_lora_loaded", snap.sleep_lora_loaded},
                    {"steps_observed", snap.steps_observed},
                    {"loop_extra_steps", snap.loop_extra_steps},
                    {"surgical_loop_fires", snap.surgical_loop_fires},
                    {"last_min_margin", snap.last_min_margin},
                    {"last_top1_val", snap.last_top1_val},
                    {"last_top2_val", snap.last_top2_val},
                    {"last_approx_entropy", snap.last_approx_entropy},
                    {"last_top1_id", snap.last_top1_id},
                    {"tap_l2_mid", snap.tap_l2_mid},
                    {"tap_l2_deep", snap.tap_l2_deep},
                    {"tap_cos_mid_deep", snap.tap_cos_mid_deep},
                    {"active_loop_extra_passes", snap.active_loop_extra_passes},
                    {"active_global_attn_scale_mult", snap.active_global_attn_scale_mult},
                    {"active_ach_prompt_bias", snap.active_ach_prompt_bias},
                    {"autonomous_fsm", snap.autonomous_fsm},
                    {"harness_guard", snap.harness_guard},
                    {"stop_triggers", snap.stop_triggers},
                    {"rewind_triggers", snap.rewind_triggers},
                    {"abstain_triggers", snap.abstain_triggers},
                    {"last_action", static_cast<int>(snap.last_action)},
                    {"trace_size", snap.trace_size},
                    {"reasoning_guard", {
                        {"stop_to_answer_enabled", rg_cfg.stop_to_answer_enabled},
                        {"stop_hard_budget_ratio", rg_cfg.stop_hard_budget_ratio},
                        {"stop_min_answer_reserve", rg_cfg.stop_min_answer_reserve},
                        {"stop_min_t_ratio", rg_cfg.stop_min_t_ratio},
                        {"stop_min_think_steps", rg_cfg.stop_min_think_steps},
                        {"stop_repeat_trigger", rg_cfg.stop_repeat_trigger},
                        {"stop_preserve_tool_choice", rg_cfg.stop_preserve_tool_choice},
                        {"rollback_enabled", rg_cfg.rollback_enabled},
                        {"rollback_anchor_step", rg_cfg.rollback_anchor_step},
                        {"rollback_min_step", rg_cfg.rollback_min_step},
                        {"rollback_max_step", rg_cfg.rollback_max_step},
                        {"rollback_max_events", rg_cfg.rollback_max_events},
                        {"rollback_temp_boost", rg_cfg.rollback_temp_boost},
                        {"rollback_boost_steps", rg_cfg.rollback_boost_steps},
                        {"rollback_repeat_trigger", rg_cfg.rollback_repeat_trigger},
                        {"stop_hits", rg_st.stop_hits},
                        {"stop_by_budget", rg_st.stop_by_budget},
                        {"stop_by_repeat", rg_st.stop_by_repeat},
                        {"stop_by_sidecar", rg_st.stop_by_sidecar},
                        {"rollback_anchors", rg_st.rollback_anchors},
                        {"rollback_hits", rg_st.rollback_hits},
                        {"rollback_by_sidecar", rg_st.rollback_by_sidecar},
                        {"rollback_by_repeat", rg_st.rollback_by_repeat},
                        {"rollback_by_forced", rg_st.rollback_by_forced},
                        {"rollback_skipped_unsafe", rg_st.rollback_skipped_unsafe},
                    }},
                    {"neuromod", {
                        {"ne", snap.neuromod.ne},
                        {"da", snap.neuromod.da},
                        {"ht5", snap.neuromod.ht5},
                        {"ach", snap.neuromod.ach},
                        {"cort", snap.neuromod.cort},
                        {"peak_ne", snap.neuromod.peak_ne},
                        {"peak_da", snap.neuromod.peak_da},
                        {"last_salience", snap.neuromod.last_salience},
                        {"repeat_streak", snap.neuromod.repeat_streak},
                        {"step_count", snap.neuromod.step_count},
                    }},
                    {"scores", {
                        {"prm_survive", snap.scores.prm_survive},
                        {"fork_risk", snap.scores.fork_risk},
                        {"stop", snap.scores.stop},
                        {"abstain", snap.scores.abstain},
                        {"loop_depth", snap.scores.loop_depth},
                        {"ne_drive", snap.scores.ne_drive},
                    }},
                    {"abstain_after16_mean", snap.abstain_after16_mean},
                    {"abstain_after16_max", snap.abstain_after16_max},
                });
                continue;
            }
            if (op == "sidecar_v7") {
                const std::string action = request.value("action", std::string{"status"});
                auto& qsa = shelf::muse_glimmer::global_muse_qsa_sidecar();
                if (action == "qsa_set") {
                    if (request.contains("qsa_path") && request["qsa_path"].is_string()) {
                        const std::string qp = request["qsa_path"].get<std::string>();
                        if (!qp.empty()) {
                            (void)runtime.release_resident_decode();
                            const auto st = qsa.load_file(qp);
                            if (!st.ok()) {
                                emit_error_with_code(nullptr, "invalid_argument", st.message());
                                continue;
                            }
                        }
                    }
                    auto cfg = qsa.config();
                    cfg.enabled = request.value("enabled", cfg.enabled);
                    cfg.sparse_prefill = request.value("sparse_prefill", cfg.sparse_prefill);
                    cfg.force_full_ga = request.value("force_full_ga", cfg.force_full_ga);
                    cfg.sink_blocks = request.value("sink_blocks", cfg.sink_blocks);
                    cfg.local_blocks = request.value("local_blocks", cfg.local_blocks);
                    if (request.contains("pin_recent_tokens") && request["pin_recent_tokens"].is_number_unsigned()) {
                        const std::uint32_t pin_toks = request["pin_recent_tokens"].get<std::uint32_t>();
                        if (pin_toks > 0u) {
                            cfg.local_blocks = std::max<std::uint32_t>(128u, (pin_toks + 3u) >> 2u);
                        }
                    }
                    cfg.budget_blocks = request.value("budget_blocks", cfg.budget_blocks);
                    cfg.min_sparse_tokens = request.value("min_sparse_tokens", cfg.min_sparse_tokens);
                    cfg.fallback_mass_th = request.value("fallback_mass_th", cfg.fallback_mass_th);
                    qsa.set_config(cfg);
                    if (qsa.fast_active()) {
                        (void)runtime.release_resident_decode();
                        std::vector<int> qsa_devs = runtime.config().devices;
                        if (qsa_devs.empty()) qsa_devs.push_back(0);
                        std::uint32_t prealloc_seq = 1u;
                        std::uint32_t prealloc_len = 4096u;
                        std::uint32_t prealloc_rows = 8192u;
                        runtime.sidecar_prealloc_bounds(prealloc_seq, prealloc_len, prealloc_rows);
                        bool prealloc_ok = true;
                        for (int d : qsa_devs) {
                            const auto pst = qsa.ensure_device_ready(
                                d, prealloc_seq, prealloc_len, prealloc_rows);
                            if (!pst.ok()) {
                                emit_error_with_code(nullptr, "internal", pst.message());
                                prealloc_ok = false;
                                break;
                            }
                        }
                        if (!prealloc_ok) continue;
                    }
                    emit_json(nlohmann::json{
                        {"event", "sidecar_v7"}, {"action", "qsa_set"}, {"ok", true},
                        {"active", qsa.fast_active()}, {"loaded", qsa.weights_loaded()}});
                    continue;
                }
                if (action == "qsa_reset_stats") {
                    const auto st = qsa.reset_stats(nullptr);
                    if (!st.ok()) {
                        emit_error_with_code(nullptr, "internal", st.message());
                        continue;
                    }
                    emit_json(nlohmann::json{{"event", "sidecar_v7"}, {"action", "qsa_reset_stats"}, {"ok", true}});
                    continue;
                }
                if (action == "decide") {
                    const bool in_thinking = request.value("in_thinking", true);
                    const auto dec = shelf::muse_glimmer::global_muse_sidecar_v6().evaluate_autonomous_decision(in_thinking);
                    emit_json(nlohmann::json{
                        {"event", "sidecar_v7"}, {"action", "decide"}, {"ok", true},
                        {"decision", static_cast<int>(dec.action)},
                        {"confidence", dec.confidence},
                        {"recommended_loop_passes", dec.recommended_loop_passes},
                        {"stop_triggers", dec.stop_triggers},
                        {"rewind_triggers", dec.rewind_triggers},
                        {"abstain_triggers", dec.abstain_triggers}});
                    continue;
                }
                if (action == "ple_set") {
                    if (request.contains("shallow_ple_path")) {
                        (void)runtime.release_resident_decode();
                    }
                    auto& ple = shelf::muse_glimmer::global_muse_franken_ple();
                    if (request.contains("shallow_ple_path") && request["shallow_ple_path"].is_string()) {
                        const std::string shp = request["shallow_ple_path"].get<std::string>();
                        if (!shp.empty()) {
                            std::vector<int> ple_devs = runtime.config().devices;
                            if (ple_devs.empty()) ple_devs.push_back(0);
                            std::uint32_t prealloc_seq = 1u;
                            std::uint32_t prealloc_len = 4096u;
                            std::uint32_t prealloc_rows = 8192u;
                            runtime.sidecar_prealloc_bounds(prealloc_seq, prealloc_len, prealloc_rows);
                            bool ok_dev = true;
                            for (int d : ple_devs) {
                                const auto st = ple.load_shallow_ple_file(shp, d, prealloc_rows);
                                if (!st.ok()) {
                                    emit_error_with_code(nullptr, "invalid_argument", st.message());
                                    ok_dev = false;
                                    break;
                                }
                            }
                            if (!ok_dev) continue;
                        }
                    }
                    auto pcfg = ple.config();
                    pcfg.shallow_ple_enabled = request.value("shallow_ple_enabled", pcfg.shallow_ple_enabled);
                    pcfg.shallow_ple_shuffled = request.value("shallow_ple_shuffled", pcfg.shallow_ple_shuffled);
                    pcfg.shallow_ple_alpha = request.value("shallow_ple_alpha", pcfg.shallow_ple_alpha);
                    pcfg.shallow_ple_shuffle_seed = request.value("shallow_ple_shuffle_seed", pcfg.shallow_ple_shuffle_seed);
                    ple.set_config(pcfg);
                    emit_json(nlohmann::json{
                        {"event", "sidecar_v7"}, {"action", "ple_set"}, {"ok", true},
                        {"shallow_active", ple.shallow_ple_active()}});
                    continue;
                }
                if (action == "ple_stats") {
                    const auto ps = shelf::muse_glimmer::global_muse_franken_ple().stats();
                    emit_json(nlohmann::json{
                        {"event", "sidecar_v7"}, {"action", "ple_stats"}, {"ok", true},
                        {"mip1_hits", ps.mip1_hits},
                        {"mip0_page_faults", ps.mip0_page_faults},
                        {"shallow_ple_injections", ps.shallow_ple_injections}});
                    continue;
                }
                if (action == "dflash_lora_set") {
                    auto& olora = shelf::runtime::dflash2::global_dflash2_online_lora();
                    if (request.contains("path") && request["path"].is_string()) {
                        const std::string p = request["path"].get<std::string>();
                        if (!p.empty()) {
                            (void)runtime.release_resident_decode();
                            std::vector<int> devs = runtime.config().devices;
                            if (devs.empty()) devs.push_back(0);
                            const auto st = olora.load_file(p, devs);
                            if (!st.ok()) {
                                emit_error_with_code(nullptr, "invalid_argument", st.message());
                                continue;
                            }
                        }
                    }
                    auto cfg = olora.config();
                    cfg.enabled = request.value("enabled", cfg.enabled);
                    cfg.alpha = request.value("alpha", cfg.alpha);
                    cfg.capture_backbone = request.value("capture_backbone", cfg.capture_backbone);
                    olora.set_config(cfg);
                    if (request.value("reset_stats", false)) {
                        olora.reset_stats();
                    }
                    const auto st = olora.stats();
                    emit_json(nlohmann::json{
                        {"event", "sidecar_v7"}, {"action", "dflash_lora_set"}, {"ok", true},
                        {"loaded", st.loaded}, {"active", st.active},
                        {"hidden_size", st.hidden_size}, {"rank", st.rank},
                        {"alpha", st.alpha}, {"generation", st.generation}});
                    continue;
                }
                if (action == "dflash_lora_stats") {
                    const auto st = shelf::runtime::dflash2::global_dflash2_online_lora().stats();
                    emit_json(nlohmann::json{
                        {"event", "sidecar_v7"}, {"action", "dflash_lora_stats"}, {"ok", true},
                        {"loaded", st.loaded}, {"active", st.active},
                        {"hidden_size", st.hidden_size}, {"rank", st.rank},
                        {"alpha", st.alpha}, {"generation", st.generation},
                        {"apply_calls", st.apply_calls}, {"apply_rows", st.apply_rows},
                        {"captured_rows", st.captured_rows}});
                    continue;
                }
                if (action == "dflash_lora_dump_capture") {
                    const std::string out_path = request.value("out_path", std::string{});
                    const auto rows = shelf::runtime::dflash2::global_dflash2_online_lora().drain_captured();
                    std::uint32_t dim = rows.empty() ? 0u : static_cast<std::uint32_t>(rows[0].hidden.size());
                    if (!out_path.empty() && !rows.empty()) {
                        std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
                        const std::uint32_t n = static_cast<std::uint32_t>(rows.size());
                        ofs.write(reinterpret_cast<const char*>(&n), sizeof(n));
                        ofs.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
                        for (const auto& r : rows) {
                            ofs.write(reinterpret_cast<const char*>(&r.row_idx), sizeof(r.row_idx));
                            ofs.write(reinterpret_cast<const char*>(&r.block_rows), sizeof(r.block_rows));
                            ofs.write(reinterpret_cast<const char*>(r.hidden.data()),
                                      static_cast<std::streamsize>(r.hidden.size() * sizeof(shelf::bf16_t)));
                        }
                    }
                    emit_json(nlohmann::json{
                        {"event", "sidecar_v7"}, {"action", "dflash_lora_dump_capture"}, {"ok", true},
                        {"rows", rows.size()}, {"hidden_size", dim}});
                    continue;
                }
                if (action == "dstreamer_set") {
                    auto& ds = shelf::muse_glimmer::global_muse_dstreamer();
                    if (request.contains("path") && request["path"].is_string()) {
                        const std::string p = request["path"].get<std::string>();
                        if (!p.empty()) {
                            (void)runtime.release_resident_decode();
                            std::vector<int> devs = runtime.config().devices;
                            if (devs.empty()) devs.push_back(0);
                            const auto st = ds.load_file(p, devs);
                            if (!st.ok()) {
                                emit_error_with_code(nullptr, "invalid_argument", st.message());
                                continue;
                            }
                        }
                    }
                    auto cfg = ds.config();
                    cfg.enabled = request.value("enabled", cfg.enabled);
                    cfg.draft_tokens = request.value("draft_tokens", cfg.draft_tokens);
                    cfg.alpha = request.value("alpha", cfg.alpha);
                    ds.set_config(cfg);
                    if (request.value("reset_stats", false)) {
                        ds.reset_stats();
                    }
                    const auto st = ds.stats();
                    emit_json(nlohmann::json{
                        {"event", "sidecar_v7"}, {"action", "dstreamer_set"}, {"ok", true},
                        {"loaded", st.loaded}, {"active", st.active},
                        {"hidden_size", st.hidden_size}, {"num_layers", st.num_layers},
                        {"max_draft_tokens", st.max_draft_tokens},
                        {"draft_tokens", st.draft_tokens},
                        {"lora_rank", st.lora_rank}, {"cond_rank", st.cond_rank},
                        {"alpha", st.alpha}});
                    continue;
                }
                if (action == "dstreamer_stats") {
                    const auto st = shelf::muse_glimmer::global_muse_dstreamer().stats();
                    emit_json(nlohmann::json{
                        {"event", "sidecar_v7"}, {"action", "dstreamer_stats"}, {"ok", true},
                        {"loaded", st.loaded}, {"active", st.active},
                        {"hidden_size", st.hidden_size}, {"num_layers", st.num_layers},
                        {"max_draft_tokens", st.max_draft_tokens},
                        {"draft_tokens", st.draft_tokens},
                        {"lora_rank", st.lora_rank}, {"cond_rank", st.cond_rank},
                        {"alpha", st.alpha},
                        {"rounds", st.rounds},
                        {"proposed_tokens", st.proposed_tokens},
                        {"accepted_tokens", st.accepted_tokens},
                        {"total_draft_ms", st.total_draft_ms},
                        {"total_verify_ms", st.total_verify_ms}});
                    continue;
                }
                if (action == "dstreamer_reset_stats") {
                    shelf::muse_glimmer::global_muse_dstreamer().reset_stats();
                    emit_json(nlohmann::json{
                        {"event", "sidecar_v7"}, {"action", "dstreamer_reset_stats"}, {"ok", true}});
                    continue;
                }
                if (action == "qsa_stats" || action == "status") {
                    const auto cfg = qsa.config();
                    const auto st_res = qsa.read_stats(nullptr);
                    shelf::muse_glimmer::MuseQsaStats stats{};
                    if (st_res.ok()) stats = st_res.value();
                    emit_json(nlohmann::json{
                        {"event", "sidecar_v7"}, {"action", action}, {"ok", true},
                        {"qsa", {
                            {"active", qsa.fast_active()},
                            {"loaded", qsa.weights_loaded()},
                            {"enabled", cfg.enabled},
                            {"force_full_ga", cfg.force_full_ga},
                            {"budget_blocks", cfg.budget_blocks},
                            {"min_sparse_tokens", cfg.min_sparse_tokens},
                            {"fallback_mass_th", cfg.fallback_mass_th},
                            {"layer_evals", stats.layer_evals},
                            {"sparse_hits", stats.sparse_hits},
                            {"ga_rollbacks", stats.ga_rollbacks},
                            {"selected_pages_sum", stats.selected_pages_sum},
                        }}});
                    continue;
                }
                emit_error(nullptr, "unknown sidecar_v7 action");
                continue;
            }
            if (op == "kv_bank") {
                const std::string action = request.value("action", std::string{"status"});
                auto& bank = shelf::muse_glimmer::global_muse_kv_bank();
                nlohmann::json extra = nlohmann::json::object();
                if (action == "arm_capture") {
                    const std::uint32_t sp = request.value("start_page", 1u);
                    const std::uint32_t np = request.value("num_pages", 0u);
                    const bool append = request.value("append", true);
                    const std::string tag = request.value("tag", std::string{});
                    const bool auto_tomb_tag = request.value("auto_tombstone_tag", false);
                    const float auto_tomb_qsa = request.value("auto_tombstone_qsa_th", 0.0f);
                    const bool auto_tomb_req_key =
                        request.value("auto_tombstone_require_key_match", false);
                    const auto role = shelf::muse_glimmer::parse_kv_bank_role(
                        request.value("role", std::string{"user"}));
                    std::vector<std::int32_t> explicit_toks;
                    if (request.contains("token_ids") && request["token_ids"].is_array()) {
                        explicit_toks.reserve(request["token_ids"].size());
                        for (const auto& v : request["token_ids"]) {
                            if (v.is_number_integer()) {
                                explicit_toks.push_back(v.get<std::int32_t>());
                            }
                        }
                    }
                    std::vector<std::string> entity_keys;
                    if (request.contains("entity_keys") && request["entity_keys"].is_array()) {
                        entity_keys.reserve(request["entity_keys"].size());
                        for (const auto& v : request["entity_keys"]) {
                            if (v.is_string()) {
                                entity_keys.push_back(v.get<std::string>());
                            }
                        }
                    }
                    if (request.contains("entity_text") && request["entity_text"].is_string()) {
                        auto extracted = shelf::muse_glimmer::extract_kv_bank_entity_keys(
                            request["entity_text"].get<std::string>());
                        entity_keys.insert(entity_keys.end(), extracted.begin(), extracted.end());
                    }
                    bank.arm_capture(
                        sp, np, append, tag, auto_tomb_tag, auto_tomb_qsa,
                        std::move(explicit_toks), role, std::move(entity_keys), auto_tomb_req_key);
                } else if (action == "disarm") {
                    bank.disarm_capture();
                } else if (action == "mount") {
                    if (request.contains("chunk_ids") && request["chunk_ids"].is_array()) {
                        std::vector<std::uint64_t> cids;
                        cids.reserve(request["chunk_ids"].size());
                        for (const auto& v : request["chunk_ids"]) {
                            if (v.is_number_unsigned()) {
                                cids.push_back(v.get<std::uint64_t>());
                            }
                        }
                        const auto st = runtime.mount_muse_kv_bank_chunks(cids);
                        if (!st.ok()) {
                            emit_error_with_code(nullptr, "internal", st.message());
                            continue;
                        }
                    } else {
                        const auto st = runtime.mount_muse_kv_bank();
                        if (!st.ok()) {
                            emit_error_with_code(nullptr, "internal", st.message());
                            continue;
                        }
                    }
                } else if (action == "select_mount") {
                    std::vector<std::int32_t> qtoks;
                    if (request.contains("query_token_ids") && request["query_token_ids"].is_array()) {
                        qtoks.reserve(request["query_token_ids"].size());
                        for (const auto& v : request["query_token_ids"]) {
                            if (v.is_number_integer()) {
                                qtoks.push_back(v.get<std::int32_t>());
                            }
                        }
                    }
                    const std::uint32_t top_k = request.value("top_k", 4u);
                    const float min_score = request.value("min_score", 1.25f);
                    const std::uint32_t max_pages = request.value("max_pages", 64u);
                    const std::uint32_t max_tool_chunks = request.contains("max_tool_chunks")
                        ? request.value("max_tool_chunks", shelf::muse_glimmer::MuseKvBankRuntime::kAutoMaxToolChunks)
                        : shelf::muse_glimmer::MuseKvBankRuntime::kAutoMaxToolChunks;
                    const auto sel = bank.select_chunks(qtoks, top_k, min_score, max_pages, max_tool_chunks);
                    const auto mst = runtime.mount_muse_kv_bank_chunks(sel.chunk_ids);
                    if (!mst.ok()) {
                        emit_error_with_code(nullptr, "internal", mst.message());
                        continue;
                    }
                    extra["selected_chunk_ids"] = sel.chunk_ids;
                    extra["scores"] = sel.scores;
                    extra["best_score"] = sel.best_score;
                    extra["selected_pages"] = sel.selected_pages;
                    extra["selected_tool_chunks"] = sel.selected_tool_chunks;
                    extra["zero_fired"] = sel.zero_fired;
                    extra["search_ms"] = sel.search_ms;
                } else if (action == "unmount") {
                    const auto st = runtime.unmount_muse_kv_bank();
                    if (!st.ok()) {
                        emit_error_with_code(nullptr, "internal", st.message());
                        continue;
                    }
                } else if (action == "clear") {
                    const auto st = runtime.clear_muse_kv_bank();
                    if (!st.ok()) {
                        emit_error_with_code(nullptr, "internal", st.message());
                        continue;
                    }
                } else if (action == "save") {
                    const std::string path = request.value("path", std::string{});
                    const auto st = bank.save_file(path);
                    if (!st.ok()) {
                        emit_error_with_code(nullptr, "io_error", st.message());
                        continue;
                    }
                    extra["path"] = path;
                } else if (action == "load") {
                    const std::string path = request.value("path", std::string{});
                    const auto ust = runtime.unmount_muse_kv_bank();
                    if (!ust.ok()) {
                        emit_error_with_code(nullptr, "internal", ust.message());
                        continue;
                    }
                    const auto st = bank.load_file(path);
                    if (!st.ok()) {
                        emit_error_with_code(nullptr, "invalid_argument", st.message());
                        continue;
                    }
                    extra["path"] = path;
                } else if (action == "compact") {
                    const std::uint32_t max_pages = request.value("max_pages", 0u);
                    const float redundancy_qsa_th = request.value(
                        "redundancy_qsa_th",
                        shelf::muse_glimmer::MuseKvBankRuntime::kDefaultCompactRedundancyQsaTh);
                    const auto ust = runtime.unmount_muse_kv_bank();
                    if (!ust.ok()) {
                        emit_error_with_code(nullptr, "internal", ust.message());
                        continue;
                    }
                    const auto cres = bank.compact(max_pages, redundancy_qsa_th);
                    extra["removed_tombstones"] = cres.removed_tombstones;
                    extra["evicted_redundant"] = cres.evicted_redundant;
                    extra["evicted_lru"] = cres.evicted_lru;
                    extra["freed_pages"] = cres.freed_pages;
                    extra["remaining_chunks"] = cres.remaining_chunks;
                    extra["remaining_pages"] = cres.remaining_pages;
                } else if (action == "tombstone") {
                    const bool tomb = request.value("tombstone", true);
                    const std::string tag = request.value("tag", std::string{});
                    const auto actor_role = shelf::muse_glimmer::parse_kv_bank_role(
                        request.value("role", std::string{"user"}));
                    if (!tag.empty()) {
                        const std::uint32_t cnt = bank.set_tombstone_by_tag(tag, tomb, actor_role);
                        extra["updated"] = cnt;
                    } else {
                        const std::uint64_t cid = request.value("chunk_id", 0ull);
                        if (!bank.set_tombstone(cid, tomb, actor_role)) {
                            emit_error_with_code(
                                nullptr, "invalid_argument",
                                "kv_bank: unknown chunk_id or protected by trust lock");
                            continue;
                        }
                        extra["updated"] = 1u;
                    }
                } else if (action == "list") {
                    const auto items = bank.list_chunks();
                    nlohmann::json arr = nlohmann::json::array();
                    for (const auto& c : items) {
                        arr.push_back(nlohmann::json{
                            {"chunk_id", c.chunk_id},
                            {"timestamp_unix", c.timestamp_unix},
                            {"hit_count", c.hit_count},
                            {"last_hit_ts", c.last_hit_ts},
                            {"num_pages", c.num_pages},
                            {"token_count", c.token_count},
                            {"tombstone", c.tombstone},
                            {"has_qsa", c.has_qsa},
                            {"role", shelf::muse_glimmer::kv_bank_role_name(c.role)},
                            {"tag", c.tag},
                            {"entity_keys", c.entity_keys},
                        });
                    }
                    extra["chunks"] = std::move(arr);
                } else if (action == "export_hot") {
                    const std::uint64_t min_hits = request.value("min_hits", 2ull);
                    const std::uint32_t max_chunks = request.value("max_chunks", 64u);
                    const std::string out_path = request.value("out_path", std::string{});
                    const auto hot = bank.export_hot_chunks(min_hits, max_chunks);
                    nlohmann::json arr = nlohmann::json::array();
                    for (const auto& h : hot) {
                        arr.push_back(nlohmann::json{
                            {"chunk_id", h.chunk_id},
                            {"timestamp_unix", h.timestamp_unix},
                            {"hit_count", h.hit_count},
                            {"last_hit_ts", h.last_hit_ts},
                            {"num_pages", h.num_pages},
                            {"role", shelf::muse_glimmer::kv_bank_role_name(h.role)},
                            {"tag", h.tag},
                            {"token_ids", h.token_ids},
                        });
                    }
                    if (!out_path.empty()) {
                        std::ofstream ofs(out_path, std::ios::trunc);
                        if (!ofs) {
                            emit_error_with_code(nullptr, "io_error", "kv_bank: cannot open export_hot out_path");
                            continue;
                        }
                        for (const auto& rec : arr) {
                            ofs << rec.dump() << "\n";
                        }
                        extra["out_path"] = out_path;
                    }
                    extra["hot_count"] = arr.size();
                    extra["hot_chunks"] = std::move(arr);
                } else if (action != "status") {
                    emit_error(nullptr, "unknown kv_bank action");
                    continue;
                }
                const auto snap = bank.snapshot();
                nlohmann::json resp = {
                    {"event", "kv_bank"}, {"action", action}, {"ok", true},
                    {"capture_armed", snap.capture_armed},
                    {"mounted", snap.mounted},
                    {"total_chunks", snap.total_chunks},
                    {"live_chunks", snap.live_chunks},
                    {"live_pages", snap.live_pages},
                    {"mounted_pages", snap.mounted_pages},
                    {"mounted_tokens", snap.mounted_tokens},
                    {"total_bytes", snap.total_bytes},
                    {"last_captured_chunk_id", snap.last_captured_chunk_id},
                    {"captures_completed", snap.captures_completed},
                    {"mounted_chunk_ids", snap.mounted_chunk_ids},
                };
                for (auto it = extra.begin(); it != extra.end(); ++it) {
                    resp[it.key()] = std::move(it.value());
                }
                emit_json(std::move(resp));
                continue;
            }
            if (op == "generate") {
                (void)parse_generate(*serve, runtime, input, request, batch_frames);
                continue;
            }
            if (op == "kv_fork_generate") {
                int64_t external_request_id = 0;
                if (!parse_stdio_request_id(request, external_request_id)) {
                    emit_error(nullptr, "missing or invalid request_id");
                    continue;
                }
                const nlohmann::json request_id = external_request_id;
                if (serve->has_inflight()) {
                    emit_error_with_code(request_id, "busy", "kv_fork_generate requires idle session");
                    continue;
                }
                shelf::engine::MuseKvForkRequest fk{};
                if (!request.contains("input_ids") || !request["input_ids"].is_array()) {
                    emit_error(request_id, "kv_fork_generate: missing input_ids");
                    continue;
                }
                for (const auto& v : request["input_ids"]) {
                    if (v.is_number_integer()) fk.input_ids.push_back(v.get<int32_t>());
                }
                fk.max_new_tokens = request.value("max_new_tokens", 4096u);
                if (request.contains("structural_boundary_ids") && request["structural_boundary_ids"].is_array()) {
                    for (const auto& v : request["structural_boundary_ids"]) {
                        if (v.is_number_integer()) fk.structural_boundary_ids.push_back(v.get<int32_t>());
                    }
                }
                if (request.contains("judge_prompt_ids") && request["judge_prompt_ids"].is_array()) {
                    for (const auto& v : request["judge_prompt_ids"]) {
                        if (v.is_number_integer()) fk.judge_prompt_ids.push_back(v.get<int32_t>());
                    }
                }
                if (request.contains("judge_yes_ids") && request["judge_yes_ids"].is_array()) {
                    for (const auto& v : request["judge_yes_ids"]) {
                        if (v.is_number_integer()) fk.judge_yes_ids.push_back(v.get<int32_t>());
                    }
                }
                if (request.contains("judge_no_ids") && request["judge_no_ids"].is_array()) {
                    for (const auto& v : request["judge_no_ids"]) {
                        if (v.is_number_integer()) fk.judge_no_ids.push_back(v.get<int32_t>());
                    }
                }
                fk.config.max_branches = request.value("max_branches", 4u);
                fk.config.min_fork_step = request.value("min_fork_step", 48u);
                fk.config.max_fork_step = request.value("max_fork_step", 1024u);
                fk.config.margin_threshold = request.value("margin_threshold", 0.90f);
                fk.config.spread_threshold = request.value("spread_threshold", 5.0f);
                fk.config.fallback_fork_at_max_step = request.value("fallback_fork_at_max_step", true);
                fk.config.diverge_steps = request.value("diverge_steps", 8u);
                fk.config.diverge_temp = request.value("diverge_temp", 0.55f);
                fk.config.think_temp_ladder = request.value("think_temp_ladder", true);
                if (request.contains("branch_think_temps") && request["branch_think_temps"].is_array()) {
                    fk.config.branch_think_temps.clear();
                    for (const auto& v : request["branch_think_temps"]) {
                        if (v.is_number()) fk.config.branch_think_temps.push_back(v.get<float>());
                    }
                }
                fk.config.stop_answer_reserve = request.value("stop_answer_reserve", 1024u);
                fk.config.asymmetric_crystal = request.value("asymmetric_crystal", false);
                fk.config.use_dflash2 = request.value("use_dflash2", true);
                fk.config.crystal_fork_step = request.value("crystal_fork_step", 2400u);
                fk.config.crystal_keep_ratio = request.value("crystal_keep_ratio", 0.10f);
                fk.config.crystal_w_keep = request.value("crystal_w_keep", 192u);
                fk.config.crystal_w_obs = request.value("crystal_w_obs", 64u);
                fk.config.crystal_mass_bias_scale = request.value("crystal_mass_bias_scale", 1.0f);
                fk.config.repeat_ngram = request.value("repeat_ngram", 32u);
                fk.config.repeat_hits = request.value("repeat_hits", 64u);
                fk.config.repeat_max_unique_4gram_ratio =
                    request.value("repeat_max_unique_4gram_ratio", 0.40f);
                fk.config.temperature = request.value("temperature", 0.0f);
                fk.config.top_p = request.value("top_p", 1.0f);
                fk.config.top_k = request.value("top_k", 0u);
                fk.config.post_thinking_temperature =
                    request.value("post_thinking_temperature", -1.0f);
                fk.config.crystal_same_seed = request.value("crystal_same_seed", false);
                if (request.contains("seed")) {
                    const auto& sv = request["seed"];
                    if (sv.is_number_unsigned()) {
                        fk.config.seed = sv.get<uint64_t>();
                    } else if (sv.is_number_integer()) {
                        fk.config.seed = static_cast<uint64_t>(sv.get<int64_t>());
                    } else {
                        fk.config.seed = 42u;
                    }
                } else {
                    fk.config.seed = 42u;
                }
                fk.dflash2 = serve->borrow_dflash2_for_kv_fork();
                auto fk_res = runtime.run_muse_kv_fork(fk);
                if (!fk_res.ok()) {
                    emit_error_with_code(request_id, "compute_error", fk_res.status().message());
                    continue;
                }
                const auto& r = fk_res.value();
                nlohmann::json br_arr = nlohmann::json::array();
                for (const auto& br : r.branches) {
                    br_arr.push_back({
                        {"generated_ids", br.generated_ids},
                        {"finish_reason", br.finish_reason},
                        {"killed", br.killed},
                        {"truncated", br.truncated},
                        {"fork_token", br.fork_token},
                        {"fork_token_logit", br.fork_token_logit},
                        {"judge_score", br.judge_score},
                        {"judge_logit_no", br.judge_logit_no},
                        {"judge_logit_yes", br.judge_logit_yes},
                        {"judged", br.judged},
                        {"think_tokens", br.think_tokens},
                        {"user_tokens", br.user_tokens},
                    });
                }
                nlohmann::json resp = {
                    {"event", "kv_fork_done"},
                    {"request_id", external_request_id},
                    {"forked", r.forked},
                    {"fork_step", r.fork_step},
                    {"fork_margin", r.fork_margin},
                    {"fork_reason", r.fork_reason},
                    {"fork_ms", r.fork_ms},
                    {"judge_ms", r.judge_ms},
                    {"total_ms", r.total_ms},
                    {"crystal_kept_mass_ratio", r.crystal_kept_mass_ratio},
                    {"crystal_dropped_count", r.crystal_dropped_count},
                    {"dflash_used", r.dflash_used},
                    {"dflash_gear_shifted", r.dflash_gear_shifted},
                    {"dflash_tokens", r.dflash_tokens},
                    {"dflash_ms", r.dflash_ms},
                    {"restored_tokens", r.restored_tokens},
                    {"cached_tokens", r.restored_tokens},
                    {"post_fork_dflash_rounds", r.post_fork_dflash_rounds},
                    {"post_fork_dflash_accepted", r.post_fork_dflash_accepted},
                    {"post_fork_dflash_drafted", r.post_fork_dflash_drafted},
                    {"post_fork_dflash_tokens", r.post_fork_dflash_tokens},
                    {"winner_index", r.winner_index},
                    {"selection_reason", r.selection_reason},
                    {"branches", std::move(br_arr)},
                };
                emit_json(std::move(resp));
                continue;
            }
            if (op == "clef_decide") {
                int64_t external_request_id = 0;
                if (!parse_stdio_request_id(request, external_request_id)) {
                    emit_error(nullptr, "missing or invalid request_id");
                    continue;
                }
                const nlohmann::json request_id = external_request_id;
                if (!runtime.systemone_active()) {
                    emit_error_with_code(request_id, "unsupported",
                                         "systemone is not enabled for this model");
                    continue;
                }
                if (serve->has_request(external_request_id)) {
                    emit_error_with_code(request_id, "invalid_argument", "duplicate request_id");
                    continue;
                }
                if (serve->has_inflight() || serve->has_mtp_active()) {
                    emit_error_with_code(request_id, "busy", "generation in progress");
                    continue;
                }
                shelf::runtime::ClefDecideRequest clef_req{};
                clef_req.request_id = external_request_id;
                StdioParseError parse_error;
                if (!parse_stdio_clef_decide(request, runtime.clef_max_prompt_tokens(),
                                             runtime.model_info().vocab_size, clef_req,
                                             parse_error)) {
                    emit_error_with_code(request_id, parse_error.code, parse_error.message);
                    continue;
                }
                auto res = runtime.clef_decide(clef_req);
                if (!res.ok()) {
                    const std::string code =
                        res.status().code() == shelf::Status::Code::out_of_range
                            ? "context_length_exceeded"
                        : res.status().code() == shelf::Status::Code::invalid_argument
                            ? "invalid_argument"
                        : res.status().code() == shelf::Status::Code::unsupported
                            ? "unsupported"
                            : "internal";
                    emit_error_with_code(request_id, code, res.status().message());
                    continue;
                }
                const auto& out = res.value();
                emit_json(nlohmann::json{
                    {"event", "clef_done"},
                    {"request_id", external_request_id},
                    {"logits", out.logits},
                    {"prompt_tokens", out.prompt_tokens},
                    {"restored_tokens", out.restored_tokens},
                    {"prefill_tokens", out.prefill_tokens},
                    {"head_ms", out.head_ms},
                });
                continue;
            }
            emit_error(request.contains("request_id") ? request["request_id"]
                                                      : nlohmann::json(),
                       "unknown op");
        }
        if (exit_requested || input.error || std::ferror(stdout) ||
            (input.eof && serve->all_waiting_for_mask() && !serve->has_mtp_active())) break;
        if ((serve->mtp_enabled() && serve->has_mtp_active()) || serve->has_inflight()) {
            std::vector<ServeEvent> events;
            serve->step(events);
            emit_events(events, batch_frames);
        } else if (input.eof) {
            break;
        }
    }
    if (::fcntl(STDIN_FILENO, F_SETFL, flags) < 0 && !input.error) input.error = errno;
    if (input.error) fprintf(stderr, "serve stdin: %s\n", std::strerror(input.error));
    if (serve->busy()) {
        std::vector<ServeEvent> events;
        serve->cancel_all_inflight(events);
        if (!std::ferror(stdout)) emit_events(events, batch_frames);
    }
    if (prior_sigpipe != SIG_ERR) std::signal(SIGPIPE, prior_sigpipe);
    serve->write_final_stats();
    serve.reset();
    (void)runtime.unmount_muse_kv_bank();
    const auto usage = runtime.pool_usage();
    std::fprintf(stderr, "SERVE_POOL_USAGE kv=%u seq=%u gdn=%u\n",
                 usage.kv_used_pages, usage.sequence_used_slots, usage.gdn_used_slots);
    shelf::runtime::clear_muse_sidecar_callbacks();
    auto sv6_shut = shelf::muse_glimmer::global_muse_sidecar_v6().shutdown();
    auto qsa_shut = shelf::muse_glimmer::global_muse_qsa_sidecar().shutdown();
    auto ple_shut = shelf::muse_glimmer::global_muse_franken_ple().shutdown();
    auto dlora_shut = shelf::runtime::dflash2::global_dflash2_online_lora().shutdown();
    auto ds_shut = shelf::muse_glimmer::global_muse_dstreamer().shutdown();
    auto shutdown_st = runtime.shutdown();
    if (!sv6_shut.ok() && shutdown_st.ok()) {
        shutdown_st = sv6_shut;
    }
    if (!qsa_shut.ok() && shutdown_st.ok()) {
        shutdown_st = qsa_shut;
    }
    if (!ple_shut.ok() && shutdown_st.ok()) {
        shutdown_st = ple_shut;
    }
    if (!dlora_shut.ok() && shutdown_st.ok()) {
        shutdown_st = dlora_shut;
    }
    if (!ds_shut.ok() && shutdown_st.ok()) {
        shutdown_st = ds_shut;
    }
    if (!shutdown_st.ok()) {
        fprintf(stderr, "runtime shutdown failed: %s\n", shutdown_st.message().c_str());
        return 1;
    }
    return input.error || std::ferror(stdout) ? 1 : 0;
}

}  // namespace shelf::app
