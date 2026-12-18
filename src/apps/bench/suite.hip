#include "atomic_output.h"
#include "bench_runners.h"
#include "inkling2.h"
#include "suite_spec.h"

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/auto_arena_budget.h>
#include <shelf/engine/compute_session.h>
#include <shelf/engine/serve.h>
#include <shelf/io/token_ids.h>
#include <shelf/models/hy4_flash/checkpoint.h>
#include <shelf/models/hy4_flash/generate.h>
#include <shelf/models/hy4_flash/residency.h>
#include <shelf/models/loaded_model.h>
#include <shelf/models/model_policy.h>
#include <shelf/runtime/dflash2/dflash2_footprint.h>
#include <shelf/runtime/dflash2_config.h>
#include <shelf/runtime/dflash2_spec_decoder.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/loop_gate.h>
#include <shelf/runtime/tp/tensor_parallel.h>
#include <hip/hip_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <type_traits>
#include <memory>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using shelf::bench::ServeCaseOptions;
using shelf::bench::ServeConcurrencyResult;
using shelf::bench::ServeMode;
using shelf::bench::ServeResult;
using shelf::bench::SuiteCaseKind;
using shelf::bench::SuiteCaseOutcome;
using shelf::bench::SuiteCaseSpec;
using shelf::bench::SuiteOptions;
using shelf::bench::SuiteReport;

bool read_spec_text(const std::string& path, std::string& out, std::string& error) {
    std::ifstream file;
    if (path != "-") {
        file.open(path, std::ios::binary);
        if (!file) {
            error = "cannot open spec file: " + path;
            return false;
        }
    }
    std::istream& input = path == "-" ? std::cin : file;
    char buffer[8192];
    out.clear();
    while (input.read(buffer, sizeof(buffer))) out.append(buffer, sizeof(buffer));
    out.append(buffer, static_cast<std::size_t>(input.gcount()));
    if (input.bad() || !input.eof()) {
        error = "failed to read spec: " + path;
        return false;
    }
    return true;
}

bool write_json_output(const std::string& path, const std::string& content, std::string& error) {
    if (path.empty() || path == "-") {
        const std::size_t written = std::fwrite(content.data(), 1, content.size(), stdout);
        if (written != content.size() || std::fflush(stdout) != 0) {
            error = "failed to write JSON report to stdout";
            return false;
        }
        return true;
    }
    shelf::bench::AtomicOutput output;
    FILE* file = output.open(path);
    if (!file || std::fwrite(content.data(), 1, content.size(), file) != content.size() ||
        !output.commit()) {
        error = "failed to write --json-out file: " + path;
        return false;
    }
    return true;
}

bool configure_serve_host_memory() {
    if (std::getenv("HSA_USERPTR_FOR_PAGED_MEM") != nullptr ||
        std::getenv("HSA_SVM_FOR_PAGED_MEM") != nullptr ||
        std::getenv("HSA_USE_SVM") != nullptr) {
        return true;
    }
    return setenv("HSA_USERPTR_FOR_PAGED_MEM", "0", 0) == 0 &&
           setenv("HSA_USE_SVM", "0", 0) == 0;
}

bool probe_hy4_model(const std::string& model_dir, bool& is_hy4, std::string& error) {
    is_hy4 = false;
    const std::string cfg_path = model_dir + "/config.json";
    std::ifstream f(cfg_path, std::ios::binary);
    if (!f) {
        error = "cannot open config.json: " + cfg_path;
        return false;
    }
    try {
        nlohmann::json doc = nlohmann::json::parse(f);
        if (doc.is_object() && doc.contains("model_type") && doc["model_type"].is_string()) {
            is_hy4 = doc["model_type"].get<std::string>() == "hy_v4_flash";
        }
    } catch (const std::exception& e) {
        error = "failed to parse config.json: " + std::string(e.what());
        return false;
    }
    return true;
}

std::size_t safetensors_dir_bytes(const std::string& dir) {
    std::size_t total = 0;
    std::error_code ec;
    const std::filesystem::path root(dir);
    if (!std::filesystem::is_directory(root, ec)) return 0;
    for (const auto& entry : std::filesystem::directory_iterator(root, ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec)) continue;
        const std::string name = entry.path().filename().string();
        constexpr std::size_t kSuffix = 12;
        if (name.size() <= kSuffix ||
            name.compare(name.size() - kSuffix, kSuffix, ".safetensors") != 0) {
            continue;
        }
        const auto sz = entry.file_size(ec);
        if (!ec) total += static_cast<std::size_t>(sz);
    }
    return total;
}

bool read_prompt_file_any(const std::string& path, std::vector<int32_t>& out, std::string& error) {
    out.clear();
    std::ifstream probe(path, std::ios::binary);
    if (!probe) {
        error = "cannot open prompt file: " + path;
        return false;
    }
    char ch = '\0';
    while (probe.get(ch)) {
        if (ch != ' ' && ch != '\t' && ch != '\r' && ch != '\n') break;
    }
    if (probe && (ch == '[' || ch == '{')) {
        probe.clear();
        probe.seekg(0);
        try {
            nlohmann::json doc = nlohmann::json::parse(probe);
            const nlohmann::json* arr = nullptr;
            if (doc.is_array()) {
                arr = &doc;
            } else if (doc.is_object() && doc.contains("input_ids") && doc["input_ids"].is_array()) {
                arr = &doc["input_ids"];
            } else if (doc.is_object() && doc.contains("tokens") && doc["tokens"].is_array()) {
                arr = &doc["tokens"];
            } else if (doc.is_object() && doc.contains("ids") && doc["ids"].is_array()) {
                arr = &doc["ids"];
            }
            if (arr == nullptr || arr->empty() || arr->size() > std::numeric_limits<int>::max()) {
                error = "JSON prompt file has no non-empty token array: " + path;
                return false;
            }
            out.reserve(arr->size());
            for (const auto& v : *arr) {
                if (!v.is_number_integer() || v < 0 || v > std::numeric_limits<int32_t>::max()) {
                    error = "JSON prompt file contains invalid token ID: " + path;
                    return false;
                }
                out.push_back(v.get<int32_t>());
            }
            return true;
        } catch (const std::exception& e) {
            error = "failed to parse JSON prompt file " + path + ": " + e.what();
            return false;
        }
    }
    probe.close();
    out = shelf::io::read_input_ids(path);
    if (out.empty()) {
        error = "no token IDs read from file: " + path;
        return false;
    }
    return true;
}

bool build_lane_prompt(const ServeCaseOptions& sv,
                       const std::vector<int32_t>& loaded_source,
                       uint32_t vocab_size,
                       int lane,
                       std::vector<int32_t>& out,
                       std::string& error) {
    out.clear();
    const uint32_t safe_mod = vocab_size > 256u ? std::min<uint32_t>(vocab_size - 200u, 30000u) : 64u;
    const int target_len = sv.prompt_tokens > 0
        ? sv.prompt_tokens
        : static_cast<int>(loaded_source.size());
    if (target_len <= 0) {
        error = "resolved prompt length must be positive";
        return false;
    }
    out.reserve(static_cast<std::size_t>(target_len));
    if (!loaded_source.empty()) {
        const std::size_t src_len = loaded_source.size();
        const std::size_t base_off = static_cast<std::size_t>(sv.tokens_offset) % src_len;
        const std::size_t lane_off = (sv.unique_prompts && lane > 0 && !sv.tokens_file.empty() &&
                                      sv.prompt_file.empty() && src_len > static_cast<std::size_t>(target_len))
            ? (base_off + static_cast<std::size_t>(lane) * static_cast<std::size_t>(target_len)) % src_len
            : base_off;
        for (int i = 0; i < target_len; ++i) {
            int32_t tok = loaded_source[(lane_off + static_cast<std::size_t>(i)) % src_len];
            if (tok < 0 || static_cast<uint32_t>(tok) >= vocab_size) {
                error = "prompt token ID out of vocab range";
                return false;
            }
            out.push_back(tok);
        }
        if (sv.unique_prompts && lane > 0 &&
            (sv.prompt_file.size() > 0 || src_len <= static_cast<std::size_t>(target_len))) {
            out[0] = static_cast<int32_t>(
                100u + ((static_cast<uint32_t>(out[0]) + static_cast<uint32_t>(lane) * 997u) % safe_mod));
        }
        return true;
    }
    for (int i = 0; i < target_len; ++i) {
        const uint32_t salt = sv.unique_prompts ? static_cast<uint32_t>(lane) * 997u : 0u;
        const uint32_t raw = (static_cast<uint32_t>(i) * 131u + 17u + salt) % safe_mod;
        out.push_back(static_cast<int32_t>(100u + raw));
    }
    return true;
}

double measure_devices_vram_used_gib(const std::vector<int>& devices) {
    double peak = 0.0;
    int prev_dev = 0;
    const bool has_prev = hipGetDevice(&prev_dev) == hipSuccess;
    for (int dev : devices) {
        if (hipSetDevice(dev) != hipSuccess) continue;
        std::size_t free_b = 0;
        std::size_t total_b = 0;
        if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b >= free_b) {
            const double used = static_cast<double>(total_b - free_b) / 1073741824.0;
            if (used > peak) peak = used;
        }
    }
    if (has_prev) (void)hipSetDevice(prev_dev);
    return peak;
}

double compute_median(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const std::size_t mid = values.size() / 2u;
    if ((values.size() & 1u) != 0u) return values[mid];
    return 0.5 * (values[mid - 1u] + values[mid]);
}

bool resolve_case_ngram_enabled(const ServeCaseOptions& sv, int tp, int ep) noexcept {
    if (sv.ngram.has_value()) return *sv.ngram;
    return sv.mode == ServeMode::Mtp && tp == 1 && ep == 1;
}

int resolve_serve_case_prompt_len(const ServeCaseOptions& sv,
                                  const std::vector<int32_t>& source) noexcept {
    if (sv.prompt_tokens > 0) return sv.prompt_tokens;
    if (!source.empty()) return static_cast<int>(source.size());
    return 512;
}

bool populate_dflash_compute_config(const std::string& dflash_dir,
                                    uint32_t dflash_drafts,
                                    uint32_t dflash_max_sessions,
                                    shelf::engine::ComputeConfig& config,
                                    shelf::runtime::DFlash2Config& out_cfg,
                                    std::string& error) {
    auto dflash_res = shelf::runtime::read_dflash2_config(dflash_dir);
    if (!dflash_res.ok()) {
        error = "dflash2 config read failed: " + dflash_res.status().message();
        return false;
    }
    out_cfg = dflash_res.release();
    const char* prefill_env = std::getenv("SHELF_DFLASH2_PREFILL_ROWS");
    if (!shelf::runtime::dflash2_prefill_rows(
            out_cfg, config.tp, prefill_env, config.dflash2_prefill_rows)) {
        error = "invalid SHELF_DFLASH2_PREFILL_ROWS";
        return false;
    }
    if (dflash_drafts > out_cfg.max_draft_tokens()) {
        error = "dflash2_drafts exceeds block_size - 1";
        return false;
    }
    if (config.prefix_cache &&
        config.prefix_cache_strategy == shelf::runtime::PrefixCacheStrategy::Radix &&
        config.max_seq_len > out_cfg.sliding_window) {
        out_cfg.prefix_tail_rows = std::min<std::size_t>(
            config.page_tokens - 1u, config.max_seq_len - out_cfg.sliding_window);
    }
    if (out_cfg.context_ring_bytes() > UINT32_MAX) {
        error = "dflash2 ring exceeds checkpoint size limit";
        return false;
    }
    config.dflash2_model_dir = dflash_dir;
    config.prefix_cache_spec_ring_bytes = static_cast<uint32_t>(out_cfg.context_ring_bytes());
    config.draft_bytes = safetensors_dir_bytes(dflash_dir);
    config.draft_config = out_cfg;
    config.draft_config_ready = true;
    config.dflash2_drafts = dflash_drafts;
    config.dflash2_tree = false;
    config.dflash2_tree_budget = 0;
    config.dflash2_tree_budget_auto = false;
    config.dflash2_tree_extra = 0;
    config.dflash2_max_sessions = dflash_max_sessions;
    config.target_hidden_tap_count = static_cast<uint32_t>(out_cfg.num_target_layer_ids);
    for (std::size_t t = 0; t < out_cfg.num_target_layer_ids; ++t) {
        config.target_hidden_taps[t] = static_cast<uint32_t>(out_cfg.target_layer_ids[t]);
    }
    const uint32_t batch_rows = shelf::runtime::dflash2_batch_max_rows(
        out_cfg.block_size, config.dflash2_drafts, config.dflash2_sessions(),
        config.max_concurrent_requests, config.dflash2_tree_budget, config.hybrid_copy_drafts());
    if (config.max_num_batched_tokens < batch_rows) config.max_num_batched_tokens = batch_rows;
    if (config.max_scheduled_output_rows < batch_rows) config.max_scheduled_output_rows = batch_rows;
    return true;
}

bool run_serve_batch_standard(shelf::engine::ComputeSession& session,
                              shelf::engine::ServeController& serve,
                              const ServeCaseOptions& sv,
                              const std::vector<int32_t>& prompt_source,
                              const std::vector<int>& devices,
                              int concurrency,
                              int64_t& next_req_id,
                              ServeConcurrencyResult& out,
                              std::string& error) {
    using Clock = std::chrono::steady_clock;

    const uint32_t vocab_size = serve.vocab_size();
    struct LaneState {
        int64_t req_id = 0;
        std::vector<int32_t> prompt;
        std::vector<int32_t> generated;
        Clock::time_point submitted_at;
        Clock::time_point first_token_at;
        Clock::time_point done_at;
        bool has_first_token = false;
        bool done = false;
        uint64_t prompt_tokens = 0;
        uint64_t prefill_tokens = 0;
        std::string finish_reason;
    };

    std::vector<LaneState> lanes(static_cast<std::size_t>(concurrency));
    std::unordered_map<int64_t, std::size_t> id_to_lane;
    id_to_lane.reserve(static_cast<std::size_t>(concurrency));
    for (int i = 0; i < concurrency; ++i) {
        auto& lane = lanes[static_cast<std::size_t>(i)];
        lane.req_id = next_req_id++;
        if (!build_lane_prompt(sv, prompt_source, vocab_size, i, lane.prompt, error)) {
            return false;
        }
        lane.prompt_tokens = lane.prompt.size();
        id_to_lane[lane.req_id] = static_cast<std::size_t>(i);
    }

    if (session.prefix_cache_active()) {
        const shelf::Status ev = session.evict_hot_prefix_cache();
        if (!ev.ok()) {
            error = "prefix cache reset failed: " + ev.message();
            return false;
        }
    }
    const shelf::Status pre_sync = session.sync_all_ranks();
    if (!pre_sync.ok()) {
        error = "pre-run sync failed: " + pre_sync.message();
        return false;
    }

    const double vram_before = measure_devices_vram_used_gib(devices);
    const shelf::engine::ServeSpecStats spec_before = serve.spec_stats();
    const auto batch_start = Clock::now();

    std::size_t done_count = 0;
    auto process_events = [&](const std::vector<shelf::engine::ServeEvent>& events) -> bool {
        const auto now = Clock::now();
        for (const auto& ev : events) {
            if (ev.kind == shelf::engine::ServeEvent::Kind::Error) {
                error = "serve error (req " + std::to_string(ev.request_id) + "): " + ev.message;
                return false;
            }
            auto it = id_to_lane.find(ev.request_id);
            if (it == id_to_lane.end()) continue;
            LaneState& lane = lanes[it->second];
            if (ev.kind == shelf::engine::ServeEvent::Kind::Token) {
                if (!lane.has_first_token) {
                    lane.has_first_token = true;
                    lane.first_token_at = now;
                }
            } else if (ev.kind == shelf::engine::ServeEvent::Kind::Done) {
                if (!lane.has_first_token) {
                    lane.has_first_token = true;
                    lane.first_token_at = now;
                }
                lane.done_at = now;
                lane.generated = ev.generated_ids;
                lane.finish_reason = ev.finish_reason;
                lane.prefill_tokens = ev.prefill_tokens;
                if (!lane.done) {
                    lane.done = true;
                    ++done_count;
                }
            }
        }
        return true;
    };

    std::size_t next_admit = 0;

    auto admit_one = [&](std::size_t idx) -> bool {
        LaneState& lane = lanes[idx];
        shelf::engine::ServeRequestSpec req;
        req.request_id = lane.req_id;
        req.input_ids = lane.prompt;
        req.max_new_tokens = static_cast<uint32_t>(sv.max_new_tokens);
        req.ignore_eos = sv.ignore_eos;
        req.sampling.temperature = sv.temperature;
        req.sampling.top_p = sv.top_p;
        req.sampling.top_k = static_cast<uint32_t>(sv.top_k);
        req.sampling.seed = sv.seed;
        lane.submitted_at = Clock::now();
        shelf::engine::ServePrefillHooks hooks;
        std::vector<shelf::engine::ServeEvent> events;
        auto res = serve.admit(req, hooks, events);
        if (!res.ok()) {
            error = "serve admit failed: " + res.status().message();
            return false;
        }
        if (!res.value().accepted) {
            error = "serve admit rejected: " + res.value().message;
            return false;
        }
        return process_events(events);
    };

    while (next_admit < lanes.size() || done_count < lanes.size()) {
        while (next_admit < lanes.size()) {
            if (!admit_one(next_admit++)) {
                std::vector<shelf::engine::ServeEvent> cancel_ev;
                serve.cancel_all_inflight(cancel_ev);
                return false;
            }
        }
        if ((serve.mtp_enabled() && serve.has_mtp_active()) || serve.has_inflight()) {
            std::vector<shelf::engine::ServeEvent> events;
            serve.step(events);
            if (!process_events(events)) {
                std::vector<shelf::engine::ServeEvent> cancel_ev;
                serve.cancel_all_inflight(cancel_ev);
                return false;
            }
        } else if (next_admit >= lanes.size()) {
            break;
        }
    }

    const auto batch_end = Clock::now();
    const double vram_peak = std::max(vram_before, measure_devices_vram_used_gib(devices));
    const shelf::engine::ServeSpecStats spec_after = serve.spec_stats();

    if (session.prefix_cache_active()) {
        const shelf::Status ev = session.evict_hot_prefix_cache();
        if (!ev.ok()) {
            error = "post-run prefix cache evict failed: " + ev.message();
            return false;
        }
    }
    const shelf::Status post_sync = session.sync_all_ranks();
    if (!post_sync.ok()) {
        error = "post-run sync failed: " + post_sync.message();
        return false;
    }
    const shelf::engine::PoolUsage usage_after = session.pool_usage();
    if (usage_after.kv_used_pages || usage_after.sequence_used_slots || usage_after.gdn_used_slots) {
        error = "serve run retained KV pages or request slots";
        return false;
    }
    if (auto* tp = session.tp_coordinator()) {
        for (int r = 1; r < tp->tp_size(); ++r) {
            auto& rank = tp->rank(r);
            if (rank.kv_pool().num_used_pages() || rank.gdn_pool().num_used_slots() ||
                rank.local().sequence_pool().num_used_slots()) {
                error = "serve run retained KV pages or request slots on rank " + std::to_string(r);
                return false;
            }
        }
    }
    const double vram_after = measure_devices_vram_used_gib(devices);

    if (done_count != lanes.size()) {
        error = "serve batch finished with incomplete requests";
        return false;
    }

    out = ServeConcurrencyResult{};
    out.concurrency = concurrency;
    out.skipped = false;
    out.requests = concurrency;
    out.wall_ms = std::chrono::duration<double, std::milli>(batch_end - batch_start).count();
    out.vram_peak_gib = vram_peak;
    out.vram_after_gib = vram_after;
    out.kv_used_pages_after = usage_after.kv_used_pages;
    out.arena_used_bytes = usage_after.arena_used_bytes;

    std::vector<double> ttfts;
    ttfts.reserve(lanes.size());
    double user_decode_sum = 0.0;
    uint64_t total_decode_tokens = 0;
    uint64_t total_prefill_tokens = 0;
    Clock::time_point min_first_tok = lanes[0].first_token_at;
    Clock::time_point max_done = lanes[0].done_at;
    std::vector<std::vector<int32_t>> all_gen_ids;
    all_gen_ids.reserve(lanes.size());
    out.generated_token_counts.reserve(lanes.size());

    for (const auto& lane : lanes) {
        const double ttft_ms =
            std::chrono::duration<double, std::milli>(lane.first_token_at - batch_start).count();
        const double decode_ms =
            std::chrono::duration<double, std::milli>(lane.done_at - lane.first_token_at).count();
        ttfts.push_back(ttft_ms);
        if (lane.first_token_at < min_first_tok) min_first_tok = lane.first_token_at;
        if (lane.done_at > max_done) max_done = lane.done_at;
        const uint64_t gen_n = lane.generated.size();
        const uint64_t dec_n = gen_n > 1u ? gen_n - 1u : 0u;
        out.prompt_tokens_total += lane.prompt_tokens;
        out.generated_tokens_total += gen_n;
        total_decode_tokens += dec_n;
        total_prefill_tokens += lane.prefill_tokens != 0u ? lane.prefill_tokens : lane.prompt_tokens;
        if (lane.finish_reason == "stop" &&
            gen_n < static_cast<uint64_t>(sv.max_new_tokens)) {
            ++out.early_eos_count;
        }
        if (dec_n > 0u && decode_ms > 0.0) {
            user_decode_sum += static_cast<double>(dec_n) * 1000.0 / decode_ms;
        }
        out.generated_token_counts.push_back(static_cast<uint32_t>(gen_n));
        all_gen_ids.push_back(lane.generated);
    }

    out.ttft_p50_ms = compute_median(ttfts);
    out.ttft_max_ms = *std::max_element(ttfts.begin(), ttfts.end());
    out.prefill_tok_s = out.ttft_max_ms > 0.0
        ? static_cast<double>(total_prefill_tokens) * 1000.0 / out.ttft_max_ms
        : 0.0;
    const double active_decode_ms =
        std::chrono::duration<double, std::milli>(max_done - min_first_tok).count();
    out.decode_tok_s_total = (total_decode_tokens > 0u && active_decode_ms > 0.0)
        ? static_cast<double>(total_decode_tokens) * 1000.0 / active_decode_ms
        : 0.0;
    out.decode_tok_s_per_user = !lanes.empty()
        ? user_decode_sum / static_cast<double>(lanes.size())
        : 0.0;

    if (sv.mode == ServeMode::Mtp || sv.mode == ServeMode::DFlash2) {
        out.has_spec_stats = true;
        out.spec_rounds = spec_after.rounds - spec_before.rounds;
        out.spec_lane_rounds = spec_after.lane_rounds - spec_before.lane_rounds;
        out.proposed_drafts = spec_after.proposed_drafts - spec_before.proposed_drafts;
        out.accepted_drafts = spec_after.accepted_drafts - spec_before.accepted_drafts;
        out.accept_rate = out.proposed_drafts > 0u
            ? static_cast<double>(out.accepted_drafts) / static_cast<double>(out.proposed_drafts)
            : 0.0;
        out.mean_accepted = out.spec_lane_rounds > 0u
            ? static_cast<double>(out.accepted_drafts) / static_cast<double>(out.spec_lane_rounds)
            : 0.0;
    }

    out.output_token_ids_sha256 = shelf::bench::hash_token_ids_sha256(all_gen_ids);
    out.lane0_output_token_ids_sha256 =
        shelf::bench::hash_token_ids_sha256({all_gen_ids.front()});
    if (all_gen_ids.front().size() <= 2048u) {
        out.lane0_generated_ids = all_gen_ids.front();
    }
    return true;
}

bool run_serve_case_standard(shelf::engine::ComputeSession& session,
                             shelf::engine::ServeController& serve,
                             const ServeCaseOptions& sv,
                             const std::vector<int>& devices,
                             int tp,
                             int ep,
                             FILE* log_out,
                             ServeResult& result_out,
                             std::string& error) {
    std::vector<int32_t> prompt_source;
    if (!sv.prompt_file.empty()) {
        if (!read_prompt_file_any(sv.prompt_file, prompt_source, error)) return false;
    } else if (!sv.tokens_file.empty()) {
        prompt_source = shelf::io::read_input_ids(sv.tokens_file);
        if (prompt_source.empty()) {
            error = "cannot read tokens_file: " + sv.tokens_file;
            return false;
        }
    }

    result_out = ServeResult{};
    result_out.mode = sv.mode;
    result_out.kv_cache_dtype = sv.kv_cache_dtype;
    result_out.prompt_tokens = resolve_serve_case_prompt_len(sv, prompt_source);
    result_out.max_new_tokens = sv.max_new_tokens;
    result_out.prefix_cache = sv.prefix_cache;
    result_out.ignore_eos = sv.ignore_eos;
    result_out.min_tok_s_per_user = sv.min_tok_s_per_user;
    result_out.mtp_drafts = sv.mtp_drafts != 0 ? sv.mtp_drafts
        : static_cast<int>(session.config().mtp_drafts);
    result_out.ngram = resolve_case_ngram_enabled(sv, tp, ep);
    result_out.dflash2_drafts = sv.dflash2_drafts;
    result_out.dflash2_adaptive = sv.dflash2_adaptive;
    result_out.spec_verify_budget = sv.spec_verify_budget;
    result_out.spec_budget_policy = sv.spec_budget_policy;

    int64_t next_req_id = 1;
    for (int w = 0; w < sv.warmup; ++w) {
        ServeConcurrencyResult dummy;
        if (!run_serve_batch_standard(session, serve, sv, prompt_source, devices,
                                      sv.concurrencies.front(), next_req_id, dummy, error)) {
            return false;
        }
    }

    int stop_above = 0;
    for (int conc : sv.concurrencies) {
        if (stop_above > 0 && conc > stop_above) {
            ServeConcurrencyResult skipped;
            skipped.concurrency = conc;
            skipped.skipped = true;
            skipped.skip_reason = "below_min_tok_s_per_user";
            result_out.runs.push_back(std::move(skipped));
            std::fprintf(log_out, "[serve] mode=%s c=%d skipped=1 reason=below_min_tok_s_per_user\n",
                         shelf::bench::serve_mode_name(sv.mode), conc);
            continue;
        }
        std::vector<ServeConcurrencyResult> samples;
        samples.reserve(static_cast<std::size_t>(sv.repeats));
        for (int rep = 0; rep < sv.repeats; ++rep) {
            ServeConcurrencyResult sample;
            if (!run_serve_batch_standard(session, serve, sv, prompt_source, devices,
                                          conc, next_req_id, sample, error)) {
                return false;
            }
            samples.push_back(std::move(sample));
        }
        std::vector<std::size_t> order(samples.size());
        std::iota(order.begin(), order.end(), 0u);
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return samples[a].decode_tok_s_per_user < samples[b].decode_tok_s_per_user;
        });
        ServeConcurrencyResult chosen = std::move(samples[order[order.size() / 2u]]);
        std::fprintf(log_out,
                     "[serve] mode=%s c=%d prompt=%d gen=%d decode_total=%.2f tok/s "
                     "decode_user=%.2f tok/s prefill=%.1f tok/s ttft_p50=%.1f ms "
                     "vram_peak=%.2f GiB accept=%.3f mean_acc=%.2f sha256=%.16s\n",
                     shelf::bench::serve_mode_name(sv.mode), conc,
                     result_out.prompt_tokens, sv.max_new_tokens,
                     chosen.decode_tok_s_total, chosen.decode_tok_s_per_user,
                     chosen.prefill_tok_s, chosen.ttft_p50_ms, chosen.vram_peak_gib,
                     chosen.accept_rate, chosen.mean_accepted,
                     chosen.output_token_ids_sha256.c_str());
        if (shelf::bench::should_skip_concurrency(
                chosen.decode_tok_s_per_user, sv.min_tok_s_per_user)) {
            stop_above = conc;
        }
        result_out.runs.push_back(std::move(chosen));
    }
    return true;
}

bool build_single_gpu_serve_compute_config(const SuiteOptions& opts,
                                           const ServeCaseOptions& sv,
                                           int resolved_prompt_len,
                                           shelf::engine::ComputeConfig& config,
                                           shelf::runtime::DFlash2Config& dflash_cfg,
                                           std::string& error) {
    int max_c = opts.max_concurrent_requests;
    for (int c : sv.concurrencies) {
        if (c > max_c) max_c = c;
    }
    if (max_c < 1) max_c = 1;
    if (int64_t{16} + resolved_prompt_len + sv.max_new_tokens > std::numeric_limits<int>::max()) {
        error = "serve sequence length exceeds the position range";
        return false;
    }
    const int min_seq = resolved_prompt_len + sv.max_new_tokens + 16;
    const int eff_seq = std::max(sv.max_seq_len, min_seq);

    shelf::models::ModelRuntimeRequest requested;
    requested.model_dir = opts.model_dir;
    requested.rope_factor = sv.rope_factor;
    requested.max_seq_len = static_cast<uint32_t>(eff_seq);
    requested.tensor_parallel = 1u;
    requested.expert_parallel = 1u;
    requested.pipeline_parallel = 1u;
    requested.mtp = sv.mode == ServeMode::Mtp;
    requested.mtp_drafts = static_cast<uint32_t>(sv.mtp_drafts);
    requested.dflash2 = sv.mode == ServeMode::DFlash2;
    requested.dflash2_drafts = static_cast<uint32_t>(sv.dflash2_drafts);
    auto resolved_res = shelf::models::resolve_model_options(requested);
    if (!resolved_res.ok()) {
        error = resolved_res.status().message();
        return false;
    }
    const shelf::models::ResolvedModelOptions resolved = resolved_res.release();

    config = shelf::engine::ComputeConfig{};
    config.model_dir = opts.model_dir;
    config.requested = requested;
    config.resolved = resolved;
    config.resolved_ready = true;
    config.devices = opts.devices;
    config.tp = 1u;
    config.expert_parallel = 1u;
    config.backbone_tp = 0u;
    config.pipeline_parallel = 1u;
    config.mtp = sv.mode == ServeMode::Mtp;
    config.mtp_dir = opts.mtp_dir;
    config.mtp_serve = true;
    config.sampled_ids_only = true;
    config.require_exact_logits = false;
    config.mtp_drafts = resolved.mtp_drafts;
    config.mtp_drafts_explicit = requested.mtp_drafts != 0u;
    config.mtp_window = static_cast<uint32_t>(sv.mtp_window);
    config.mtp_sink = static_cast<uint32_t>(sv.mtp_sink);
    config.spec_verify_budget = static_cast<uint32_t>(sv.spec_verify_budget);
    config.spec_budget_policy = sv.spec_budget_policy;
    config.ngram.enabled = resolve_case_ngram_enabled(sv, 1, 1);
    config.ngram.num_drafts = static_cast<uint32_t>(sv.ngram_drafts);
    config.ngram.min_match = static_cast<uint32_t>(sv.ngram_min_match);
    config.ngram.max_match = static_cast<uint32_t>(sv.ngram_max_match);
    config.ngram.stats = false;
    config.max_seq_len = static_cast<uint32_t>(eff_seq);
    config.max_concurrent_requests = static_cast<uint32_t>(max_c);
    config.prefill_decode_interval = static_cast<uint32_t>(sv.prefill_decode_interval);
    config.arena_mode = opts.arena_auto ? shelf::engine::ArenaBudgetMode::Auto
                                        : shelf::engine::ArenaBudgetMode::Fixed;
    config.page_tokens = static_cast<uint32_t>(sv.page_tokens);
    config.decode_backend = opts.decode_backend;
    config.prefix_cache = sv.prefix_cache;
    config.working_set_reserve_bytes = 0u;
    config.loop_adapter = opts.loop_adapter;
    config.loop_depth = static_cast<uint32_t>(opts.loop_depth);
    shelf::runtime::LoopGateMode gate = shelf::runtime::LoopGateMode::Think;
    (void)shelf::runtime::parse_loop_gate_mode(opts.loop_gate, gate);
    config.loop_gate = gate;
    config.loop_cd_alpha = static_cast<float>(opts.loop_cd_alpha);
    if (resolved.has_rope_profile) config.rope_profile = resolved.rope_profile;

    shelf::kernel::KVCacheDType kv_dtype = shelf::kernel::KVCacheDType::BF16;
    shelf::kernel::RotG4KVCacheFormat rotg4{};
    if (!shelf::bench::parse_kv_cache_dtype(sv.kv_cache_dtype, kv_dtype, rotg4)) {
        error = "invalid kv_cache_dtype: " + sv.kv_cache_dtype;
        return false;
    }
    config.kv_cache_dtype = kv_dtype;
    config.rotg4_kv_format = rotg4;
    config.kv_vram_tokens = opts.kv_vram_tokens;
    config.kv_vram_sink_tokens = opts.kv_vram_sink_tokens;
    config.kv_l2_cache = opts.kv_l2_cache;

    config.max_num_batched_tokens = static_cast<uint32_t>(sv.max_num_batched_tokens);
    if (sv.prefill_chunk > 0 &&
        config.max_num_batched_tokens > static_cast<uint32_t>(sv.prefill_chunk)) {
        config.max_num_batched_tokens = static_cast<uint32_t>(sv.prefill_chunk);
    }
    if (config.max_num_batched_tokens < config.max_concurrent_requests) {
        config.max_num_batched_tokens = config.max_concurrent_requests;
    }
    if (config.mtp) {
        const uint32_t verify_rows = config.mtp_drafts + 1u;
        const uint32_t batch_rows = std::max(config.max_concurrent_requests * verify_rows,
                                             config.mtp_verify_extra_drafts() + 1u);
        if (config.max_num_batched_tokens < batch_rows) config.max_num_batched_tokens = batch_rows;
        config.max_scheduled_output_rows = batch_rows;
    } else if (config.ngram.enabled && sv.mode != ServeMode::DFlash2) {
        const uint32_t batch_rows = std::max(config.max_concurrent_requests,
            shelf::runtime::standalone_ngram_max_rows(
                config.max_concurrent_requests, static_cast<uint32_t>(sv.ngram_drafts)));
        if (config.max_num_batched_tokens < batch_rows) config.max_num_batched_tokens = batch_rows;
        config.max_scheduled_output_rows = batch_rows;
    }
    if (sv.mode == ServeMode::DFlash2) {
        if (!populate_dflash_compute_config(
                sv.dflash2_model_dir, resolved.dflash2_drafts,
                static_cast<uint32_t>(sv.dflash2_max_sessions),
                config, dflash_cfg, error)) {
            return false;
        }
    }
    return true;
}

int run_single_gpu_standard_suite(const SuiteOptions& opts,
                                  FILE* case_log_out,
                                  SuiteReport& report,
                                  std::string& error) {
    const int device = opts.devices[0];
    hipError_t hip_err = hipSetDevice(device);
    if (hip_err != hipSuccess) {
        error = std::string("hipSetDevice failed: ") + hipGetErrorString(hip_err);
        return 1;
    }
    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count == 0) {
        error = "no GPU available";
        return 1;
    }
    if (device >= dev_count) {
        error = "device " + std::to_string(device) + " out of range (visible devices: " +
                std::to_string(dev_count) + ")";
        return 1;
    }

    std::size_t arena_bytes = 0;
    if (opts.arena_auto) {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        hip_err = hipMemGetInfo(&free_bytes, &total_bytes);
        if (hip_err != hipSuccess) {
            error = std::string("hipMemGetInfo failed: ") + hipGetErrorString(hip_err);
            return 1;
        }
        auto cap = shelf::gpu::compute_auto_arena_capacity(free_bytes);
        if (!cap.ok()) {
            error = cap.status().message();
            return 1;
        }
        arena_bytes = cap.value();
        std::fprintf(stderr, "suite arena auto: free=%zu capacity=%zu\n",
                     free_bytes, arena_bytes);
    } else {
        arena_bytes = static_cast<std::size_t>(opts.arena_gib * 1024.0 * 1024.0 * 1024.0);
    }

    hipStream_t stream = nullptr;
    hip_err = hipStreamCreate(&stream);
    if (hip_err != hipSuccess) {
        error = std::string("hipStreamCreate failed: ") + hipGetErrorString(hip_err);
        return 1;
    }

    std::unique_ptr<std::remove_pointer_t<hipStream_t>, decltype(&hipStreamDestroy)>
        stream_owner(stream, hipStreamDestroy);
    auto arena_result = shelf::gpu::GpuArena::create(device, arena_bytes);
    if (!arena_result.ok()) {
        error = "GpuArena::create failed: " + arena_result.status().message();
        return 1;
    }
    auto arena = std::make_unique<shelf::gpu::GpuArena>(arena_result.release());

    bool need_mtp_weights = opts.mtp;
    for (const auto& c : opts.cases) {
        if (c.kind == SuiteCaseKind::Serve && c.serve.mode == ServeMode::Mtp) {
            need_mtp_weights = true;
        }
    }

    const auto load_start = std::chrono::steady_clock::now();
    auto model_result = shelf::models::LoadedModel::load(
        opts.model_dir, *arena, stream, false, need_mtp_weights, opts.mtp_dir);
    if (!model_result.ok()) {
        error = "model load failed: " + model_result.status().message();
        (void)arena->shutdown();
        return 1;
    }
    auto loaded_model = std::make_unique<shelf::models::LoadedModel>(model_result.release());

    if (!opts.loop_adapter.empty()) {
        int max_loop_depth = opts.loop_depth;
        for (const auto& c : opts.cases) {
            if (c.kind == SuiteCaseKind::Tg && c.tg.loop_depth > max_loop_depth) {
                max_loop_depth = c.tg.loop_depth;
            }
        }
        const shelf::Status loop_st = loaded_model->load_looped_adapter(
            opts.loop_adapter, opts.model_dir, static_cast<uint32_t>(max_loop_depth),
            *arena, stream);
        if (!loop_st.ok()) {
            error = "load_looped_adapter failed: " + loop_st.message();
            loaded_model.reset();
            (void)arena->shutdown();
            return 1;
        }
    }

    hip_err = hipStreamSynchronize(stream);
    if (hip_err != hipSuccess) {
        error = std::string("weight sync failed: ") + hipGetErrorString(hip_err);
        loaded_model.reset();
        (void)arena->shutdown();
        return 1;
    }
    const auto load_end = std::chrono::steady_clock::now();

    const std::size_t weight_mark = arena->used();
    const std::size_t case_headroom =
        arena->capacity() > weight_mark ? arena->capacity() - weight_mark : 0u;

    report.model_loads = 1;
    report.model_load_ms =
        std::chrono::duration<double, std::milli>(load_end - load_start).count();
    report.weight_arena_used_bytes = weight_mark;
    report.weight_arena_committed_bytes = arena->committed();

    std::fprintf(stderr,
                 "[suite] model loaded in %.1f ms (loads=1 weight_used=%zu arena_capacity=%zu headroom=%zu cases=%zu)\n",
                 report.model_load_ms, weight_mark, arena->capacity(),
                 case_headroom, opts.cases.size());

    int final_rc = 0;
    for (std::size_t i = 0; i < opts.cases.size(); ++i) {
        const auto& spec = opts.cases[i];

        std::fprintf(stderr, "[suite] case %zu/%zu name=%s kind=%s headroom=%zu\n",
                     i + 1u, opts.cases.size(), spec.name.c_str(),
                     shelf::bench::suite_case_kind_name(spec.kind), case_headroom);

        ::shelf::runtime::perf_stats_reset();
        const auto case_start = std::chrono::steady_clock::now();

        SuiteCaseOutcome outcome;
        outcome.index = i;
        outcome.name = spec.name;
        outcome.kind = spec.kind;
        outcome.case_arena_capacity_bytes = case_headroom;

        int case_rc = 0;
        switch (spec.kind) {
            case SuiteCaseKind::Pp:
                case_rc = shelf::bench::run_pp_loaded(
                    spec.pp, *loaded_model, *arena, stream, case_log_out, &outcome.pp);
                break;
            case SuiteCaseKind::Tg:
                case_rc = shelf::bench::run_tg_loaded(
                    spec.tg, *loaded_model, *arena, stream, case_log_out, &outcome.tg);
                break;
            case SuiteCaseKind::Batch:
                case_rc = shelf::bench::run_batch_loaded(
                    spec.batch, *loaded_model, *arena, stream, case_log_out, &outcome.batch);
                break;
            case SuiteCaseKind::Quality:
                case_rc = shelf::bench::run_quality_loaded(
                    spec.quality, *loaded_model, *arena, stream, case_log_out, &outcome.quality);
                break;
            case SuiteCaseKind::Serve: {
                int resolved_prompt_len = spec.serve.prompt_tokens;
                if (resolved_prompt_len == 0 && !spec.serve.prompt_file.empty()) {
                    std::vector<int32_t> tmp_ids;
                    if (!read_prompt_file_any(spec.serve.prompt_file, tmp_ids, error)) {
                        std::fprintf(stderr, "%s\n", error.c_str());
                        case_rc = 1;
                        break;
                    }
                    resolved_prompt_len = static_cast<int>(tmp_ids.size());
                }
                shelf::engine::ComputeConfig cfg;
                shelf::runtime::DFlash2Config dflash_cfg;
                if (!build_single_gpu_serve_compute_config(
                        opts, spec.serve, resolved_prompt_len, cfg, dflash_cfg, error)) {
                    std::fprintf(stderr, "%s\n", error.c_str());
                    case_rc = 1;
                    break;
                }
                auto sess_res = shelf::engine::ComputeSession::create_borrowed(
                    cfg, *loaded_model, *arena, stream);
                if (!sess_res.ok()) {
                    std::fprintf(stderr, "borrowed session create failed: %s\n",
                                 sess_res.status().message().c_str());
                    case_rc = 1;
                    break;
                }
                auto session = sess_res.release();
                shelf::engine::ServeConfig scfg;
                scfg.dflash_enabled = spec.serve.mode == ServeMode::DFlash2;
                scfg.dflash_adaptive = spec.serve.dflash2_adaptive;
                scfg.dflash_config = dflash_cfg;
                scfg.dflash_model_dir = spec.serve.dflash2_model_dir;
                scfg.dflash_drafts = session->config().dflash2_drafts;
                scfg.mtp_enabled = spec.serve.mode == ServeMode::Mtp;
                scfg.mtp_drafts = static_cast<uint32_t>(spec.serve.mtp_drafts);
                scfg.spec_verify_budget = static_cast<uint32_t>(spec.serve.spec_verify_budget);
                scfg.spec_budget_policy = spec.serve.spec_budget_policy;
                auto ctrl_res = shelf::engine::ServeController::create(*session, scfg);
                if (!ctrl_res.ok()) {
                    std::fprintf(stderr, "serve controller create failed: %s\n",
                                 ctrl_res.status().message().c_str());
                    const auto cleanup = session->shutdown();
                    if (!cleanup.ok()) std::fprintf(stderr, "%s\n", cleanup.message().c_str());
                    case_rc = 1;
                    break;
                }
                auto serve = ctrl_res.release();
                std::string case_err;
                if (!run_serve_case_standard(*session, *serve, spec.serve, opts.devices,
                                             opts.tp, opts.ep, case_log_out,
                                             outcome.serve, case_err)) {
                    std::fprintf(stderr, "%s\n", case_err.c_str());
                    case_rc = 1;
                }
                serve.reset();
                const shelf::Status shut_st = session->shutdown();
                session.reset();
                if (!shut_st.ok() && case_rc == 0) {
                    std::fprintf(stderr, "session shutdown failed: %s\n",
                                 shut_st.message().c_str());
                    case_rc = 1;
                }
                break;
            }
        }

        if (case_rc != 0) {
            std::fprintf(stderr, "[suite] case %zu (%s) failed with exit code %d\n",
                         i + 1u, spec.name.c_str(), case_rc);
            final_rc = case_rc;
            break;
        }
        const shelf::Status rewind_st = arena->rewind(weight_mark, stream);
        ::shelf::runtime::perf_stats_reset();

        const auto case_end = std::chrono::steady_clock::now();
        outcome.case_wall_ms =
            std::chrono::duration<double, std::milli>(case_end - case_start).count();
        outcome.ok = rewind_st.ok();
        report.cases.push_back(std::move(outcome));

        if (!rewind_st.ok()) {
            std::fprintf(stderr, "[suite] case %zu (%s) arena rewind failed: %s\n",
                         i + 1u, spec.name.c_str(), rewind_st.message().c_str());
            final_rc = 1;
            break;
        }
    }

    if (final_rc != 0) {
        const hipError_t sync_err = hipDeviceSynchronize();
        if (sync_err != hipSuccess) {
            std::fprintf(stderr, "final sync failed: %s\n", hipGetErrorString(sync_err));
        }
    }
    loaded_model.reset();
    const shelf::Status arena_shut = arena->shutdown();
    arena.reset();
    const hipError_t destroy_err = hipStreamDestroy(stream_owner.release());

    if (final_rc != 0) return final_rc;
    if (!arena_shut.ok()) {
        error = "arena shutdown failed: " + arena_shut.message();
        return 1;
    }
    if (destroy_err != hipSuccess) {
        error = std::string("hipStreamDestroy failed: ") + hipGetErrorString(destroy_err);
        return 1;
    }
    return 0;
}

int run_multi_gpu_standard_suite(const SuiteOptions& opts,
                                 FILE* case_log_out,
                                 SuiteReport& report,
                                 std::string& error) {
    bool any_mtp = opts.mtp;
    bool any_dflash2 = !opts.dflash2_model_dir.empty();
    bool any_quality = false;
    bool any_prefix_cache = false;
    std::string dflash2_dir = opts.dflash2_model_dir;
    int max_mtp_drafts = opts.mtp_drafts;
    int mtp_window = opts.mtp_window;
    int mtp_sink = opts.mtp_sink;
    int max_dflash2_drafts = opts.dflash2_drafts;
    int max_dflash2_sessions = opts.dflash2_max_sessions;
    int64_t max_seq_len = opts.max_seq_len;
    int max_concurrent = std::max(1, opts.max_concurrent_requests);
    int max_batched_tokens = opts.max_num_batched_tokens;
    uint32_t ngram_rows = 0;
    std::string kv_dtype_str = opts.kv_cache_dtype;
    int page_tokens = opts.page_tokens;
    std::string rope_factor = opts.rope_factor;

    for (const auto& c : opts.cases) {
        switch (c.kind) {
            case SuiteCaseKind::Pp:
                kv_dtype_str = c.pp.kv_cache_dtype;
                page_tokens = c.pp.page_tokens;
                rope_factor = c.pp.rope_factor;
                max_seq_len = std::max(max_seq_len, int64_t{16} + c.pp.prompt_tokens);
                if (c.pp.prefill_chunk > 0) {
                    max_batched_tokens = std::max(max_batched_tokens, c.pp.prefill_chunk);
                } else {
                    max_batched_tokens = std::max(max_batched_tokens, std::min(c.pp.prompt_tokens, 8192));
                }
                break;
            case SuiteCaseKind::Tg:
                kv_dtype_str = c.tg.kv_cache_dtype;
                page_tokens = c.tg.page_tokens;
                rope_factor = c.tg.rope_factor;
                max_seq_len = std::max(max_seq_len, int64_t{16} + c.tg.context + c.tg.warmup + c.tg.tokens);
                max_batched_tokens = std::max({max_batched_tokens, c.tg.prefill_chunk,
                    static_cast<int>(std::min<int64_t>(8192, int64_t{16} + c.tg.warmup + c.tg.tokens))});
                break;
            case SuiteCaseKind::Batch:
                kv_dtype_str = c.batch.kv_cache_dtype;
                page_tokens = c.batch.page_tokens;
                rope_factor = c.batch.rope_factor;
                max_seq_len = std::max(
                    max_seq_len, int64_t{16} + c.batch.prefix_tokens + c.batch.suffix_tokens + c.batch.max_new_tokens);
                max_concurrent = std::max(max_concurrent, std::max(1, c.batch.requests));
                max_batched_tokens = std::max(max_batched_tokens, c.batch.max_sched_tokens > 0
                    ? c.batch.max_sched_tokens : c.batch.prefix_tokens);
                break;
            case SuiteCaseKind::Quality:
                any_quality = true;
                kv_dtype_str = c.quality.kv_cache_dtype;
                page_tokens = c.quality.page_tokens;
                rope_factor = c.quality.rope_factor;
                max_seq_len = std::max(
                    max_seq_len, int64_t{16} + std::max(c.quality.context, c.quality.score_start) +
                    (c.quality.positions > 0 ? std::min(c.quality.positions, 2048) : 2048));
                max_concurrent = std::max(max_concurrent, c.quality.batch_size);
                max_batched_tokens = std::max(max_batched_tokens, c.quality.prefill_chunk);
                break;
            case SuiteCaseKind::Serve: {
                kv_dtype_str = c.serve.kv_cache_dtype;
                page_tokens = c.serve.page_tokens;
                rope_factor = c.serve.rope_factor;
                if (c.serve.prefix_cache) any_prefix_cache = true;
                int plen = c.serve.prompt_tokens;
                if (plen == 0 && !c.serve.prompt_file.empty()) {
                    std::vector<int32_t> tmp;
                    if (!read_prompt_file_any(c.serve.prompt_file, tmp, error)) return 1;
                    plen = static_cast<int>(tmp.size());
                }
                max_seq_len = std::max(
                    max_seq_len, std::max<int64_t>(c.serve.max_seq_len, int64_t{16} + plen + c.serve.max_new_tokens));
                for (int conc : c.serve.concurrencies) {
                    max_concurrent = std::max(max_concurrent, conc);
                }
                int case_bt = c.serve.max_num_batched_tokens;
                if (c.serve.prefill_chunk > 0 && case_bt > c.serve.prefill_chunk) {
                    case_bt = c.serve.prefill_chunk;
                }
                max_batched_tokens = std::max(max_batched_tokens, case_bt);
                if (c.serve.mode == ServeMode::Ar &&
                    resolve_case_ngram_enabled(c.serve, opts.tp, opts.ep)) {
                    const auto lanes = *std::max_element(c.serve.concurrencies.begin(),
                                                         c.serve.concurrencies.end());
                    ngram_rows = std::max(ngram_rows, shelf::runtime::standalone_ngram_max_rows(
                        lanes, c.serve.ngram_drafts));
                }
                if (c.serve.mode == ServeMode::Mtp) {
                    any_mtp = true;
                    if (c.serve.mtp_drafts > max_mtp_drafts) max_mtp_drafts = c.serve.mtp_drafts;
                    mtp_window = std::max(mtp_window, c.serve.mtp_window);
                    mtp_sink = std::max(mtp_sink, c.serve.mtp_sink);
                } else if (c.serve.mode == ServeMode::DFlash2) {
                    any_dflash2 = true;
                    if (!dflash2_dir.empty() && dflash2_dir != c.serve.dflash2_model_dir) {
                        error = "parallel suite requires one DFlash2 checkpoint per suite";
                        return 2;
                    }
                    dflash2_dir = c.serve.dflash2_model_dir;
                    if (c.serve.dflash2_drafts > max_dflash2_drafts) {
                        max_dflash2_drafts = c.serve.dflash2_drafts;
                    }
                    if (c.serve.dflash2_max_sessions > max_dflash2_sessions) {
                        max_dflash2_sessions = c.serve.dflash2_max_sessions;
                    }
                }
                break;
            }
        }
    }
    if (max_seq_len > std::numeric_limits<int>::max()) {
        error = "suite sequence length exceeds the position range";
        return 2;
    }
    if (max_seq_len < 64) max_seq_len = 512;

    shelf::models::ModelRuntimeRequest requested;
    requested.model_dir = opts.model_dir;
    requested.rope_factor = rope_factor;
    requested.max_seq_len = static_cast<uint32_t>(max_seq_len);
    requested.tensor_parallel = static_cast<uint32_t>(opts.tp);
    requested.expert_parallel = static_cast<uint32_t>(opts.ep);
    requested.pipeline_parallel = 1u;
    requested.mtp = any_mtp;
    requested.mtp_drafts = static_cast<uint32_t>(max_mtp_drafts);
    requested.dflash2 = any_dflash2;
    requested.dflash2_drafts = static_cast<uint32_t>(max_dflash2_drafts);
    if (any_mtp && opts.tp > 1) {
        requested.private_target_weights = true;
        requested.private_target_lm_head = true;
    } else if (any_dflash2 && opts.tp > 1) {
        requested.private_target_weights = any_mtp;
        requested.private_target_lm_head = any_mtp;
    }

    auto resolved_res = shelf::models::resolve_model_options(requested);
    if (!resolved_res.ok()) {
        error = resolved_res.status().message();
        return 1;
    }
    const shelf::models::ResolvedModelOptions resolved = resolved_res.release();

    shelf::engine::ComputeConfig config;
    config.model_dir = opts.model_dir;
    config.requested = requested;
    config.resolved = resolved;
    config.resolved_ready = true;
    config.devices = opts.devices;
    config.tp = static_cast<uint32_t>(opts.tp);
    config.expert_parallel = static_cast<uint32_t>(opts.ep);
    config.backbone_tp = static_cast<uint32_t>(opts.backbone_tp);
    config.pipeline_parallel = 1u;
    config.mtp = any_mtp;
    config.mtp_dir = opts.mtp_dir;
    config.mtp_serve = true;
    config.sampled_ids_only = !any_quality;
    config.require_exact_logits = any_quality;
    config.mtp_drafts = resolved.mtp_drafts;
    config.mtp_drafts_explicit = requested.mtp_drafts != 0u;
    config.mtp_window = static_cast<uint32_t>(mtp_window);
    config.mtp_sink = static_cast<uint32_t>(mtp_sink);
    config.ngram.enabled = opts.ngram.value_or(false);
    config.ngram.num_drafts = static_cast<uint32_t>(opts.ngram_drafts);
    config.ngram.min_match = static_cast<uint32_t>(opts.ngram_min_match);
    config.ngram.max_match = static_cast<uint32_t>(opts.ngram_max_match);
    config.max_seq_len = static_cast<uint32_t>(max_seq_len);
    config.max_concurrent_requests = static_cast<uint32_t>(max_concurrent);
    config.defer_parallel_requests = true;
    config.page_tokens = static_cast<uint32_t>(page_tokens);
    config.decode_backend = opts.decode_backend;
    config.prefix_cache = any_prefix_cache;
    config.private_target_weights = resolved.private_target_weights;
    config.private_target_lm_head = resolved.private_target_lm_head;
    config.working_set_reserve_bytes = 0u;
    if (resolved.has_rope_profile) config.rope_profile = resolved.rope_profile;
    if (opts.arena_auto) {
        config.arena_mode = shelf::engine::ArenaBudgetMode::Auto;
        config.arena_bytes = 0u;
    } else {
        config.arena_mode = shelf::engine::ArenaBudgetMode::Fixed;
        config.arena_bytes = static_cast<std::size_t>(opts.arena_gib * 1024.0 * 1024.0 * 1024.0);
    }

    shelf::kernel::KVCacheDType kv_dtype = shelf::kernel::KVCacheDType::BF16;
    shelf::kernel::RotG4KVCacheFormat rotg4{};
    if (!shelf::bench::parse_kv_cache_dtype(kv_dtype_str, kv_dtype, rotg4)) {
        error = "invalid kv_cache_dtype: " + kv_dtype_str;
        return 1;
    }
    config.kv_cache_dtype = kv_dtype;
    config.rotg4_kv_format = rotg4;
    config.kv_vram_tokens = opts.kv_vram_tokens;
    config.kv_vram_sink_tokens = opts.kv_vram_sink_tokens;
    config.kv_l2_cache = opts.kv_l2_cache;

    config.max_num_batched_tokens = static_cast<uint32_t>(std::max(max_batched_tokens, max_concurrent));
    config.max_num_batched_tokens = std::max(config.max_num_batched_tokens, ngram_rows);
    config.max_scheduled_output_rows = ngram_rows;
    if (any_mtp) {
        const uint32_t verify_rows = config.mtp_drafts + 1u;
        const uint32_t batch_rows = std::max(config.max_concurrent_requests * verify_rows,
                                             config.mtp_verify_extra_drafts() + 1u);
        if (config.max_num_batched_tokens < batch_rows) config.max_num_batched_tokens = batch_rows;
        if (config.max_scheduled_output_rows < batch_rows) config.max_scheduled_output_rows = batch_rows;
    }
    shelf::runtime::DFlash2Config dflash_cfg{};
    if (any_dflash2) {
        if (!populate_dflash_compute_config(
                dflash2_dir, resolved.dflash2_drafts,
                static_cast<uint32_t>(max_dflash2_sessions),
                config, dflash_cfg, error)) {
            return 1;
        }
    }

    auto sess_res = shelf::engine::ComputeSession::create(config);
    if (!sess_res.ok()) {
        error = "multi-GPU ComputeSession::create failed: " + sess_res.status().message();
        return 1;
    }
    auto session = sess_res.release();
    const shelf::engine::PoolUsage init_usage = session->pool_usage();

    report.model_loads = 1;
    report.model_load_ms = session->model_load_ms();
    report.weight_arena_used_bytes = init_usage.arena_used_bytes;
    report.weight_arena_committed_bytes = init_usage.arena_committed_bytes;

    std::fprintf(stderr,
                 "[suite] multi-GPU model loaded in %.1f ms (loads=1 tp=%d ep=%d backbone_tp=%d cases=%zu)\n",
                 report.model_load_ms, opts.tp, opts.ep, opts.backbone_tp, opts.cases.size());

    int final_rc = 0;
    for (std::size_t i = 0; i < opts.cases.size(); ++i) {
        const auto& spec = opts.cases[i];
        std::fprintf(stderr, "[suite] case %zu/%zu name=%s kind=%s\n",
                     i + 1u, opts.cases.size(), spec.name.c_str(),
                     shelf::bench::suite_case_kind_name(spec.kind));

        ::shelf::runtime::perf_stats_reset();
        const auto case_start = std::chrono::steady_clock::now();

        SuiteCaseOutcome outcome;
        outcome.index = i;
        outcome.name = spec.name;
        outcome.kind = spec.kind;
        outcome.case_arena_capacity_bytes =
            init_usage.arena_capacity_bytes > init_usage.arena_used_bytes
                ? init_usage.arena_capacity_bytes - init_usage.arena_used_bytes
                : 0u;

        int case_rc = 0;
        switch (spec.kind) {
            case SuiteCaseKind::Pp:
                case_rc = shelf::bench::run_pp_loaded_tp(
                    spec.pp, *session->tp_coordinator(), case_log_out, &outcome.pp);
                break;
            case SuiteCaseKind::Tg:
                case_rc = shelf::bench::run_tg_loaded_tp(
                    spec.tg, *session->tp_coordinator(), case_log_out, &outcome.tg);
                break;
            case SuiteCaseKind::Batch:
                case_rc = shelf::bench::run_batch_loaded_tp(
                    spec.batch, *session->tp_coordinator(), case_log_out, &outcome.batch);
                break;
            case SuiteCaseKind::Quality:
                case_rc = shelf::bench::run_quality_loaded_tp(
                    spec.quality, *session->tp_coordinator(), case_log_out, &outcome.quality);
                break;
            case SuiteCaseKind::Serve: {
                shelf::runtime::OnlineNgramConfig ng{};
                ng.enabled = resolve_case_ngram_enabled(spec.serve, opts.tp, opts.ep);
                ng.num_drafts = static_cast<uint32_t>(spec.serve.ngram_drafts);
                ng.min_match = static_cast<uint32_t>(spec.serve.ngram_min_match);
                ng.max_match = static_cast<uint32_t>(spec.serve.ngram_max_match);
                auto current = config;
                current.ngram = ng;
                current.prefix_cache = spec.serve.prefix_cache;
                current.prefill_decode_interval = spec.serve.prefill_decode_interval;
                current.mtp = spec.serve.mode == ServeMode::Mtp;
                current.mtp_window = spec.serve.mtp_window;
                current.mtp_sink = spec.serve.mtp_sink;
                current.draft_config_ready = spec.serve.mode == ServeMode::DFlash2;
                current.dflash2_max_sessions = spec.serve.dflash2_max_sessions;
                current.max_num_batched_tokens = spec.serve.max_num_batched_tokens;
                if (spec.serve.prefill_chunk > 0) {
                    current.max_num_batched_tokens = std::min(current.max_num_batched_tokens,
                        static_cast<uint32_t>(spec.serve.prefill_chunk));
                }
                const auto started = session->begin_parallel_case(current);
                if (!started.ok()) {
                    error = started.message();
                    case_rc = 1;
                    break;
                }

                shelf::engine::ServeConfig scfg;
                scfg.dflash_enabled = spec.serve.mode == ServeMode::DFlash2;
                scfg.dflash_adaptive = spec.serve.dflash2_adaptive;
                scfg.dflash_config = dflash_cfg;
                scfg.dflash_model_dir = spec.serve.dflash2_model_dir;
                scfg.dflash_drafts = static_cast<uint32_t>(spec.serve.dflash2_drafts);
                scfg.mtp_enabled = spec.serve.mode == ServeMode::Mtp;
                scfg.mtp_drafts = static_cast<uint32_t>(spec.serve.mtp_drafts);
                scfg.spec_verify_budget = static_cast<uint32_t>(spec.serve.spec_verify_budget);
                scfg.spec_budget_policy = spec.serve.spec_budget_policy;
                auto ctrl_res = shelf::engine::ServeController::create(*session, scfg);
                if (!ctrl_res.ok()) {
                    std::fprintf(stderr, "serve controller create failed: %s\n",
                                 ctrl_res.status().message().c_str());
                    case_rc = 1;
                    break;
                }
                auto serve = ctrl_res.release();
                std::string case_err;
                if (!run_serve_case_standard(*session, *serve, spec.serve, opts.devices,
                                             opts.tp, opts.ep, case_log_out,
                                             outcome.serve, case_err)) {
                    std::fprintf(stderr, "%s\n", case_err.c_str());
                    case_rc = 1;
                }
                serve.reset();
                break;
            }
        }

        if (case_rc != 0) {
            std::fprintf(stderr, "[suite] case %zu (%s) failed with exit code %d\n",
                         i + 1u, spec.name.c_str(), case_rc);
            final_rc = case_rc;
            break;
        }
        if (session->prefix_cache_active()) {
            const shelf::Status ev = session->evict_hot_prefix_cache();
            if (!ev.ok()) {
                std::fprintf(stderr, "[suite] case %zu (%s) prefix evict failed: %s\n",
                             i + 1u, spec.name.c_str(), ev.message().c_str());
                final_rc = 1;
                break;
            }
        }
        const shelf::Status rewind_st = session->finish_parallel_case();
        ::shelf::runtime::perf_stats_reset();

        const auto case_end = std::chrono::steady_clock::now();
        outcome.case_wall_ms =
            std::chrono::duration<double, std::milli>(case_end - case_start).count();
        outcome.ok = rewind_st.ok();
        report.cases.push_back(std::move(outcome));

        if (!rewind_st.ok()) {
            std::fprintf(stderr, "[suite] case %zu (%s) rank arena rewind failed: %s\n",
                         i + 1u, spec.name.c_str(), rewind_st.message().c_str());
            final_rc = 1;
            break;
        }
    }

    const shelf::Status shut_st = session->shutdown();
    session.reset();
    if (final_rc != 0) return final_rc;
    if (!shut_st.ok()) {
        error = "multi-GPU session shutdown failed: " + shut_st.message();
        return 1;
    }
    return 0;
}

int run_hy4_suite(const SuiteOptions& opts,
                  FILE* case_log_out,
                  SuiteReport& report,
                  std::string& error) {
    using Clock = std::chrono::steady_clock;

    const std::string engram_dir = !opts.engram_dir.empty() ? opts.engram_dir : opts.ple_dir;
    if (engram_dir.empty()) {
        error = "Hy4-Flash suite requires --engram-dir (or --ple-dir)";
        return 2;
    }

    std::string dfly_dir = opts.dfly_dir;
    int64_t max_seq_len = opts.max_seq_len;
    int max_concurrent = std::max(1, opts.max_concurrent_requests);
    int default_dfly_drafts = opts.dfly_drafts;
    bool default_dfly_adaptive = opts.dfly_adaptive;
    bool any_dfly = !dfly_dir.empty();

    for (std::size_t i = 0; i < opts.cases.size(); ++i) {
        const auto& c = opts.cases[i];
        if (c.kind != SuiteCaseKind::Serve ||
            (c.serve.mode != ServeMode::Ar && c.serve.mode != ServeMode::DFly2)) {
            error = "Hy4-Flash suite supports kind=serve with mode=ar or mode=dfly2";
            return 2;
        }
        int plen = c.serve.prompt_tokens;
        if (plen == 0 && !c.serve.prompt_file.empty()) {
            std::vector<int32_t> tmp;
            if (!read_prompt_file_any(c.serve.prompt_file, tmp, error)) return 1;
            plen = static_cast<int>(tmp.size());
        }
        max_seq_len = std::max(
            max_seq_len, std::max<int64_t>(c.serve.max_seq_len, int64_t{64} + plen + c.serve.max_new_tokens));
        for (int conc : c.serve.concurrencies) {
            max_concurrent = std::max(max_concurrent, conc);
        }
        if (c.serve.mode == ServeMode::DFly2) {
            any_dfly = true;
            if (!dfly_dir.empty() && dfly_dir != c.serve.dfly_dir) {
                error = "Hy4-Flash requires one DFly2 checkpoint per suite";
                return 2;
            }
            dfly_dir = c.serve.dfly_dir;
            default_dfly_drafts = std::max(default_dfly_drafts,
                shelf::hy4::Residency::resolve_draft_tokens(c.serve.dfly_drafts));
            default_dfly_adaptive = default_dfly_adaptive || c.serve.dfly_adaptive;
        }
    }
    if (max_seq_len > std::numeric_limits<int>::max()) {
        error = "suite sequence length exceeds the position range";
        return 2;
    }
    if (max_seq_len < 512) max_seq_len = 4096;

    const int world = opts.tp * opts.ep;
    int visible = 0;
    if (hipGetDeviceCount(&visible) != hipSuccess || visible != world) {
        error = "Hy4-Flash requires visible GPU count (" + std::to_string(visible) +
                ") to match tp * ep (" + std::to_string(world) + ")";
        return 1;
    }
    for (int r = 0; r < world; ++r) {
        if (opts.devices[r] != r) {
            error = "Hy4-Flash requires devices in visible rank order";
            return 2;
        }
    }
    if (world > 1 && opts.placement.empty()) {
        error = "Hy4-Flash multi-GPU suite requires --placement PATH";
        return 2;
    }
    const int slots = any_dfly ? std::max(2, max_concurrent) : max_concurrent;
    const shelf::Status topo = shelf::hy4::Residency::check_batch_topology(opts.tp, slots);
    if (!topo.ok()) {
        error = topo.message();
        return 2;
    }

    try {
        const auto load_start = Clock::now();
        shelf::hy4::Owners owners{};
        if (!opts.placement.empty()) {
            owners = shelf::hy4::read_owners(opts.placement);
        }
        const char* host_exp_env = std::getenv("SHELF_MOE_HOST_EXPERTS");
        const int moe_host_experts = host_exp_env ? std::atoi(host_exp_env) : 0;
        const char* moe_cpu_env = std::getenv("SHELF_MOE_CPU");
        const bool moe_cpu = moe_cpu_env != nullptr && std::strcmp(moe_cpu_env, "1") == 0;

        shelf::hy4::Checkpoint checkpoint(
            opts.model_dir, engram_dir, dfly_dir, owners, opts.ep, opts.tp,
            moe_host_experts, moe_cpu);
        const int resolved_drafts = shelf::hy4::Residency::resolve_draft_tokens(default_dfly_drafts);
        const bool resolved_adaptive = shelf::hy4::Residency::resolve_adaptive_draft(default_dfly_adaptive);

        shelf::hy4::Residency gpu(
            checkpoint, static_cast<size_t>(max_seq_len), slots,
            static_cast<size_t>(opts.kv_pool_tokens), resolved_drafts, resolved_adaptive);
        const shelf::Status res_st = gpu.reserve();
        if (!res_st.ok()) {
            error = "Hy4 reserve failed: " + res_st.message();
            gpu.shutdown();
            return 1;
        }
        gpu.upload();
        const char* pop_env = std::getenv("SHELF_HY4_ENGRAM_POPULATE");
        const char* lock_env = std::getenv("SHELF_HY4_ENGRAM_MLOCK");
        const bool lock_engram = lock_env != nullptr && std::strcmp(lock_env, "1") == 0;
        if (pop_env ? std::strcmp(pop_env, "0") != 0 : (lock_engram || checkpoint.host_experts == 0)) {
            checkpoint.populate_engram(lock_engram);
        }
        const auto load_end = Clock::now();

        report.model_loads = 1;
        report.model_load_ms =
            std::chrono::duration<double, std::milli>(load_end - load_start).count();
        report.weight_arena_used_bytes = checkpoint.bytes[0];
        report.weight_arena_committed_bytes =
            !gpu.arenas.empty() ? gpu.arenas[0].committed() : checkpoint.bytes[0];

        std::fprintf(stderr,
                     "[suite] Hy4-Flash loaded in %.1f ms (loads=1 tp=%d ep=%d slots=%d tokens=%d dfly=%d cases=%zu)\n",
                     report.model_load_ms, opts.tp, opts.ep, slots, static_cast<int>(max_seq_len),
                     static_cast<int>(checkpoint.has_draft), opts.cases.size());

        const int orig_ar_min = gpu.adaptive_ar_min;
        const bool orig_adaptive = gpu.adaptive_draft;

        int final_rc = 0;
        for (std::size_t ci = 0; ci < opts.cases.size(); ++ci) {
            const auto& spec = opts.cases[ci];
            const auto& sv = spec.serve;
            const auto case_start = Clock::now();

            std::fprintf(stderr, "[suite] case %zu/%zu name=%s kind=serve mode=%s\n",
                         ci + 1u, opts.cases.size(), spec.name.c_str(),
                         shelf::bench::serve_mode_name(sv.mode));

            std::vector<int32_t> prompt_source;
            if (!sv.prompt_file.empty()) {
                if (!read_prompt_file_any(sv.prompt_file, prompt_source, error)) {
                    final_rc = 1;
                    break;
                }
            } else if (!sv.tokens_file.empty()) {
                prompt_source = shelf::io::read_input_ids(sv.tokens_file);
                if (prompt_source.empty()) {
                    error = "cannot read tokens_file: " + sv.tokens_file;
                    final_rc = 1;
                    break;
                }
            }

            SuiteCaseOutcome outcome;
            outcome.index = ci;
            outcome.name = spec.name;
            outcome.kind = SuiteCaseKind::Serve;

            ServeResult sres;
            sres.mode = sv.mode;
            sres.kv_cache_dtype = "bf16";
            sres.prompt_tokens = resolve_serve_case_prompt_len(sv, prompt_source);
            sres.max_new_tokens = sv.max_new_tokens;
            sres.prefix_cache = sv.prefix_cache;
            sres.ignore_eos = sv.ignore_eos;
            sres.min_tok_s_per_user = sv.min_tok_s_per_user;
            sres.dfly_drafts = sv.mode == ServeMode::DFly2
                ? shelf::hy4::Residency::resolve_draft_tokens(sv.dfly_drafts)
                : 0;
            sres.dfly_adaptive = sv.mode == ServeMode::DFly2 ? sv.dfly_adaptive : false;
            sres.spec_verify_budget = sv.spec_verify_budget;
            sres.spec_budget_policy = sv.spec_budget_policy;

            auto run_hy4_batch = [&](int concurrency, ServeConcurrencyResult& out_run) -> bool {
                struct LaneState {
                    std::vector<int> prompt;
                    std::vector<int32_t> generated;
                    Clock::time_point first_token_at;
                    Clock::time_point done_at;
                    bool has_first_token = false;
                    bool done = false;
                    std::string finish_reason;
                    shelf::hy4::Hy4DflyStats dfly_stats{};
                };
                std::vector<LaneState> lanes(static_cast<std::size_t>(concurrency));
                for (int l = 0; l < concurrency; ++l) {
                    std::vector<int32_t> ids32;
                    if (!build_lane_prompt(sv, prompt_source,
                                           static_cast<uint32_t>(shelf::hy4::hy4_vocab_size),
                                           l, ids32, error)) {
                        return false;
                    }
                    lanes[static_cast<std::size_t>(l)].prompt.assign(ids32.begin(), ids32.end());
                }

                const bool is_ar = sv.mode == ServeMode::Ar;
                if (is_ar) {
                    gpu.adaptive_ar_min = 1;
                    gpu.adaptive_draft = true;
                } else {
                    gpu.adaptive_ar_min = orig_ar_min;
                    gpu.adaptive_draft = sv.dfly_adaptive;
                }

                const double vram_before = measure_devices_vram_used_gib(opts.devices);
                std::size_t done_count = 0;
                shelf::hy4::Hy4BatchSession* session_ptr = nullptr;
                shelf::hy4::Hy4BatchSession session(
                    gpu,
                    [&](int id, int) {
                        const auto idx = static_cast<std::size_t>(id);
                        if (idx < lanes.size() && !lanes[idx].has_first_token) {
                            lanes[idx].has_first_token = true;
                            lanes[idx].first_token_at = Clock::now();
                        }
                    },
                    [&](int id, const std::vector<int>& ids, const char* reason) {
                        const auto now = Clock::now();
                        const auto idx = static_cast<std::size_t>(id);
                        if (idx < lanes.size()) {
                            auto& lane = lanes[idx];
                            if (!lane.has_first_token) {
                                lane.has_first_token = true;
                                lane.first_token_at = now;
                            }
                            lane.done_at = now;
                            lane.generated.assign(ids.begin(), ids.end());
                            lane.finish_reason = reason ? reason : "length";
                            if (session_ptr != nullptr) {
                                lane.dfly_stats = session_ptr->last_request_stats();
                            }
                            if (!lane.done) {
                                lane.done = true;
                                ++done_count;
                            }
                        }
                    },
                    is_ar ? resolved_drafts : sres.dfly_drafts,
                    is_ar ? true : sv.dfly_adaptive);
                session_ptr = &session;
                session.set_prefix_cache(sv.prefix_cache);
                if (!is_ar) {
                    session.set_spec_verify_budget(
                        static_cast<uint32_t>(sv.spec_verify_budget),
                        sv.spec_budget_policy);
                }
                if (sv.prefill_decode_interval >= 0) {
                    session.set_prefill_decode_interval(sv.prefill_decode_interval);
                }

                const int chunk = sv.prefill_chunk > 0
                    ? std::min(sv.prefill_chunk, shelf::hy4::max_prefill_chunk)
                    : 1024;
                const auto batch_start = Clock::now();
                for (int l = 0; l < concurrency; ++l) {
                    shelf::hy4::Hy4Request req;
                    req.id = l;
                    req.input_ids = lanes[static_cast<std::size_t>(l)].prompt;
                    req.count = sv.max_new_tokens;
                    req.options.chunk = chunk;
                    req.options.temperature = sv.temperature;
                    req.options.seed = sv.seed;
                    req.options.top_k = sv.top_k;
                    req.options.top_p = sv.top_p;
                    req.options.ignore_eos = sv.ignore_eos;
                    req.options.draft_tokens = is_ar ? 0 : sres.dfly_drafts;
                    req.options.adaptive = is_ar ? true : sv.dfly_adaptive;
                    req.options.spec_verify_budget =
                        is_ar ? 0u : static_cast<uint32_t>(sv.spec_verify_budget);
                    req.options.spec_budget_policy = sv.spec_budget_policy;
                    session.admit(std::move(req));
                }
                while (session.active() > 0u || session.queued() > 0u) {
                    session.step();
                }
                const auto batch_end = Clock::now();
                const double vram_peak =
                    std::max(vram_before, measure_devices_vram_used_gib(opts.devices));
                const std::size_t batch_rounds = session.draft_rounds();
                session.shutdown();

                gpu.adaptive_ar_min = orig_ar_min;
                gpu.adaptive_draft = orig_adaptive;

                const double vram_after = measure_devices_vram_used_gib(opts.devices);
                const std::size_t used_pages_after = gpu.kv_pages_total > 0u ? gpu.used_kv_pages() : 0u;
                if (used_pages_after != 0u) {
                    error = "Hy4 KV page leak detected: used_pages=" + std::to_string(used_pages_after);
                    return false;
                }
                if (done_count != lanes.size()) {
                    error = "Hy4 batch finished with incomplete requests";
                    return false;
                }

                out_run = ServeConcurrencyResult{};
                out_run.concurrency = concurrency;
                out_run.skipped = false;
                out_run.requests = concurrency;
                out_run.wall_ms = std::chrono::duration<double, std::milli>(batch_end - batch_start).count();
                out_run.vram_peak_gib = vram_peak;
                out_run.vram_after_gib = vram_after;
                out_run.kv_used_pages_after = static_cast<uint32_t>(used_pages_after);
                out_run.arena_used_bytes = !gpu.arenas.empty() ? gpu.arenas[0].used() : 0u;

                std::vector<double> ttfts;
                ttfts.reserve(lanes.size());
                double user_decode_sum = 0.0;
                uint64_t total_decode_tokens = 0;
                uint64_t lane_rounds_total = 0;
                uint64_t accepted_total = 0;
                uint64_t proposed_total = 0;
                Clock::time_point min_first = lanes[0].first_token_at;
                Clock::time_point max_done = lanes[0].done_at;
                std::vector<std::vector<int32_t>> all_ids;
                all_ids.reserve(lanes.size());
                out_run.generated_token_counts.reserve(lanes.size());

                for (const auto& lane : lanes) {
                    const double ttft_ms =
                        std::chrono::duration<double, std::milli>(lane.first_token_at - batch_start).count();
                    const double dec_ms =
                        std::chrono::duration<double, std::milli>(lane.done_at - lane.first_token_at).count();
                    ttfts.push_back(ttft_ms);
                    if (lane.first_token_at < min_first) min_first = lane.first_token_at;
                    if (lane.done_at > max_done) max_done = lane.done_at;
                    const uint64_t gen_n = lane.generated.size();
                    const uint64_t dec_n = gen_n > 1u ? gen_n - 1u : 0u;
                    out_run.prompt_tokens_total += lane.prompt.size();
                    out_run.generated_tokens_total += gen_n;
                    total_decode_tokens += dec_n;
                    if (lane.finish_reason == "stop" &&
                        gen_n < static_cast<uint64_t>(sv.max_new_tokens)) {
                        ++out_run.early_eos_count;
                    }
                    if (dec_n > 0u && dec_ms > 0.0) {
                        user_decode_sum += static_cast<double>(dec_n) * 1000.0 / dec_ms;
                    }
                    if (!is_ar) {
                        lane_rounds_total += lane.dfly_stats.draft_rounds;
                        accepted_total += lane.dfly_stats.accepted;
                        proposed_total += lane.dfly_stats.proposed;
                    }
                    out_run.generated_token_counts.push_back(static_cast<uint32_t>(gen_n));
                    all_ids.push_back(lane.generated);
                }

                out_run.ttft_p50_ms = compute_median(ttfts);
                out_run.ttft_max_ms = *std::max_element(ttfts.begin(), ttfts.end());
                out_run.prefill_tok_s = out_run.ttft_max_ms > 0.0
                    ? static_cast<double>(out_run.prompt_tokens_total) * 1000.0 / out_run.ttft_max_ms
                    : 0.0;
                const double active_dec_ms =
                    std::chrono::duration<double, std::milli>(max_done - min_first).count();
                out_run.decode_tok_s_total = (total_decode_tokens > 0u && active_dec_ms > 0.0)
                    ? static_cast<double>(total_decode_tokens) * 1000.0 / active_dec_ms
                    : 0.0;
                out_run.decode_tok_s_per_user = !lanes.empty()
                    ? user_decode_sum / static_cast<double>(lanes.size())
                    : 0.0;
                if (!is_ar) {
                    out_run.has_spec_stats = true;
                    out_run.spec_rounds = batch_rounds;
                    out_run.spec_lane_rounds = lane_rounds_total;
                    out_run.proposed_drafts = proposed_total;
                    out_run.accepted_drafts = accepted_total;
                    out_run.accept_rate = proposed_total > 0u
                        ? std::min(1.0, static_cast<double>(accepted_total) / static_cast<double>(proposed_total))
                        : 0.0;
                    out_run.mean_accepted = lane_rounds_total > 0u
                        ? static_cast<double>(accepted_total) / static_cast<double>(lane_rounds_total)
                        : 0.0;
                }
                out_run.output_token_ids_sha256 = shelf::bench::hash_token_ids_sha256(all_ids);
                out_run.lane0_output_token_ids_sha256 =
                    shelf::bench::hash_token_ids_sha256({all_ids.front()});
                if (all_ids.front().size() <= 2048u) {
                    out_run.lane0_generated_ids = all_ids.front();
                }
                return true;
            };

            for (int w = 0; w < sv.warmup; ++w) {
                ServeConcurrencyResult dummy;
                if (!run_hy4_batch(sv.concurrencies.front(), dummy)) {
                    final_rc = 1;
                    break;
                }
            }
            if (final_rc != 0) break;

            int stop_above = 0;
            for (int conc : sv.concurrencies) {
                if (stop_above > 0 && conc > stop_above) {
                    ServeConcurrencyResult skipped;
                    skipped.concurrency = conc;
                    skipped.skipped = true;
                    skipped.skip_reason = "below_min_tok_s_per_user";
                    sres.runs.push_back(std::move(skipped));
                    continue;
                }
                std::vector<ServeConcurrencyResult> samples;
                samples.reserve(static_cast<std::size_t>(sv.repeats));
                for (int rep = 0; rep < sv.repeats; ++rep) {
                    ServeConcurrencyResult sample;
                    if (!run_hy4_batch(conc, sample)) {
                        final_rc = 1;
                        break;
                    }
                    samples.push_back(std::move(sample));
                }
                if (final_rc != 0) break;
                std::vector<std::size_t> order(samples.size());
                std::iota(order.begin(), order.end(), 0u);
                std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
                    return samples[a].decode_tok_s_per_user < samples[b].decode_tok_s_per_user;
                });
                ServeConcurrencyResult chosen = std::move(samples[order[order.size() / 2u]]);
                std::fprintf(case_log_out,
                             "[serve] mode=%s c=%d prompt=%d gen=%d decode_total=%.2f tok/s "
                             "decode_user=%.2f tok/s prefill=%.1f tok/s ttft_p50=%.1f ms "
                             "vram_peak=%.2f GiB accept=%.3f mean_acc=%.2f sha256=%.16s\n",
                             shelf::bench::serve_mode_name(sv.mode), conc,
                             sres.prompt_tokens, sv.max_new_tokens,
                             chosen.decode_tok_s_total, chosen.decode_tok_s_per_user,
                             chosen.prefill_tok_s, chosen.ttft_p50_ms, chosen.vram_peak_gib,
                             chosen.accept_rate, chosen.mean_accepted,
                             chosen.output_token_ids_sha256.c_str());
                if (shelf::bench::should_skip_concurrency(
                        chosen.decode_tok_s_per_user, sv.min_tok_s_per_user)) {
                    stop_above = conc;
                }
                sres.runs.push_back(std::move(chosen));
            }
            if (final_rc != 0) break;

            const auto case_end = Clock::now();
            gpu.clear_graphs(error);
            if (!error.empty()) {
                final_rc = 1;
                break;
            }
            outcome.serve = std::move(sres);
            outcome.case_wall_ms =
                std::chrono::duration<double, std::milli>(case_end - case_start).count();
            outcome.ok = true;
            report.cases.push_back(std::move(outcome));
        }

        gpu.shutdown();
        return final_rc;
    } catch (const std::exception& e) {
        error = std::string("Hy4-Flash suite error: ") + e.what();
        return 1;
    }
}

}

int run_suite(int argc, char** argv) {
    const auto total_start = std::chrono::steady_clock::now();

    SuiteOptions opts;
    bool help_requested = false;
    std::string error;
    if (!shelf::bench::parse_suite_cli(argc, argv, opts, help_requested, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        shelf::bench::print_suite_usage(stderr);
        return 2;
    }
    if (help_requested) {
        shelf::bench::print_suite_usage(stdout);
        return 0;
    }

    if (!opts.spec_path.empty()) {
        std::string spec_text;
        if (!read_spec_text(opts.spec_path, spec_text, error)) {
            std::fprintf(stderr, "%s\n", error.c_str());
            return 2;
        }
        if (!shelf::bench::load_suite_spec_json(spec_text, opts, error)) {
            std::fprintf(stderr, "%s\n", error.c_str());
            return 2;
        }
    }
    if (!shelf::bench::parse_suite_cli_cases(opts, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 2;
    }
    if (!shelf::bench::finalize_suite_options(opts, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 2;
    }

    bool any_serve = false;
    bool any_dfly2 = false;
    for (const auto& c : opts.cases) {
        if (c.kind == SuiteCaseKind::Serve) {
            any_serve = true;
            if (c.serve.mode == ServeMode::DFly2) any_dfly2 = true;
        }
    }

    bool is_hy4 = false;
    if (!probe_hy4_model(opts.model_dir, is_hy4, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    if (!is_hy4 && any_dfly2) {
        std::fprintf(stderr, "mode=dfly2 requires a Hy4-Flash checkpoint\n");
        return 2;
    }

    if (!is_hy4) {
        const auto inkling = shelf::inkling2::probe_config(opts.model_dir);
        if (!inkling.ok()) {
            std::fprintf(stderr, "%s\n", inkling.status().message().c_str());
            return 1;
        }
        if (inkling.value()) {
            std::fprintf(stderr, "suite does not support inkling2 checkpoints\n");
            return 2;
        }
    }

    if (any_serve && !is_hy4 && !configure_serve_host_memory()) {
        std::perror("ROCr host memory configuration");
        return 1;
    }

    for (const auto& kv : opts.env_overrides) {
        if (setenv(kv.first.c_str(), kv.second.c_str(), 1) != 0) {
            std::perror(kv.first.c_str());
            return 1;
        }
    }

    SuiteReport report;
    report.model_dir = opts.model_dir;
    report.devices = opts.devices;
    report.tp = opts.tp;
    report.ep = opts.ep;
    report.backbone_tp = opts.backbone_tp;

    const bool json_to_stdout = opts.json_out.empty() || opts.json_out == "-";
    FILE* case_log_out = json_to_stdout ? stderr : stdout;

    int rc = 0;
    if (is_hy4) {
        rc = run_hy4_suite(opts, case_log_out, report, error);
    } else if (opts.tp == 1 && opts.ep == 1) {
        rc = run_single_gpu_standard_suite(opts, case_log_out, report, error);
    } else {
        rc = run_multi_gpu_standard_suite(opts, case_log_out, report, error);
    }

    if (rc != 0) {
        if (!error.empty()) std::fprintf(stderr, "%s\n", error.c_str());
        return rc;
    }

    const auto total_end = std::chrono::steady_clock::now();
    report.total_wall_ms =
        std::chrono::duration<double, std::milli>(total_end - total_start).count();

    const std::string json_out_text = shelf::bench::serialize_suite_report_json(report);
    if (!write_json_output(opts.json_out, json_out_text, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    return 0;
}
