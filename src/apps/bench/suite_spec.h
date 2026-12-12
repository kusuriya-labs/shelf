#pragma once

#include "bench_runners.h"

#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/rotg4_far_lru.h>
#include <shelf/runtime/speculative_budget.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace shelf::bench {

enum class SuiteCaseKind {
    Pp,
    Tg,
    Batch,
    Quality,
    Serve,
};

enum class ServeMode {
    Ar,
    Mtp,
    DFlash2,
    DFly2,
};

const char* suite_case_kind_name(SuiteCaseKind kind) noexcept;
const char* serve_mode_name(ServeMode mode) noexcept;
bool parse_serve_mode(const std::string& raw, ServeMode& out) noexcept;

std::string sha256_hex(const void* data, std::size_t size);
std::string format_token_ids_for_hash(const std::vector<std::vector<int32_t>>& lanes);
std::string hash_token_ids_sha256(const std::vector<std::vector<int32_t>>& lanes);

inline bool should_skip_concurrency(double measured_tok_s_per_user,
                                    double min_tok_s_per_user) noexcept {
    return min_tok_s_per_user > 0.0 && measured_tok_s_per_user < min_tok_s_per_user;
}

struct ServeCaseOptions {
    ServeMode mode = ServeMode::Ar;
    std::vector<int> concurrencies = {1};
    int prompt_tokens = 512;
    bool prompt_tokens_explicit = false;
    int max_new_tokens = 128;
    std::string prompt_file;
    std::string tokens_file;
    int tokens_offset = 0;
    bool unique_prompts = false;
    int warmup = 0;
    int repeats = 1;
    double min_tok_s_per_user = 0.0;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 0;
    bool ignore_eos = false;
    int page_tokens = 16;
    std::string kv_cache_dtype = "bf16";
    shelf::kernel::RotG4KVCacheFormat rotg4_format{};
    uint32_t kv_vram_tokens = shelf::state::kv_vram_tokens_override();
    uint32_t kv_vram_sink_tokens = shelf::state::kDefaultVramSinkTokens;
    shelf::state::FarLruConfig kv_l2_cache = shelf::state::default_kv_l2_cache_config();
    std::string rope_factor = "auto";
    int prefill_chunk = 0;
    int max_seq_len = 0;
    int max_num_batched_tokens = 2048;
    int prefill_decode_interval = 1;
    bool prefix_cache = true;
    int mtp_drafts = 0;
    int mtp_window = 4096;
    int mtp_sink = 64;
    std::optional<bool> ngram;
    int ngram_drafts = 15;
    int ngram_min_match = 0;
    int ngram_max_match = 32;
    std::string dflash2_model_dir;
    int dflash2_drafts = 7;
    bool dflash2_adaptive = false;
    int dflash2_max_sessions = 0;
    std::string dfly_dir;
    int dfly_drafts = 0;
    bool dfly_adaptive = false;
    int spec_verify_budget = 0;
    shelf::runtime::SpecBudgetPolicy spec_budget_policy =
        shelf::runtime::SpecBudgetPolicy::Auto;
};

struct ServeConcurrencyResult {
    int concurrency = 1;
    bool skipped = false;
    std::string skip_reason;
    int requests = 0;
    uint64_t prompt_tokens_total = 0;
    uint64_t generated_tokens_total = 0;
    uint32_t early_eos_count = 0;
    double wall_ms = 0.0;
    double decode_tok_s_total = 0.0;
    double decode_tok_s_per_user = 0.0;
    double prefill_tok_s = 0.0;
    double ttft_p50_ms = 0.0;
    double ttft_max_ms = 0.0;
    double vram_peak_gib = 0.0;
    double vram_after_gib = 0.0;
    uint32_t kv_used_pages_after = 0;
    std::size_t arena_used_bytes = 0;
    bool has_spec_stats = false;
    uint64_t spec_rounds = 0;
    uint64_t spec_lane_rounds = 0;
    uint64_t proposed_drafts = 0;
    uint64_t accepted_drafts = 0;
    double accept_rate = 0.0;
    double mean_accepted = 0.0;
    std::string output_token_ids_sha256;
    std::string lane0_output_token_ids_sha256;
    std::vector<uint32_t> generated_token_counts;
    std::vector<int32_t> lane0_generated_ids;
};

struct ServeResult {
    ServeMode mode = ServeMode::Ar;
    std::string kv_cache_dtype;
    int prompt_tokens = 0;
    int max_new_tokens = 0;
    bool prefix_cache = true;
    bool ignore_eos = false;
    double min_tok_s_per_user = 0.0;
    int mtp_drafts = 0;
    bool ngram = false;
    int dflash2_drafts = 0;
    bool dflash2_adaptive = false;
    int dfly_drafts = 0;
    bool dfly_adaptive = false;
    int spec_verify_budget = 0;
    shelf::runtime::SpecBudgetPolicy spec_budget_policy =
        shelf::runtime::SpecBudgetPolicy::Auto;
    std::vector<ServeConcurrencyResult> runs;
};

struct SuiteCaseSpec {
    std::string name;
    SuiteCaseKind kind = SuiteCaseKind::Pp;
    PpOptions pp;
    TgOptions tg;
    BatchOptions batch;
    QualityOptions quality;
    ServeCaseOptions serve;
};

struct SuiteCliFlags {
    bool model_dir = false;
    bool devices = false;
    bool tp = false;
    bool ep = false;
    bool backbone_tp = false;
    bool arena_gib = false;
    bool page_tokens = false;
    bool kv_cache_dtype = false;
    bool rope_factor = false;
    bool tokens_file = false;
    bool tokens_offset = false;
    bool decode_backend = false;
    bool loop_adapter = false;
    bool loop_depth = false;
    bool loop_gate = false;
    bool loop_cd_alpha = false;
    bool prefill_chunk = false;
    bool max_seq_len = false;
    bool max_num_batched_tokens = false;
    bool max_concurrent_requests = false;
    bool prefill_decode_interval = false;
    bool prefix_cache = false;
    bool ple_dir = false;
    bool mtp = false;
    bool mtp_dir = false;
    bool mtp_drafts = false;
    bool mtp_window = false;
    bool mtp_sink = false;
    bool ngram = false;
    bool ngram_drafts = false;
    bool ngram_min_match = false;
    bool ngram_max_match = false;
    bool dflash2_model_dir = false;
    bool dflash2_drafts = false;
    bool dflash2_adaptive = false;
    bool dflash2_max_sessions = false;
    bool engram_dir = false;
    bool placement = false;
    bool dfly_dir = false;
    bool dfly_drafts = false;
    bool dfly_adaptive = false;
    bool spec_verify_budget = false;
    bool spec_budget_policy = false;
    bool kv_pool_tokens = false;
    bool kv_vram_tokens = false;
    bool kv_vram_sink_tokens = false;
    bool kv_l2_cache = false;
};

struct SuiteOptions {
    std::string model_dir;
    std::vector<int> devices = {0};
    int tp = 1;
    int ep = 1;
    int backbone_tp = 0;
    double arena_gib = 0.0;
    bool arena_auto = true;
    int page_tokens = 16;
    std::string kv_cache_dtype = "bf16";
    shelf::kernel::RotG4KVCacheFormat rotg4_format{};
    uint32_t kv_vram_tokens = shelf::state::kv_vram_tokens_override();
    uint32_t kv_vram_sink_tokens = shelf::state::kDefaultVramSinkTokens;
    shelf::state::FarLruConfig kv_l2_cache = shelf::state::default_kv_l2_cache_config();
    std::string rope_factor = "auto";
    std::string tokens_file;
    int tokens_offset = 0;
    shelf::runtime::DecodeBackend decode_backend =
        shelf::runtime::DecodeBackend::Hip;
    std::string loop_adapter;
    int loop_depth = 0;
    std::string loop_gate = "think";
    double loop_cd_alpha = -1.0;
    int prefill_chunk = 0;
    int max_seq_len = 0;
    int max_num_batched_tokens = 2048;
    int max_concurrent_requests = 0;
    int prefill_decode_interval = 1;
    bool prefix_cache = true;
    std::string ple_dir;
    bool mtp = false;
    std::string mtp_dir;
    int mtp_drafts = 0;
    int mtp_window = 4096;
    int mtp_sink = 64;
    std::optional<bool> ngram;
    int ngram_drafts = 15;
    int ngram_min_match = 0;
    int ngram_max_match = 32;
    std::string dflash2_model_dir;
    int dflash2_drafts = 7;
    bool dflash2_adaptive = false;
    int dflash2_max_sessions = 0;
    std::string engram_dir;
    std::string placement;
    std::string dfly_dir;
    int dfly_drafts = 0;
    bool dfly_adaptive = false;
    int spec_verify_budget = 0;
    shelf::runtime::SpecBudgetPolicy spec_budget_policy =
        shelf::runtime::SpecBudgetPolicy::Auto;
    uint64_t kv_pool_tokens = 0;
    std::string spec_path;
    std::string json_out;
    std::vector<std::string> cli_cases;
    std::vector<std::pair<std::string, std::string>> env_overrides;
    SuiteCliFlags cli_set{};
    std::vector<SuiteCaseSpec> cases;
};

struct SuiteCaseOutcome {
    std::size_t index = 0;
    std::string name;
    SuiteCaseKind kind = SuiteCaseKind::Pp;
    bool ok = false;
    int exit_code = 0;
    double case_wall_ms = 0.0;
    std::size_t case_arena_capacity_bytes = 0;
    PpResult pp;
    TgResult tg;
    BatchResult batch;
    QualityResult quality;
    ServeResult serve;
};

struct SuiteReport {
    std::string model_dir;
    std::vector<int> devices;
    int tp = 1;
    int ep = 1;
    int backbone_tp = 0;
    int model_loads = 1;
    double model_load_ms = 0.0;
    double total_wall_ms = 0.0;
    std::size_t weight_arena_used_bytes = 0;
    std::size_t weight_arena_committed_bytes = 0;
    std::vector<SuiteCaseOutcome> cases;
};

void print_suite_usage(FILE* out);

bool parse_suite_cli(int argc, char** argv, SuiteOptions& opts,
                     bool& help_requested, std::string& error);

bool load_suite_spec_json(const std::string& json_text, SuiteOptions& opts,
                          std::string& error);

bool parse_suite_cli_cases(SuiteOptions& opts, std::string& error);

bool finalize_suite_options(SuiteOptions& opts, std::string& error);

std::string serialize_suite_report_json(const SuiteReport& report);

}
