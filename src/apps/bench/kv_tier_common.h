#pragma once

#include <shelf/inference/prefix/prefix_retention.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/rotg4_far_lru.h>
#include <shelf/kernels/kv_types.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace shelf::bench {

struct KvTierBenchOptions {
    std::string model_dir;
    std::string prompt_corpus;
    std::string suffix_corpus;
    std::string out_path;
    std::vector<uint32_t> contexts = {16384u, 131072u};
    uint32_t suffix_tokens = 128u;
    uint32_t max_new = 16u;
    std::string kv_cache_dtype = "rotg4:k4v4:s0";
    shelf::kernel::KVCacheDType kv_dtype = shelf::kernel::KVCacheDType::ROTG4;
    shelf::kernel::RotG4KVCacheFormat rotg4_format{4u, 4u, 0u};
    uint32_t kv_vram_tokens = shelf::state::kv_vram_tokens_override();
    uint32_t kv_vram_sink_tokens = shelf::state::kDefaultVramSinkTokens;
    shelf::state::FarLruConfig kv_l2_cache = shelf::state::default_kv_l2_cache_config();
    uint32_t l1_checkpoints = 4u;
    uint64_t l2_mib = 2048u;
    uint64_t l3_mib = 8192u;
    std::string l3_dir = "/tmp/shelf_kv_tier_bench";
    int device = 0;
};

struct KvTierGeometry {
    uint64_t kv_page_bytes = 0u;
    uint32_t page_tokens = 16u;
    uint64_t attention_layers = 0u;
    uint64_t num_kv_heads = 0u;
    uint64_t head_dim = 0u;
    uint32_t kv_total_pages = 0u;
    uint64_t kv_reserved_bytes = 0u;
    uint64_t gdn_state_bytes = 0u;
};

struct KvTierTierResult {
    std::string id;
    std::string label;
    double ttft_ms = 0.0;
    double prefill_ms = 0.0;
    std::optional<double> restore_ms;
    uint32_t restored_tokens = 0u;
    int64_t effective_prefill_tps = 0;
    double speedup_vs_cold = 1.0;
    std::optional<double> restore_gb_s;
    bool parity_exact = false;
    std::optional<bool> parity_vs_l1;
    uint64_t l2_hits = 0u;
    uint64_t l3_hits = 0u;
    uint64_t l3_bytes_read = 0u;
    uint64_t crc_failures = 0u;
    uint64_t active_leases = 0u;
};

struct KvTierContextResult {
    std::string ctx;
    uint32_t prefix_tokens = 0u;
    uint32_t suffix_tokens = 0u;
    uint64_t transfer_bytes = 0u;
    uint64_t logical_kv_bytes = 0u;
    uint64_t l2_bytes_used_after_seed = 0u;
    double decode_step_ms = 0.0;
    std::vector<KvTierTierResult> tiers;
};

struct KvTierBenchReport {
    int schema_version = 1;
    std::string benchmark = "kv-tier";
    std::string model_dir;
    std::string kv_dtype;
    uint32_t suffix_tokens = 0u;
    uint32_t max_new = 0u;
    uint32_t l1_checkpoints = 0u;
    uint64_t l2_mib = 0u;
    uint64_t l3_mib = 0u;
    std::string io_backend;
    KvTierGeometry geometry;
    std::vector<KvTierContextResult> contexts;
};

struct MultiTurnBenchOptions {
    std::string model_dir;
    std::string prompt_corpus;
    std::string suffix_corpus;
    std::string out_path;
    std::string mode = "all";
    int sessions = 12;
    int turns = 8;
    int prefix_tokens = 16384;
    int turn_prompt_tokens = 128;
    int turn_gen_tokens = 128;
    int max_conc = 4;
    int l1_checkpoints = 4;
    uint64_t l2_mib = 2048u;
    uint64_t l3_mib = 8192u;
    std::string kv_cache_dtype = "rotg4:k4v4:s0";
    shelf::kernel::KVCacheDType kv_dtype = shelf::kernel::KVCacheDType::ROTG4;
    shelf::kernel::RotG4KVCacheFormat rotg4_format{4u, 4u, 0u};
    uint32_t kv_vram_tokens = shelf::state::kv_vram_tokens_override();
    uint32_t kv_vram_sink_tokens = shelf::state::kDefaultVramSinkTokens;
    shelf::state::FarLruConfig kv_l2_cache = shelf::state::default_kv_l2_cache_config();
    std::string prefix_cache_policy_name = "geometric";
    shelf::inference::prefix::PrefixCachePolicy prefix_cache_policy =
        shelf::inference::prefix::PrefixCachePolicy::Geometric;
    std::string l3_dir = "/tmp/shelf_multi_turn_bench";
    bool mtp = false;
    uint32_t mtp_drafts = 0u;
    int device = 0;
};

struct MultiTurnWorkloadSummary {
    int sessions = 0;
    int turns_per_session = 0;
    double think_time_s = 0.0;
    int prefix_tokens = 0;
    int turn_prompt_tokens = 0;
    int turn_gen_tokens = 0;
    int max_conc = 0;
    int l1_checkpoints = 0;
    uint64_t l2_mib = 0u;
    uint64_t l3_mib = 0u;
    uint64_t kv_page_bytes = 0u;
    uint64_t gdn_state_bytes = 0u;
    double working_set_gib = 0.0;
    double vram_kv_budget_gib = 0.0;
    double overflow_ratio = 0.0;
};

struct MultiTurnPrefixStats {
    uint64_t hits = 0u;
    uint64_t misses = 0u;
    uint64_t restores = 0u;
    uint64_t tier_offloads = 0u;
    uint64_t tier_hits = 0u;
    uint64_t tier_restores = 0u;
    uint64_t entries_evicted = 0u;
};

struct MultiTurnKvTierStats {
    uint64_t l2_hits = 0u;
    uint64_t l3_hits = 0u;
    uint64_t l2_evictions = 0u;
    uint64_t l3_bytes_written = 0u;
    uint64_t l3_bytes_read = 0u;
    uint64_t crc_failures = 0u;
    uint64_t active_leases = 0u;
};

struct MultiTurnModeResult {
    std::string id;
    std::string label;
    std::string short_label;
    double total_wall_s = 0.0;
    uint64_t total_turns = 0u;
    uint64_t total_gen_tokens = 0u;
    uint64_t total_prompt_tokens = 0u;
    uint64_t total_restored_tokens = 0u;
    double total_throughput_tps = 0.0;
    double p90_interactivity_tps = 0.0;
    double p50_ttft_ms = 0.0;
    double p90_ttft_ms = 0.0;
    double hit_rate_total_pct = 0.0;
    double hit_rate_l1_pct = 0.0;
    double hit_rate_l2_pct = 0.0;
    double hit_rate_l3_pct = 0.0;
    double recompute_avoided_pct = 0.0;
    int count_l1 = 0;
    int count_l2 = 0;
    int count_l3 = 0;
    int count_miss = 0;
    MultiTurnPrefixStats prefix_stats;
    MultiTurnKvTierStats kv_tier_stats;
    uint64_t mtp_rounds = 0u;
    uint64_t mtp_lane_rounds = 0u;
    uint64_t mtp_proposed_drafts = 0u;
    uint64_t mtp_accepted_drafts = 0u;
    double mtp_accept_rate = 0.0;
    double mtp_mean_accept = 0.0;
};

struct MultiTurnBenchReport {
    int schema_version = 1;
    std::string benchmark = "multi-turn";
    std::string model_dir;
    std::string kv_dtype;
    std::string prefix_cache_policy;
    std::string io_backend;
    bool mtp_enabled = false;
    uint32_t mtp_drafts = 0u;
    MultiTurnWorkloadSummary workload;
    std::vector<MultiTurnModeResult> modes;
};

struct BenchScratchDir {
    BenchScratchDir() = default;
    BenchScratchDir(const BenchScratchDir&) = delete;
    BenchScratchDir& operator=(const BenchScratchDir&) = delete;
    std::string path;
    bool create(const std::string& parent, std::string& error);
    bool clean(std::string& error);
    ~BenchScratchDir();
};

std::string format_context_label(uint32_t tokens);
std::string probe_io_uring_backend();
double compute_percentile(std::vector<double> vals, double p);
double round1(double v);
double round2(double v);

bool load_token_ids_file(const std::string& path,
                         std::vector<int32_t>& out,
                         std::string& error);

bool write_text_file_atomic(const std::string& path,
                            const std::string& content,
                            std::string& error);

bool parse_kv_tier_cli(int argc, char** argv,
                       KvTierBenchOptions& opts,
                       bool& help_requested,
                       std::string& error);

std::string kv_tier_usage_text();

std::string serialize_kv_tier_report_json(const KvTierBenchReport& report);

bool parse_multi_turn_cli(int argc, char** argv,
                          MultiTurnBenchOptions& opts,
                          bool& help_requested,
                          std::string& error);

std::string multi_turn_usage_text();

std::vector<std::string> expand_multi_turn_modes(const std::string& mode);

std::vector<std::vector<int>> build_multi_turn_wave_schedule(
    int sessions, int turns_per_session, int max_conc);

std::string serialize_multi_turn_report_json(const MultiTurnBenchReport& report);

}  // namespace shelf::bench
