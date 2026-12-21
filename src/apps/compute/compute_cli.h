#pragma once

#include <shelf/core/runtime_tuning.h>
#include <shelf/core/status.h>
#include <shelf/components/prefix/prefix_retention.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/rotg4_far_lru.h>
#include <shelf/io/token_ids.h>
#include <shelf/models/model_policy.h>
#include <shelf/runtime/loop_gate.h>
#include <shelf/inference/scheduling/sampling_params.h>
#include <shelf/inference/scheduling/scheduled_batch.h>
#include <shelf/inference/scheduling/schedule_plan.h>
#include <shelf/inference/scheduling/kv_capacity_manager.h>
#include <shelf/inference/scheduling/kv_banker.h>
#include <shelf/components/spec/speculative_budget.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace shelf::app {

struct ComputeOptions {
    std::string model_dir;
    std::string input_ids_file;
    unsigned long max_new_tokens = 32;
    unsigned long max_seq_len = 0;
    bool max_seq_len_auto = true;
    double arena_gib = 16.0;
    bool arena_gib_auto = true;
    unsigned long page_tokens = 16;
    unsigned long max_concurrent_requests = 4;
    unsigned long max_num_batched_tokens = 2048;
    unsigned long prefill_chunk = 512;
    bool prefill_chunk_set = false;
    unsigned long prefill_decode_interval = 1;
    std::vector<int> devices = {0};
    unsigned long tp = 1;
    bool tp_explicit = false;
    bool parallel_auto = false;
    bool resolve_parallel_only = false;
    std::string kv_cache_dtype = "auto";
    bool kv_cache_dtype_auto = true;
    unsigned long kv_vram_tokens = shelf::state::kv_vram_tokens_override();
    shelf::state::FarLruConfig kv_l2_cache = shelf::state::default_kv_l2_cache_config();
    bool kv_l2_cache_set = false;
    std::string dump_logits_path;
    std::string hidden_taps;
    bool serve_stdio = false;
    shelf::scheduling::SamplingConfig sampling;
    std::string dflash2_model_dir;
    unsigned long dflash2_drafts = 7;
    bool dflash2_adaptive = true;
    bool dflash2_adaptive_set = false;
    bool no_dflash2_adaptive_set = false;
    unsigned long dflash2_max_sessions = 0;
    bool dflash2_tree = false;
    unsigned long dflash2_tree_budget = 0;
    bool dflash2_tree_budget_auto = false;
    bool dflash2_tree_budget_explicit = false;
    shelf::models::MtpMode mtp_mode = shelf::models::MtpMode::Auto;
    bool mtp = false;
    bool mtp_auto = false;
    unsigned long mtp_drafts = 0;
    bool mtp_drafts_explicit = false;
    bool mtp_drafts_zero = false;
    unsigned long spec_verify_budget = 0;
    shelf::runtime::SpecBudgetPolicy spec_budget_policy =
        shelf::runtime::SpecBudgetPolicy::Auto;
    bool ngram = false;
    bool ngram_cache = false;
    bool no_ngram = false;
    bool vision = false;
    bool no_vision = false;
    std::string vision_device;
    int prefix_cache_enabled = 1;
    unsigned long prefix_cache_max_entries = 0;
    shelf::inference::prefix::PrefixCachePolicy prefix_cache_policy =
        shelf::inference::prefix::PrefixCachePolicy::Geometric;
    unsigned long prefix_cache_save_interval = 4096;
    std::string kv_tier_dir;
    unsigned long working_set_reserve_gib = 0;
    std::string rope_factor = "auto";
    std::string loop_adapter;
    unsigned long loop_depth = 0;
    bool ja_langmix_guard = false;
    std::string logit_bias_file;
    shelf::core::RuntimeTuning tuning{};
};

inline constexpr int kComputeParseOk = 0;
inline constexpr int kComputeParseHelp = 1;
inline constexpr int kComputeParseError = 2;

inline bool compute_ngram_enabled(const ComputeOptions& opt) {
    return opt.ngram || (opt.mtp && !opt.no_ngram && opt.tp == 1);
}

inline bool compute_dflash_enabled(const ComputeOptions& opt) {
    return !opt.dflash2_model_dir.empty();
}

inline bool compute_vision_enabled(const ComputeOptions& opt) {
    if (opt.no_vision) return false;
    if (opt.vision) return true;
    const char* enable_env = std::getenv("SHELF_VISION");
    return enable_env != nullptr && std::strcmp(enable_env, "1") == 0;
}

inline bool compute_vision_cpu_enabled(const ComputeOptions& opt) {
    if (!opt.vision_device.empty()) return opt.vision_device == "cpu";
    const char* device_env = std::getenv("SHELF_VISION_DEVICE");
    return device_env != nullptr && std::strcmp(device_env, "cpu") == 0;
}

void compute_usage(const char* prog, bool all = false);

int parse_compute_options(int argc, char** argv, ComputeOptions& opt);

int resolve_compute_parallel_options(ComputeOptions& opt);

int validate_compute_options(const ComputeOptions& opt);

int resolve_compute_defaults(ComputeOptions& opt,
                             const shelf::models::ResolvedModelOptions& resolved,
                             std::string* error_out = nullptr);

int resolve_compute_default_options(ComputeOptions& opt,
                                    shelf::models::ModelRuntimeRequest& requested_out,
                                    shelf::models::ResolvedModelOptions& resolved_out,
                                    std::string* error_out = nullptr);

std::string format_kv_cache_dtype(shelf::kernel::KVCacheDType dtype,
                                  const shelf::kernel::RotG4KVCacheFormat& format);

using ::shelf::io::read_input_ids;

std::size_t safetensors_dir_bytes(const std::string& dir);

}  // namespace shelf::app
