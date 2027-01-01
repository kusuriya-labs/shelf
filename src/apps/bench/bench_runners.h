#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/rotg4_far_lru.h>
#include <shelf/kernels/kv_types.h>
#include <shelf/models/loaded_model.h>
#include <shelf/runtime/decode_backend.h>
#include <shelf/runtime/memory_plan.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace shelf::runtime {
class TpCoordinator;
}

namespace shelf::bench {

inline bool valid_arena_gib(double gib) {
    const double bytes = gib * 1073741824.0;
    return bytes >= 1.0 && bytes < static_cast<double>(std::numeric_limits<std::size_t>::max());
}

inline bool parse_kv_cache_dtype(const std::string& raw,
                                 shelf::kernel::KVCacheDType& dtype,
                                 shelf::kernel::RotG4KVCacheFormat& rotg4_format,
                                 shelf::kernel::SrKVCacheFormat& sr_kv_format) {
    rotg4_format = shelf::kernel::RotG4KVCacheFormat{};
    sr_kv_format = shelf::kernel::SrKVCacheFormat{};
    if (raw == "bf16") {
        dtype = shelf::kernel::KVCacheDType::BF16;
        return true;
    }
    if (raw == "fp8") {
        dtype = shelf::kernel::KVCacheDType::FP8_E4M3;
        return true;
    }
    if (shelf::kernel::parse_rotg4_kv_cache_format(raw, rotg4_format)) {
        dtype = shelf::kernel::KVCacheDType::ROTG4;
        return true;
    }
    if (shelf::kernel::parse_sr_kv_cache_format(raw, sr_kv_format)) {
        dtype = shelf::kernel::KVCacheDType::SR_KV;
        return true;
    }
    return false;
}

inline bool parse_kv_cache_dtype(const std::string& raw,
                                 shelf::kernel::KVCacheDType& dtype,
                                 shelf::kernel::RotG4KVCacheFormat& rotg4_format) {
    shelf::kernel::SrKVCacheFormat unused{};
    return parse_kv_cache_dtype(raw, dtype, rotg4_format, unused);
}

template <typename Options>
Result<state::PagedKVPool> create_bench_kv_pool(
    gpu::GpuArena& arena, const Options& opts, uint32_t pages, uint32_t seq_len,
    uint32_t concurrency, uint32_t layers, uint32_t heads, uint32_t head_dim,
    kernel::KVCacheDType dtype, kernel::RotG4KVCacheFormat format,
    kernel::SrKVCacheFormat sr_kv_format = {}) {
    const auto pt = static_cast<uint32_t>(opts.page_tokens);
    if (dtype != kernel::KVCacheDType::ROTG4 || !opts.kv_vram_tokens) {
        return state::PagedKVPool::create(
            arena, pages, pt, layers, heads, head_dim, dtype, format,
            0u, 0u, state::kDefaultVramSinkTokens, sr_kv_format);
    }
    runtime::MemoryPlanInputs inputs;
    inputs.arena_capacity = arena.capacity();
    inputs.arena_used = arena.used();
    inputs.page_tokens = pt;
    inputs.num_attention_layers = layers;
    inputs.kv_heads = heads;
    inputs.head_dim = head_dim;
    inputs.dtype = dtype;
    inputs.rotg4_format = format;
    inputs.requested_context_tokens = static_cast<uint64_t>(seq_len) + 1u;
    inputs.max_concurrent_requests = concurrency;
    inputs.kv_vram_tokens = opts.kv_vram_tokens;
    inputs.kv_vram_sink_tokens = opts.kv_vram_sink_tokens;
    inputs.kv_l2_cache = opts.kv_l2_cache;
    auto budget = runtime::plan_memory_budget(inputs, runtime::MemoryTopology::Single);
    if (!budget.ok()) return budget.status();
    const auto& kv = budget.value();
    auto host_ok = runtime::check_host_kv_memory_budget(
        kv.host_pages * kv.page_bytes, runtime::read_available_host_memory_bytes());
    if (!host_ok.ok()) return host_ok;
    return state::PagedKVPool::create(
        arena, kv.physical_pages, pt, layers, heads, head_dim, dtype, format,
        kv.host_pages, kv.far_lru.enabled ? kv.far_lru.slots_per_layer : 0u, kv.vram_sink_tokens);
}

struct PpOptions {
    int prompt_tokens = 128;
    int prefill_chunk = 0;
    std::optional<bool> ple_prefetch;
    int gap_keepalive = 0;
    int gap_keepalive_flags = hipEventDisableSystemFence;
    std::string mode = "forward";
    std::vector<int> devices = {0};
    int tp = 1;
    std::string model_dir;
    int page_tokens = 16;
    std::string kv_cache_dtype = "bf16";
    shelf::kernel::RotG4KVCacheFormat rotg4_format{};
    shelf::kernel::SrKVCacheFormat sr_kv_format{};
    uint32_t kv_vram_tokens = shelf::state::kv_vram_tokens_override();
    uint32_t kv_vram_sink_tokens = shelf::state::kDefaultVramSinkTokens;
    shelf::state::FarLruConfig kv_l2_cache = shelf::state::default_kv_l2_cache_config();
    std::string rope_factor = "auto";
    double arena_gib = 0.0;
    bool arena_auto = true;
    int runs = 3;
    int warmup = 0;
    std::string tokens_file;
    int tokens_offset = 0;
    std::string output;
    std::string perf_stats_output;
    shelf::runtime::DecodeBackend decode_backend =
        shelf::runtime::DecodeBackend::Hip;
};

struct PpResult {
    int prompt_tokens = 0;
    int prefill_chunk = 0;
    std::string mode;
    std::string kv_cache_dtype;
    int page_tokens = 0;
    int runs = 0;
    int warmup = 0;
    double gpu_ms_median = 0.0;
    double gpu_ms_min = 0.0;
    double gpu_ms_p10 = 0.0;
    double gpu_ms_p90 = 0.0;
    double gpu_ms_stddev = 0.0;
    double wall_ms_median = 0.0;
    double gpu_us_per_token = 0.0;
    double wall_us_per_token = 0.0;
    double gpu_tokens_per_sec = 0.0;
    double wall_tokens_per_sec = 0.0;
    std::vector<double> run_gpu_ms;
    std::vector<double> run_wall_ms;
    std::size_t kv_reserved_bytes = 0;
    std::size_t execution_workspace_bytes = 0;
    std::size_t arena_used_bytes = 0;
    std::size_t arena_committed_bytes = 0;
};

struct TgOptions {
    std::string mode = "forward";
    int context = 128;
    int tokens = 8;
    int warmup = 0;
    bool compute_logits = true;
    std::vector<int> devices = {0};
    int tp = 1;
    std::string model_dir;
    int page_tokens = 16;
    std::string kv_cache_dtype = "bf16";
    shelf::kernel::RotG4KVCacheFormat rotg4_format{};
    shelf::kernel::SrKVCacheFormat sr_kv_format{};
    uint32_t kv_vram_tokens = shelf::state::kv_vram_tokens_override();
    uint32_t kv_vram_sink_tokens = shelf::state::kDefaultVramSinkTokens;
    shelf::state::FarLruConfig kv_l2_cache = shelf::state::default_kv_l2_cache_config();
    std::string rope_factor = "auto";
    double arena_gib = 0.0;
    bool arena_auto = true;
    std::string output;
    int prefill_chunk = 128;
    int gap_keepalive = 0;
    int gap_keepalive_flags = hipEventDisableSystemFence;
    std::string perf_stats_output;
    std::string tokens_file;
    int tokens_offset = 0;
    shelf::runtime::DecodeBackend decode_backend =
        shelf::runtime::DecodeBackend::Hip;
};

struct TgResult {
    std::string mode;
    int context = 0;
    int tokens = 0;
    int warmup = 0;
    bool compute_logits = true;
    int page_tokens = 0;
    std::string kv_cache_dtype;
    double gpu_ms = 0.0;
    double wall_ms = 0.0;
    double gpu_us_per_token = 0.0;
    double wall_us_per_token = 0.0;
    double gpu_tokens_per_sec = 0.0;
    double gpu_us_per_token_p50 = 0.0;
    double gpu_tokens_per_sec_p50 = 0.0;
    double wall_tokens_per_sec = 0.0;
    int final_position = 0;
    uint32_t kv_used_pages = 0;
    std::size_t kv_reserved_bytes = 0;
    std::size_t arena_used_bytes = 0;
    std::size_t arena_committed_bytes = 0;
    bool has_logits_summary = false;
    int logits_argmax = 0;
    float logits_max = 0.0f;
    float logits_sum = 0.0f;
    bool has_greedy_tokens = false;
    int64_t greedy_token_sum = 0;
    std::vector<int32_t> sampled_tokens;
};

struct BatchOptions {
    std::string model_dir;
    std::vector<int> devices = {0};
    int tp = 1;
    int page_tokens = 16;
    std::string kv_cache_dtype = "bf16";
    shelf::kernel::RotG4KVCacheFormat rotg4_format{};
    shelf::kernel::SrKVCacheFormat sr_kv_format{};
    uint32_t kv_vram_tokens = shelf::state::kv_vram_tokens_override();
    uint32_t kv_vram_sink_tokens = shelf::state::kDefaultVramSinkTokens;
    shelf::state::FarLruConfig kv_l2_cache = shelf::state::default_kv_l2_cache_config();
    std::string rope_factor = "auto";
    double arena_gib = 0.0;
    bool arena_auto = true;
    int prefix_tokens = 512;
    int suffix_tokens = 8;
    int max_new_tokens = 8;
    int requests = 4;
    int warmup = 0;
    int max_sched_tokens = 0;
    bool same_suffix = false;
};

struct BatchResult {
    int prefix_tokens = 0;
    int suffix_tokens = 0;
    int max_new_tokens = 0;
    int requests = 0;
    int warmup = 0;
    int max_sched_tokens = 0;
    bool same_suffix = false;
    int page_tokens = 0;
    std::string kv_cache_dtype;
    uint64_t step_tokens = 0;
    uint64_t steps = 0;
    double wall_ms = 0.0;
    double tokens_per_sec = 0.0;
    std::vector<std::vector<int32_t>> generated;
    std::size_t kv_reserved_bytes = 0;
    std::size_t arena_used_bytes = 0;
    std::size_t arena_committed_bytes = 0;
};

struct QualityOptions {
    std::string model_dir;
    std::string tokens_file;
    int context = 128;
    int score_start = 0;
    int positions = 0;
    int prefill_chunk = 2048;
    int batch_size = 1;
    int page_tokens = 16;
    std::vector<int> devices = {0};
    int tp = 1;
    double arena_gib = 0.0;
    bool arena_auto = true;
    std::string kv_cache_dtype = "bf16";
    shelf::kernel::KVCacheDType kv_dtype = shelf::kernel::KVCacheDType::BF16;
    shelf::kernel::RotG4KVCacheFormat rotg4_format{};
    shelf::kernel::SrKVCacheFormat sr_kv_format{};
    uint32_t kv_vram_tokens = shelf::state::kv_vram_tokens_override();
    uint32_t kv_vram_sink_tokens = shelf::state::kDefaultVramSinkTokens;
    shelf::state::FarLruConfig kv_l2_cache = shelf::state::default_kv_l2_cache_config();
    std::string rope_factor = "auto";
    bool dump_prefill = false;
    std::string dump_path;
    std::string compare_path;
};

struct QualityResult {
    uint32_t positions = 0;
    uint32_t context = 0;
    uint32_t batch_size = 0;
    uint32_t score_start = 0;
    uint32_t vocab = 0;
    std::string kv_cache_dtype;
    std::string dump_path;
    uint64_t dump_positions = 0;
    bool has_compare = false;
    std::string compare_path;
    double ppl_baseline = 0.0;
    double ppl_candidate = 0.0;
    double ppl_delta_pct = 0.0;
    double nll_delta_mean = 0.0;
    double kl_mean = 0.0;
    double top1_agreement = 0.0;
    double top5_overlap = 0.0;
    double logit_max_abs_delta = 0.0;
    std::size_t arena_used_bytes = 0;
    std::size_t arena_committed_bytes = 0;
};

int run_pp_loaded(const PpOptions& opts,
                  const shelf::models::LoadedModel& model,
                  shelf::gpu::GpuArena& arena,
                  hipStream_t stream,
                  FILE* out,
                  PpResult* result_out);

int run_tg_loaded(const TgOptions& opts,
                  const shelf::models::LoadedModel& model,
                  shelf::gpu::GpuArena& arena,
                  hipStream_t stream,
                  FILE* out,
                  TgResult* result_out);

int run_batch_loaded(const BatchOptions& opts,
                     const shelf::models::LoadedModel& model,
                     shelf::gpu::GpuArena& arena,
                     hipStream_t stream,
                     FILE* out,
                     BatchResult* result_out);

int run_quality_loaded(const QualityOptions& opts,
                       const shelf::models::LoadedModel& model,
                       shelf::gpu::GpuArena& arena,
                       hipStream_t stream,
                       FILE* out,
                       QualityResult* result_out);

int run_pp_loaded_tp(const PpOptions& opts,
                     shelf::runtime::TpCoordinator& tp_coordinator,
                     FILE* out,
                     PpResult* result_out);

int run_tg_loaded_tp(const TgOptions& opts,
                     shelf::runtime::TpCoordinator& tp_coordinator,
                     FILE* out,
                     TgResult* result_out);

int run_batch_loaded_tp(const BatchOptions& opts,
                        shelf::runtime::TpCoordinator& tp_coordinator,
                        FILE* out,
                        BatchResult* result_out);

int run_quality_loaded_tp(const QualityOptions& opts,
                          shelf::runtime::TpCoordinator& tp_coordinator,
                          FILE* out,
                          QualityResult* result_out);

}
