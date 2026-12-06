
#include "executor_build.h"
#include "bench_rope.h"
#include "inkling2.h"

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/gpu_memory_manager.h>
#include <shelf/runtime/execution/row_bucket.h>
#include <shelf/models/loaded_model.h>
#include <shelf/models/qwen4/exp/model.h>
#include <shelf/models/tp_rank_model.h>
#include <shelf/models/model_weights_factory.h>
#include <shelf/runtime/decode_backend.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/scheduling_types.h>
#include <shelf/models/qwen35/weights/tp_rank_model.h>
#include <shelf/runtime/tp/tensor_parallel.h>
#include <shelf/models/qwen35/weights/model_weights.h>
#include <shelf/runtime/state_types.h>
#include <shelf/core/status.h>
#include <shelf/models/qwen35/model/gdn_state_layout.h>
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include <chrono>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <future>
#include <mutex>
#include <optional>
#include <thread>

#ifdef SHELF_HAS_ROCTX
#include <rocprofiler-sdk-roctx/roctx.h>
#endif

namespace {

using shelf::bf16_t;

struct BenchOptions {
    int prompt_tokens = 128;
    int prefill_chunk = 0;
    int gap_keepalive = 0;
    int gap_keepalive_flags = hipEventDisableSystemFence;
    std::string mode = "forward";
    std::vector<int> devices = {0};
    int tp = 1;
    std::string model_dir;
    int page_tokens = 16;
    std::string kv_cache_dtype = "bf16";
    shelf::kernel::RotG4KVCacheFormat rotg4_format{};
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

void print_usage(FILE* out) {
    fprintf(out,
        "Usage: shelf-bench pp [options]\n"
        "  --prompt-tokens N            (default 128)\n"
        "  --prefill-chunk N            (default 0 = up to 8192 tokens per batch)\n"
        "  --ple-prefetch 0|1         prefetch the next PLE rows during prefill (default 1)\n"

        "  --gap-keepalive US           (default 0 = off; keep the CP awake)\n"
        "  --gap-keepalive-flags N      (default hipEventDisableSystemFence;\n"
        "                                -1 = hipEventCreate)\n"
        "  --mode forward|greedy        (default forward)\n"
        "  --device LIST                comma separated GPUs, one per --tensor-parallel rank\n"
        "                                (default 0; e.g. --device 0,2)\n"
        "  --tensor-parallel N          tensor parallel degree 1 | 2 | 4 (default 1)\n"
        "  --model-dir PATH             (required)\n"
        "  --page-tokens N              (default 16)\n"
        "  --kv-cache-dtype bf16|fp8|rotg4[:FORMAT] (default bf16; e.g. rotg4, rotg4:k4v4, rotg4:k5v4)\n"
        "  --rope-factor auto | 1 | 2 | 4 (default auto)\n"
        "  --arena-gib N                (default auto = free VRAM minus 0.8 GiB)\n"
        "  --moe-cpu                    use AVX2 cold experts (single GPU, EXL3)\n"
        "  --moe-host-experts N       routed experts per layer kept in host memory (default 0)\n"
        "  --moe-cache-swap-budget N  expert cache swap budget (default 96)\n"
        "  --moe-cache-min-gain N     minimum frequency gain to swap (default 150)\n"
        "  --moe-cache-rebalance-steps N  rebalance interval in steps (default 4)\n"
        "  --moe-cache-rebalance-routes N  rebalance interval in routes (0 = auto)\n"
        "  --moe-cache-decay N        halve expert frequency at this count (default 4096)\n"
        "  --moe-cache-log-interval N  expert cache hit-rate log interval (default 64)\n"
        "  --moe-cache-oracle 0|1     log cache oracle decisions (default 0)\n"
        "  --ple-hot-cache-gib N      pinned host block cache for PLE (default 0)\n"
        "  --ple-prefault 0|1         prefault mmap PLE table on load when RAM allows (default 1)\n"
        "  --lm-head-int8 0|1         quantize the BF16 lm head to INT8 W32 on load (default 1)\n"
        "  --pcie-frac F              share of PCIe the runtime may use (default 0.25)\n"
        "  --pcie-gbps F              assumed PCIe bandwidth in GB/s (default 25)\n"

        "  --runs N                     (default 3)\n"
        "  --warmup N                   (default 0)\n"
        "  --tokens-file PATH           PSKLDTOK corpus file used as the prompt\n"
        "  --tokens-offset N            corpus position to start the prompt (default 0)\n"
        "  --perf-stats-output PATH     (default none; per-kernel dispatch counters JSON,\n"
        "                                needs SHELF_QWEN35_PERF_STATS=1)\n"
        "  --decode-backend TYPE        hip (default)\n"

        "  --output PATH                (default none)\n");
}


static bool apply_env_u32(const std::string& raw, const char* name) {
    char* end = nullptr;
    const unsigned long value = std::strtoul(raw.c_str(), &end, 10);
    if (end == raw.c_str() || *end != '\0') {
        fprintf(stderr, "invalid value for %s\n", name);
        return false;
    }
    setenv(name, raw.c_str(), 1);
    return true;
}

static bool apply_env_double(const std::string& raw, const char* name) {
    char* end = nullptr;
    const double value = std::strtod(raw.c_str(), &end);
    if (end == raw.c_str() || *end != '\0' || value <= 0.0) {
        fprintf(stderr, "invalid value for %s\n", name);
        return false;
    }
    setenv(name, raw.c_str(), 1);
    return true;
}

static bool apply_env_string(const std::string& raw, const char* name) {
    setenv(name, raw.c_str(), 1);
    return true;
}

bool parse_int(const std::string& value, int& out) {
    size_t pos = 0;
    try {
        out = std::stoi(value, &pos);
    } catch (...) {
        return false;
    }
    return pos == value.size();
}

bool parse_double(const std::string& value, double& out) {
    size_t pos = 0;
    try {
        out = std::stod(value, &pos);
    } catch (...) {
        return false;
    }
    return pos == value.size();
}

bool parse_devices(const std::string& value, std::vector<int>& out) {
    out.clear();
    size_t start = 0;
    while (start <= value.size()) {
        size_t comma = value.find(',', start);
        std::string token = value.substr(
            start, comma == std::string::npos ? std::string::npos : comma - start);
        int device = 0;
        if (!parse_int(token, device) || device < 0) return false;
        out.push_back(device);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return !out.empty();
}

bool parse_args(int argc, char** argv, BenchOptions& opts) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        std::string key = arg;
        std::string value;
        bool has_value = false;
        size_t eq = arg.find('=');
        if (eq != std::string::npos) {
            key = arg.substr(0, eq);
            value = arg.substr(eq + 1);
            has_value = true;
        }
        auto need_value = [&]() -> std::string {
            if (has_value) return value;
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", key.c_str());
                exit(2);
            }
            ++i;
            return std::string(argv[i]);
        };
        if (key == "--prompt-tokens") {
            if (!parse_int(need_value(), opts.prompt_tokens) || opts.prompt_tokens < 1) {
                fprintf(stderr, "invalid --prompt-tokens\n");
                return false;
            }
        } else if (key == "--prefill-chunk") {
            if (!parse_int(need_value(), opts.prefill_chunk) || opts.prefill_chunk < 0) {
                fprintf(stderr, "invalid --prefill-chunk\n");
                return false;
            }
        } else if (key == "--gap-keepalive") {
            if (!parse_int(need_value(), opts.gap_keepalive) || opts.gap_keepalive < 0) {
                fprintf(stderr, "invalid --gap-keepalive\n");
                return false;
            }
        } else if (key == "--gap-keepalive-flags") {
            if (!parse_int(need_value(), opts.gap_keepalive_flags)) {
                fprintf(stderr, "invalid --gap-keepalive-flags\n");
                return false;
            }
        } else if (key == "--mode") {
            opts.mode = need_value();
        } else if (key == "--device") {
            if (!parse_devices(need_value(), opts.devices)) {
                fprintf(stderr, "invalid --device\n");
                return false;
            }
        } else if (key == "--tensor-parallel") {
            if (!parse_int(need_value(), opts.tp) ||
                (opts.tp != 1 && opts.tp != 2 && opts.tp != 4)) {
                fprintf(stderr, "--tensor-parallel must be 1, 2 or 4\n");
                return false;
            }
        } else if (key == "--model-dir") {
            opts.model_dir = need_value();
        } else if (key == "--kv-cache-dtype") {
            opts.kv_cache_dtype = need_value();
            if (opts.kv_cache_dtype != "bf16" && opts.kv_cache_dtype != "fp8" &&
                !shelf::kernel::parse_rotg4_kv_cache_format(
                    opts.kv_cache_dtype, opts.rotg4_format)) {
                fprintf(stderr, "invalid --kv-cache-dtype\n");
                return 1;
            }
        } else if (key == "--rope-factor") {
            opts.rope_factor = need_value();
            if (opts.rope_factor != "auto" && opts.rope_factor != "1" &&
                opts.rope_factor != "2" && opts.rope_factor != "4") {
                fprintf(stderr, "invalid --rope-factor (expected auto | 1 | 2 | 4)\n");
                return 1;
            }
        } else if (key == "--page-tokens") {
            if (!parse_int(need_value(), opts.page_tokens) || opts.page_tokens < 1) {
                fprintf(stderr, "invalid --page-tokens\n");
                return false;
            }
        } else if (key == "--decode-backend") {
            if (!shelf::runtime::parse_decode_backend(
                    need_value().c_str(), &opts.decode_backend)) {
                fprintf(stderr, "invalid --decode-backend\n");
                return false;
            }
        } else if (key == "--arena-gib") {
            const std::string text = need_value();
            if (text == "auto") {
                opts.arena_auto = true;
            } else if (!parse_double(text, opts.arena_gib) || opts.arena_gib <= 0.0) {
                fprintf(stderr, "invalid --arena-gib (expected N or auto)\n");
                return false;
            } else {
                opts.arena_auto = false;
            }
        } else if (key == "--runs") {
            if (!parse_int(need_value(), opts.runs) || opts.runs < 1) {
                fprintf(stderr, "invalid --runs\n");
                return false;
            }
        } else if (key == "--warmup") {
            if (!parse_int(need_value(), opts.warmup) || opts.warmup < 0) {
                fprintf(stderr, "invalid --warmup\n");
                return false;
            }
        } else if (key == "--tokens-file") {
            opts.tokens_file = need_value();
        } else if (key == "--tokens-offset") {
            if (!parse_int(need_value(), opts.tokens_offset) || opts.tokens_offset < 0) {
                fprintf(stderr, "invalid --tokens-offset\n");
                return false;
            }
        } else if (key == "--output") {
            opts.output = need_value();
        } else if (key == "--perf-stats-output") {
            opts.perf_stats_output = need_value();
        } else if (key == "--moe-cpu") {
            if (!apply_env_u32("1", "SHELF_MOE_CPU")) return false;
        } else if (key == "--moe-host-experts") {
            if (!apply_env_u32(need_value(), "SHELF_MOE_HOST_EXPERTS")) return false;
        } else if (key == "--moe-cache-swap-budget") {
            if (!apply_env_u32(need_value(), "SHELF_MOE_CACHE_SWAP_BUDGET")) return false;
        } else if (key == "--moe-cache-min-gain") {
            if (!apply_env_u32(need_value(), "SHELF_MOE_CACHE_MIN_GAIN")) return false;
        } else if (key == "--moe-cache-rebalance-steps") {
            if (!apply_env_u32(need_value(), "SHELF_MOE_CACHE_REBALANCE_STEPS")) return false;
        } else if (key == "--moe-cache-rebalance-routes") {
            if (!apply_env_u32(need_value(), "SHELF_MOE_CACHE_REBALANCE_ROUTES")) return false;
        } else if (key == "--moe-cache-oracle") {
            const std::string value = need_value();
            if (value != "0" && value != "1") {
                fprintf(stderr, "invalid --moe-cache-oracle (expected 0 or 1)\n");
                return false;
            }
            if (!apply_env_string(value, "SHELF_MOE_CACHE_ORACLE")) return false;
        } else if (key == "--moe-cache-decay") {
            if (!apply_env_u32(need_value(), "SHELF_MOE_CACHE_DECAY")) return false;
        } else if (key == "--moe-cache-log-interval") {
            if (!apply_env_u32(need_value(), "SHELF_MOE_CACHE_LOG_INTERVAL")) return false;
        } else if (key == "--ple-hot-cache-gib") {
            if (!apply_env_u32(need_value(), "SHELF_PLE_HOT_CACHE_GIB")) return false;
        } else if (key == "--ple-prefault") {
            const std::string value = need_value();
            if (value != "0" && value != "1") {
                fprintf(stderr, "invalid --ple-prefault (expected 0 or 1)\n");
                return false;
            }
            if (!apply_env_string(value, "SHELF_PLE_PREFAULT")) return false;
        } else if (key == "--lm-head-int8") {
            if (!apply_env_u32(need_value(), "SHELF_LM_HEAD_INT8")) return false;
        } else if (key == "--pcie-frac") {
            if (!apply_env_double(need_value(), "SHELF_PCIE_FRAC")) return false;
        } else if (key == "--pcie-gbps") {
            if (!apply_env_double(need_value(), "SHELF_PCIE_GBPS")) return false;
        } else if (key == "--ple-prefetch") {
            if (!apply_env_u32(need_value(), "SHELF_PLE_PREFETCH")) return false;
        } else if (key == "--help" || key == "-h") {
            print_usage(stdout);
            exit(0);
        } else {
            fprintf(stderr, "unknown option: %s\n", key.c_str());
            return false;
        }
    }
    if (opts.mode != "forward" && opts.mode != "greedy") {
        fprintf(stderr, "--mode must be forward or greedy\n");
        return false;
    }
    if (opts.model_dir.empty()) {
        fprintf(stderr, "--model-dir is required\n");
        return false;
    }
    if (opts.devices.size() != static_cast<size_t>(opts.tp)) {
        fprintf(stderr, "--device expects %d entries for --tensor-parallel %d, got %zu\n",
                opts.tp, opts.tp, opts.devices.size());
        return false;
    }
    std::vector<int> sorted_devices = opts.devices;
    std::sort(sorted_devices.begin(), sorted_devices.end());
    if (std::adjacent_find(sorted_devices.begin(), sorted_devices.end()) !=
        sorted_devices.end()) {
        fprintf(stderr, "--device entries must be unique\n");
        return false;
    }
    return true;
}

bool roctx_available() {
#ifdef SHELF_HAS_ROCTX
    return true;
#else
    return false;
#endif
}

void roctx_resume() {
#ifdef SHELF_HAS_ROCTX
    roctxProfilerResume(0);
#endif
}

void roctx_pause() {
#ifdef SHELF_HAS_ROCTX
    roctxProfilerPause(0);
#endif
}

uint32_t ceil_div(uint32_t a, uint32_t b) {
    return (a + b - 1) / b;
}

uint32_t count_attention_layers(const shelf::qwen_hybrid::QwenHybridConfig& tc) {
    return static_cast<uint32_t>(
        shelf::qwen_hybrid::count_layer_topology(tc).attention_layers);
}

std::vector<int32_t> read_token_corpus(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return {};
    char magic[8] = {};
    uint32_t version = 0;
    uint64_t count = 0;
    bool ok = std::fread(magic, 1, 8, f) == 8 && std::memcmp(magic, "PSKLDTOK", 8) == 0;
    ok = ok && std::fread(&version, 4, 1, f) == 1 && version == 1u;
    ok = ok && std::fread(&count, 8, 1, f) == 1 && count > 0u && count < (1u << 22);
    std::vector<int32_t> tokens;
    if (ok) {
        tokens.resize(static_cast<std::size_t>(count));
        ok = std::fread(tokens.data(), sizeof(int32_t), tokens.size(), f) == tokens.size();
    }
    std::fclose(f);
    if (!ok) return {};
    return tokens;
}

}  // anonymous namespace

int run_pp(int argc, char** argv) {
    BenchOptions opts;
    if (!parse_args(argc, argv, opts)) {
        print_usage(stderr);
        return 2;
    }

    const auto inkling = shelf::inkling2::probe_config(opts.model_dir);
    if (!inkling.ok()) {
        fprintf(stderr, "%s\n", inkling.status().message().c_str());
        return 1;
    }
    if (inkling.value()) {
        if (opts.tp != 1 || opts.kv_cache_dtype != "bf16" || opts.rope_factor != "auto" ||
            !opts.output.empty() || !opts.perf_stats_output.empty() || opts.prefill_chunk ||
            opts.gap_keepalive || opts.mode != "forward" || opts.page_tokens != 16) {
            fprintf(stderr, "inkling2 pp requires single GPU, BF16 KV and forward mode\n");
            return 2;
        }
        return shelf::bench::run_inkling({
            .kind = shelf::bench::InklingBench::Prefill, .model_dir = opts.model_dir,
            .tokens_file = opts.tokens_file, .device = opts.devices[0], .arena_gib = opts.arena_gib,
            .context = static_cast<std::size_t>(opts.prompt_tokens),
            .warmup = static_cast<std::size_t>(opts.warmup), .runs = static_cast<std::size_t>(opts.runs),
            .offset = static_cast<std::size_t>(opts.tokens_offset), .dump = {}, .compare = {}}, *inkling.value());
    }

    if (::shelf::runtime::semantic_timing_enabled() &&
        (opts.tp != 1 || opts.perf_stats_output.empty())) {
        fprintf(stderr, "pp semantic timing requires TP=1 and --perf-stats-output\n");
        return 2;
    }

    roctx_pause();

    hipError_t hip_err = hipSetDevice(opts.devices[0]);
    if (hip_err != hipSuccess) {
        fprintf(stderr, "hipSetDevice failed: %s\n", hipGetErrorString(hip_err));
        return 1;
    }

    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count == 0) {
        fprintf(stderr, "no GPU available\n");
        return 1;
    }
    for (int device : opts.devices) {
        if (device >= dev_count) {
            fprintf(stderr, "device %d out of range (visible devices: %d)\n",
                    device, dev_count);
            return 1;
        }
    }

    std::size_t arena_bytes = 0;
    if (opts.arena_auto) {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        const hipError_t arena_err = hipMemGetInfo(&free_bytes, &total_bytes);
        if (arena_err != hipSuccess) {
            fprintf(stderr, "hipMemGetInfo failed: %s\n", hipGetErrorString(arena_err));
            return 1;
        }
        const std::size_t margin = 820ull * 1024ull * 1024ull;
        arena_bytes = free_bytes > margin ? free_bytes - margin : free_bytes / 2u;
        if (arena_bytes == 0) {
            fprintf(stderr, "no VRAM available for the arena\n");
            return 1;
        }
        fprintf(stderr, "pp arena auto: free=%zu capacity=%zu\n", free_bytes, arena_bytes);
    } else {
        arena_bytes = static_cast<std::size_t>(opts.arena_gib * 1024.0 * 1024.0 * 1024.0);
    }

    const uint32_t required_seq_len =
        static_cast<uint32_t>(opts.prompt_tokens) + 16;
    auto rope_profile_result = shelf::bench::resolve_bench_rope_profile(
        opts.model_dir, opts.rope_factor);
    if (!rope_profile_result.ok()) {
        fprintf(stderr, "rope profile: %s\n", rope_profile_result.status().message().c_str());
        return 1;
    }
    const auto& rope_profile = rope_profile_result.value();
    if (rope_profile.has_value()) {
        const shelf::Status rope_status = shelf::bench::check_bench_rope_len(
            *rope_profile, opts.rope_factor, required_seq_len);
        if (!rope_status.ok()) {
            fprintf(stderr, "%s\n", rope_status.message().c_str());
            return 1;
        }
    }
    const uint32_t prefill_row_limit =
        shelf::runtime::row_bucket_limit(shelf::runtime::RowBucket::R8192);
    const uint32_t prompt_tokens = static_cast<uint32_t>(opts.prompt_tokens);
    const uint32_t exec_max_tokens =
        std::min(std::max(prompt_tokens, 16u), prefill_row_limit);
    if (opts.prefill_chunk == 0 && prompt_tokens > prefill_row_limit) {
        opts.prefill_chunk = static_cast<int>(prefill_row_limit);
    }

    hipStream_t stream = nullptr;
    std::unique_ptr<shelf::gpu::GpuMemoryManager> tp_memory;
    std::unique_ptr<::shelf::runtime::TpCoordinator> tp_coordinator;
    std::optional<shelf::gpu::GpuArena> tp1_arena;
    std::optional<shelf::models::LoadedModel> tp1_loaded;
    std::optional<shelf::state::SequenceSlotPool> tp1_seq_pool;
    std::optional<shelf::state::GdnStatePool> tp1_rec_pool;
    std::optional<shelf::state::PagedKVPool> tp1_kv_pool;
    std::optional<::shelf::runtime::Executor> tp1_executor;

    if (opts.tp == 1) {
        hip_err = hipStreamCreate(&stream);
        if (hip_err != hipSuccess) {
            fprintf(stderr, "hipStreamCreate failed: %s\n", hipGetErrorString(hip_err));
            return 1;
        }

        auto arena_result = shelf::gpu::GpuArena::create(opts.devices[0], arena_bytes);
        if (!arena_result.ok()) {
            fprintf(stderr, "GpuArena::create failed: %s\n", arena_result.status().message().c_str());
            return 1;
        }
        tp1_arena.emplace(arena_result.release());

        auto model_result = shelf::models::LoadedModel::load(
            opts.model_dir, *tp1_arena, stream);
        if (!model_result.ok()) {
            fprintf(stderr, "model load failed: %s\n", model_result.status().message().c_str());
            return 1;
        }
        tp1_loaded.emplace(model_result.release());

        const auto& cfg = tp1_loaded->hybrid_config();
        const uint32_t kv_heads = static_cast<uint32_t>(cfg.num_key_value_heads);
        const uint32_t head_dim = static_cast<uint32_t>(cfg.attention_head_dim);
        const uint32_t num_attn_layers = count_attention_layers(cfg);

        hip_err = hipStreamSynchronize(stream);
        if (hip_err != hipSuccess) {
            fprintf(stderr, "weight sync failed: %s\n", hipGetErrorString(hip_err));
            return 1;
        }

        const uint32_t num_pages = ceil_div(required_seq_len, static_cast<uint32_t>(opts.page_tokens)) + 1;

        auto seq_pool_result =
            shelf::state::SequenceSlotPool::create(*tp1_arena, 1, num_pages);
        if (!seq_pool_result.ok()) {
            fprintf(stderr, "SequenceSlotPool::create failed: %s\n",
                seq_pool_result.status().message().c_str());
            return 1;
        }
        tp1_seq_pool.emplace(seq_pool_result.release());

        auto rec_pool_result = shelf::state::GdnStatePool::create(
            *tp1_arena, 1, shelf::qwen35::make_qwen35_gdn_state_layout(cfg));
        if (!rec_pool_result.ok()) {
            fprintf(stderr, "GdnStatePool::create failed: %s\n",
                rec_pool_result.status().message().c_str());
            return 1;
        }
        tp1_rec_pool.emplace(rec_pool_result.release());

        const bool rotg4 = shelf::kernel::parse_rotg4_kv_cache_format(
            opts.kv_cache_dtype, opts.rotg4_format);
        const auto kv_dtype = rotg4 ? shelf::kernel::KVCacheDType::ROTG4
            : opts.kv_cache_dtype == "fp8" ? shelf::kernel::KVCacheDType::FP8_E4M3
                                             : shelf::kernel::KVCacheDType::BF16;
        auto kv_pool_result = shelf::state::PagedKVPool::create(
            *tp1_arena, num_pages, static_cast<uint32_t>(opts.page_tokens),
            num_attn_layers, kv_heads, head_dim, kv_dtype, opts.rotg4_format);
        if (!kv_pool_result.ok()) {
            fprintf(stderr, "PagedKVPool::create failed: %s\n",
                kv_pool_result.status().message().c_str());
            return 1;
        }
        tp1_kv_pool.emplace(kv_pool_result.release());

        ::shelf::runtime::ExecutorConfig exec_config;
        exec_config.max_batch_rows = exec_max_tokens;
        exec_config.max_scheduled_requests = 1;
        exec_config.max_context_tokens = required_seq_len;
        exec_config.backend = opts.decode_backend;
        if (rope_profile.has_value()) exec_config.rope_profile = *rope_profile;

        auto exec_result = shelf_bench::build_executor(*tp1_loaded, 
            *tp1_seq_pool, *tp1_rec_pool, *tp1_kv_pool, *tp1_arena, exec_config);
        if (!exec_result.ok()) {
            fprintf(stderr, "create_executor failed: %s\n", exec_result.status().message().c_str());
            return 1;
        }
        tp1_executor.emplace(exec_result.release());
    } else {
        ::shelf::runtime::TpCoordinatorConfig tp_cfg;
        tp_cfg.model_dir = opts.model_dir;
        tp_cfg.devices = opts.devices;
        tp_cfg.max_batch_rows = exec_max_tokens;
        tp_cfg.max_scheduled_requests = 1;
        tp_cfg.max_seq_len = required_seq_len;
        tp_cfg.page_tokens = static_cast<uint32_t>(opts.page_tokens);
        const bool tp_rotg4 = shelf::kernel::parse_rotg4_kv_cache_format(
            opts.kv_cache_dtype, opts.rotg4_format);
        tp_cfg.kv_cache_dtype = tp_rotg4
                                    ? shelf::kernel::KVCacheDType::ROTG4
                                    : opts.kv_cache_dtype == "fp8"
                                          ? shelf::kernel::KVCacheDType::FP8_E4M3
                                          : shelf::kernel::KVCacheDType::BF16;
        tp_cfg.rotg4_kv_format = opts.rotg4_format;
        if (rope_profile.has_value()) tp_cfg.rope_profile = *rope_profile;
        auto memory_result = shelf::gpu::GpuMemoryManager::create(opts.devices, arena_bytes);
        if (!memory_result.ok()) {
            fprintf(stderr, "GpuMemoryManager::create failed: %s\n",
                    memory_result.status().message().c_str());
            return 1;
        }
        tp_memory = std::make_unique<shelf::gpu::GpuMemoryManager>(memory_result.release());
        tp_cfg.memory = tp_memory.get();
        tp_cfg.working_set_reserve_bytes = 0;
        shelf::Status sel = shelf::models::select_tp_rank_model(tp_cfg);
        if (!sel.ok()) {
            fprintf(stderr, "tensor parallel rank model: %s\n", sel.message().c_str());
            return 1;
        }
        auto tp_result = ::shelf::runtime::TpCoordinator::create(tp_cfg);
        if (!tp_result.ok()) {
            fprintf(stderr, "TpCoordinator::create failed: %s\n",
                tp_result.status().message().c_str());
            return 1;
        }
        tp_coordinator = tp_result.release();
        stream = tp_coordinator->rank(0).stream();
    }

    const std::size_t vocab_size =
        tp1_loaded
            ? tp1_loaded->hybrid_config().vocab_size
            : shelf::models::rank_hybrid_config(tp_coordinator->rank(0).rank_model())->vocab_size;
    auto& seq_pool = tp_coordinator ? tp_coordinator->rank(0).sequence_pool() : *tp1_seq_pool;
    auto& rec_pool = tp_coordinator ? tp_coordinator->rank(0).gdn_pool() : *tp1_rec_pool;
    auto& kv_pool = tp_coordinator ? tp_coordinator->rank(0).kv_pool() : *tp1_kv_pool;
    auto& executor = tp_coordinator ? tp_coordinator->rank(0).executor() : *tp1_executor;

    const int32_t token_id = 1;
    if (token_id < 0 || static_cast<std::size_t>(token_id) >= vocab_size) {
        fprintf(stderr, "token_id out of vocab range: vocab_size=%zu\n", vocab_size);
        return 1;
    }

    int32_t* prompt_tokens_host = nullptr;
    hip_err = hipHostAlloc(&prompt_tokens_host, sizeof(int32_t) * required_seq_len, hipHostMallocMapped);
    if (hip_err != hipSuccess) {
        fprintf(stderr, "hipHostAlloc failed: %s\n", hipGetErrorString(hip_err));
        return 1;
    }
    for (int i = 0; i < static_cast<int>(required_seq_len); ++i) {
        prompt_tokens_host[i] = token_id;
    }
    if (!opts.tokens_file.empty()) {
        const std::vector<int32_t> corpus = read_token_corpus(opts.tokens_file);
        if (corpus.empty()) {
            fprintf(stderr, "failed to read token corpus: %s\n", opts.tokens_file.c_str());
            return 1;
        }
        if (static_cast<std::size_t>(opts.tokens_offset) + prompt_tokens > corpus.size()) {
            fprintf(stderr, "tokens-offset %d + prompt %u exceeds corpus size %zu\n",
                    opts.tokens_offset, prompt_tokens, corpus.size());
            return 1;
        }
        for (uint32_t i = 0; i < prompt_tokens; ++i) {
            const int32_t token = corpus[static_cast<std::size_t>(opts.tokens_offset) + i];
            if (token < 0 || static_cast<std::size_t>(token) >= vocab_size) {
                fprintf(stderr, "corpus token %d out of vocab range: vocab_size=%zu\n",
                        token, vocab_size);
                return 1;
            }
            prompt_tokens_host[i] = token;
        }
    }

    struct PlePrefetchWorker {
        const shelf::qwen_backbone::PleTable* table = nullptr;
        std::thread worker;
        std::mutex mutex;
        std::condition_variable cv;
        struct Job {
            std::vector<int32_t> prefix_tail;
            std::vector<int32_t> tokens;
            std::shared_ptr<std::promise<std::vector<bf16_t>>> promise;
        };
        std::optional<Job> job;
        bool stop = false;

        explicit PlePrefetchWorker(const shelf::qwen_backbone::PleTable* t) : table(t) {
            worker = std::thread([this] {
                while (true) {
                    Job local;
                    {
                        std::unique_lock<std::mutex> lock(mutex);
                        cv.wait(lock, [this] { return stop || job.has_value(); });
                        if (stop && !job.has_value()) return;
                        local = std::move(job.value());
                        job.reset();
                    }
                    auto result =
                        table->gather_bf16_stateless(local.prefix_tail, local.tokens);
                    if (result.ok()) {
                        local.promise->set_value(std::move(result.value()));
                    } else {
                        local.promise->set_exception(std::make_exception_ptr(
                            std::runtime_error(result.status().message())));
                    }
                }
            });
        }
        ~PlePrefetchWorker() {
            {
                std::lock_guard<std::mutex> lock(mutex);
                stop = true;
            }
            cv.notify_all();
            if (worker.joinable()) worker.join();
        }
        std::future<std::vector<bf16_t>> submit(std::vector<int32_t> prefix_tail,
                                                std::vector<int32_t> tokens) {
            auto promise = std::make_shared<std::promise<std::vector<bf16_t>>>();
            auto future = promise->get_future();
            {
                std::lock_guard<std::mutex> lock(mutex);
                job = Job{std::move(prefix_tail), std::move(tokens), promise};
            }
            cv.notify_all();
            return future;
        }
    };

    const char* ple_prefetch_env = std::getenv("SHELF_PLE_PREFETCH");
    const bool ple_prefetch_on =
        ple_prefetch_env != nullptr && ple_prefetch_env[0] != '0';
    std::optional<PlePrefetchWorker> ple_worker;
    if (ple_prefetch_on) {
        const auto* model = tp1_loaded ? tp1_loaded->qwen4exp_model()
                                       : shelf::models::as_model_tp_rank(tp_coordinator->rank(0).rank_model())->qwen4exp_model();
        if (model != nullptr && model->ple_table() != nullptr) {
            ple_worker.emplace(model->ple_table().get());
            fprintf(stderr, "PLE_PREFETCH enabled (one-chunk-ahead worker)\n");
        } else {
            fprintf(stderr, "PLE_PREFETCH requested but no PLE table found; "
                            "falling back to synchronous gather\n");
        }
    }

    hipEvent_t start_event = nullptr;
    hipEvent_t stop_event = nullptr;
    hip_err = hipEventCreate(&start_event);
    if (hip_err != hipSuccess) {
        fprintf(stderr, "hipEventCreate failed: %s\n", hipGetErrorString(hip_err));
        return 1;
    }
    hip_err = hipEventCreate(&stop_event);
    if (hip_err != hipSuccess) {
        fprintf(stderr, "hipEventCreate failed: %s\n", hipGetErrorString(hip_err));
        return 1;
    }

    std::vector<double> gpu_times_ms;
    std::vector<double> wall_times_ms;
    gpu_times_ms.reserve(static_cast<size_t>(opts.runs));
    wall_times_ms.reserve(static_cast<size_t>(opts.runs));

    const bool host_timing = std::getenv("SHELF_PP_HOST_TIMING") != nullptr;
    auto run_once = [&](int run, bool measured) -> int {
        const auto setup_start = host_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto seq_result = shelf::state::create_paged_sequence_state(
            seq_pool, rec_pool, kv_pool, required_seq_len, stream);
        if (!seq_result.ok()) {
            fprintf(stderr, "run %d create_paged_sequence_state failed: %s\n", run, seq_result.status().message().c_str());
            return 1;
        }
        shelf::state::PagedSequenceState seq = seq_result.release();

        if (tp_coordinator != nullptr) {
            auto mirror_st = tp_coordinator->on_sequence_created(seq);
            if (!mirror_st.ok()) {
                fprintf(stderr, "run %d tp sequence mirror create failed: %s\n", run,
                        mirror_st.message().c_str());
                return 1;
            }
        }

        const uint32_t total_tokens = static_cast<uint32_t>(opts.prompt_tokens);
        const uint32_t chunk = (opts.prefill_chunk > 0)
            ? std::min<uint32_t>(static_cast<uint32_t>(opts.prefill_chunk), total_tokens)
            : total_tokens;

        hip_err = hipStreamSynchronize(stream);
        if (hip_err != hipSuccess) {
            fprintf(stderr, "run %d setup sync failed: %s\n", run, hipGetErrorString(hip_err));
            return 1;
        }

        if (host_timing && measured)
            fprintf(stderr, "PP_HOST run=%d setup_ms=%.3f\n", run,
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - setup_start).count());
        roctx_resume();

        auto wall_start = std::chrono::high_resolution_clock::now();
        hip_err = hipEventRecord(start_event, stream);
        if (hip_err != hipSuccess) {
            fprintf(stderr, "hipEventRecord failed: %s\n", hipGetErrorString(hip_err));
            return 1;
        }

        std::future<std::vector<bf16_t>> ple_future;
        std::vector<bf16_t> ple_current;
        if (ple_worker.has_value()) {
            const uint32_t first_len = std::min(chunk, total_tokens);
            std::vector<int32_t> tokens(prompt_tokens_host, prompt_tokens_host + first_len);
            ple_future = ple_worker->submit({}, std::move(tokens));
        }
        for (uint32_t processed = 0; processed < total_tokens;) {
            const uint32_t chunk_len = std::min(chunk, total_tokens - processed);
            const bool last = processed + chunk_len == total_tokens;
            if (ple_worker.has_value()) {
                ple_current = ple_future.get();
                const uint32_t next_processed = processed + chunk_len;
                if (next_processed < total_tokens) {
                    const uint32_t next_len =
                        std::min(chunk, total_tokens - next_processed);
                    const uint32_t tail = std::min<uint32_t>(2u, next_processed);
                    std::vector<int32_t> prefix_tail(
                        prompt_tokens_host + next_processed - tail,
                        prompt_tokens_host + next_processed);
                    std::vector<int32_t> tokens(
                        prompt_tokens_host + next_processed,
                        prompt_tokens_host + next_processed + next_len);
                    ple_future =
                        ple_worker->submit(std::move(prefix_tail), std::move(tokens));
                }
            }
            ::shelf::runtime::ScheduledRequest req;
            req.sequence = &seq; req.handle = seq.request_handle();
            req.execution_class = shelf::runtime::ExecutionClass::PREFILL;
            req.token_begin = 0;
            req.num_tokens = chunk_len;
            req.prefix_tokens = seq.position;
            req.compute_logits = last;
            req.sample = last && opts.mode == "greedy";
            std::vector<::shelf::runtime::ScheduledRequest> reqs = {req};
            ::shelf::runtime::ScheduledBatch batch;
            batch.sampled_ids_only = tp_coordinator != nullptr && req.sample;
            batch.token_ids = prompt_tokens_host + processed;
            batch.requests = reqs;
            batch.num_tokens = chunk_len;
            batch.num_requests = 1;
            batch.num_decode_requests = 0;
            batch.num_verify_requests = 0;
            batch.num_prefill_requests = 1;
            const auto submit_start = host_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            ::shelf::runtime::ExecuteBatchOptions single_options;
            std::vector<::shelf::runtime::ExecuteBatchOptions> per_rank_options;
            if (ple_worker.has_value()) {
                single_options.prepared_external_input = ple_current.data();
                single_options.prepared_external_input_rows = chunk_len;
                if (tp_coordinator != nullptr) {
                    per_rank_options.assign(
                        static_cast<std::size_t>(tp_coordinator->tp_size()),
                        single_options);
                }
            }
            auto st = [&]() -> shelf::Result<::shelf::runtime::BatchExecutionOutput> {
                if (tp_coordinator != nullptr)
                    return tp_coordinator->on_execute(
                        batch, per_rank_options.empty() ? nullptr
                                                       : per_rank_options.data());
                return ::shelf::runtime::execute_batch(executor, batch, stream,
                                                    single_options);
            }();
            if (host_timing && measured)
                fprintf(stderr, "PP_HOST run=%d begin=%u rows=%u execute_ms=%.3f\n", run, processed, chunk_len,
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - submit_start).count());
            if (!st.ok()) {
                fprintf(stderr, "execute_batch failed at %u: %s\n", processed,
                        st.status().message().c_str());
                return 1;
            }
            ::shelf::runtime::BatchExecutionOutput out = std::move(st.release());
            (void)out;
            processed += chunk_len;
        }

        hip_err = hipEventRecord(stop_event, stream);
        if (hip_err != hipSuccess) {
            fprintf(stderr, "hipEventRecord failed: %s\n", hipGetErrorString(hip_err));
            return 1;
        }
        const auto wait_start = host_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        hip_err = hipEventSynchronize(stop_event);
        if (hip_err != hipSuccess) {
            fprintf(stderr, "hipEventSynchronize failed: %s\n", hipGetErrorString(hip_err));
            return 1;
        }

        auto wall_stop = std::chrono::high_resolution_clock::now();
        if (host_timing && measured)
            fprintf(stderr, "PP_HOST run=%d final_wait_ms=%.3f\n", run,
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wait_start).count());

        roctx_pause();

        float gpu_ms = 0.0f;
        hip_err = hipEventElapsedTime(&gpu_ms, start_event, stop_event);
        if (hip_err != hipSuccess) {
            fprintf(stderr, "hipEventElapsedTime failed: %s\n", hipGetErrorString(hip_err));
            return 1;
        }

        if (measured) {
            const double wall_ms =
                std::chrono::duration<double, std::milli>(wall_stop - wall_start).count();
            gpu_times_ms.push_back(static_cast<double>(gpu_ms));
            wall_times_ms.push_back(wall_ms);
        }

        if (tp_coordinator != nullptr) {
            auto mirror_st = tp_coordinator->on_sequence_released(seq);
            if (!mirror_st.ok()) {
                fprintf(stderr, "run %d tp sequence mirror release failed: %s\n", run,
                        mirror_st.message().c_str());
                return 1;
            }
        }
        auto release_st = shelf::state::release_paged_sequence_state(seq, stream);
        if (!release_st.ok()) {
            fprintf(stderr, "run %d release_paged_sequence_state failed: %s\n", run, release_st.message().c_str());
            return 1;
        }
        return 0;
    };

    std::atomic<bool> keepalive_stop{false};
    hipStream_t keepalive_stream = nullptr;
    hipEvent_t keepalive_event = nullptr;
    std::thread keepalive_thread;
    if (opts.gap_keepalive > 0) {
        if (hipStreamCreate(&keepalive_stream) != hipSuccess) {
            fprintf(stderr, "keepalive hipStreamCreate failed\n");
            return 1;
        }
        const hipError_t ev_err = (opts.gap_keepalive_flags >= 0)
            ? hipEventCreateWithFlags(&keepalive_event,
                                      static_cast<unsigned>(opts.gap_keepalive_flags))
            : hipEventCreate(&keepalive_event);
        if (ev_err != hipSuccess) {
            fprintf(stderr, "keepalive event create failed: %s\n", hipGetErrorString(ev_err));
            return 1;
        }
        const int interval = opts.gap_keepalive;
        keepalive_thread = std::thread([&] {
            while (!keepalive_stop.load(std::memory_order_relaxed)) {
                const hipError_t ka_err = hipEventRecord(keepalive_event, keepalive_stream);
                (void)ka_err;
                std::this_thread::sleep_for(std::chrono::microseconds(interval));
            }
        });
    }

    for (int run = 0; run < opts.warmup; ++run) {
        if (run_once(run, false) != 0) return 1;
    }

    ::shelf::runtime::perf_stats_reset();
    if (::shelf::runtime::semantic_timing_enabled())
        ::shelf::runtime::semantic_timing_begin(stream, 65536);
    for (int run = 0; run < opts.runs; ++run) {
        if (run_once(run, true) != 0) return 1;
    }
    if (!opts.perf_stats_output.empty()) {
        ::shelf::runtime::perf_stats_dump(opts.perf_stats_output.c_str(), 0u);
        if (::shelf::runtime::semantic_timing_enabled()) {
            const auto slash = opts.perf_stats_output.find_last_of('/');
            const std::string path = (slash == std::string::npos ? std::string() :
                opts.perf_stats_output.substr(0, slash + 1)) + "semantic_timing.csv";
            ::shelf::runtime::semantic_timing_end(stream, path.c_str());
        }
    }

    if (opts.gap_keepalive > 0) {
        keepalive_stop.store(true, std::memory_order_relaxed);
        keepalive_thread.join();
        hipError_t ka_err = hipStreamSynchronize(keepalive_stream);
        ka_err = hipEventDestroy(keepalive_event);
        ka_err = hipStreamDestroy(keepalive_stream);
        (void)ka_err;
    }

    hip_err = hipHostFree(prompt_tokens_host);
    if (hip_err != hipSuccess) {
        fprintf(stderr, "hipHostFree failed: %s\n", hipGetErrorString(hip_err));
        return 1;
    }

    if (gpu_times_ms.empty()) {
        fprintf(stderr, "no valid measurements collected\n");
        return 1;
    }

    auto median = [](std::vector<double> v) -> double {
        std::sort(v.begin(), v.end());
        const size_t n = v.size();
        if (n == 0) return 0.0;
        if (n % 2 == 1) return v[n / 2];
        return (v[n / 2 - 1] + v[n / 2]) * 0.5;
    };

    auto percentile = [](std::vector<double> v, double p) -> double {
        std::sort(v.begin(), v.end());
        const size_t n = v.size();
        if (n == 0) return 0.0;
        double idx = p * static_cast<double>(n - 1);
        size_t lo = static_cast<size_t>(idx);
        size_t hi = lo + 1 < n ? lo + 1 : lo;
        double frac = idx - static_cast<double>(lo);
        return v[lo] * (1.0 - frac) + v[hi] * frac;
    };

    auto stddev = [](const std::vector<double>& v, double mean) -> double {
        if (v.size() < 2) return 0.0;
        double acc = 0.0;
        for (double x : v) {
            double d = x - mean;
            acc += d * d;
        }
        return std::sqrt(acc / static_cast<double>(v.size() - 1));
    };

    const double median_gpu_ms = median(gpu_times_ms);
    const double median_wall_ms = median(wall_times_ms);
    const double min_gpu_ms = gpu_times_ms.empty() ? 0.0 : *std::min_element(gpu_times_ms.begin(), gpu_times_ms.end());
    const double p10_gpu_ms = percentile(gpu_times_ms, 0.10);
    const double p90_gpu_ms = percentile(gpu_times_ms, 0.90);
    const double stddev_gpu_ms = stddev(gpu_times_ms, median_gpu_ms);

    const double median_gpu_us_per_token = median_gpu_ms * 1000.0 / static_cast<double>(opts.prompt_tokens);
    const double median_wall_us_per_token = median_wall_ms * 1000.0 / static_cast<double>(opts.prompt_tokens);
    const double median_gpu_tokens_per_sec =
        static_cast<double>(opts.prompt_tokens) / (median_gpu_ms / 1000.0);
    const double median_wall_tokens_per_sec =
        static_cast<double>(opts.prompt_tokens) / (median_wall_ms / 1000.0);

    const std::size_t kv_reserved_bytes = kv_pool.reserved_bytes();
    const auto& rank0_arena = tp_coordinator ? tp_coordinator->rank(0).arena() : *tp1_arena;

    const int roctx_enabled = roctx_available() ? 1 : 0;

    printf("Shelf Prefill Benchmark\n");
    printf("\n");
    {
        std::string device_list;
        for (size_t i = 0; i < opts.devices.size(); ++i) {
            if (i > 0) device_list += ",";
            device_list += std::to_string(opts.devices[i]);
        }
        printf("device=%s\n", device_list.c_str());
    }
    printf("tp=%d\n", opts.tp);
    printf("mode=%s\n", opts.mode.c_str());
    printf("prompt_tokens=%d\n", opts.prompt_tokens);
    printf("page_tokens=%d\n", opts.page_tokens);
    printf("runs=%d\n", opts.runs);
    printf("warmup=%d\n", opts.warmup);
    printf("\n");
    printf("gpu_ms_median=%.4f\n", median_gpu_ms);
    printf("gpu_ms_min=%.4f\n", min_gpu_ms);
    printf("gpu_ms_p10=%.4f\n", p10_gpu_ms);
    printf("gpu_ms_p90=%.4f\n", p90_gpu_ms);
    printf("gpu_ms_stddev=%.4f\n", stddev_gpu_ms);
    printf("wall_ms_median=%.4f\n", median_wall_ms);
    printf("gpu_us_per_token=%.2f\n", median_gpu_us_per_token);
    printf("wall_us_per_token=%.2f\n", median_wall_us_per_token);
    printf("gpu_tokens_per_sec=%.2f\n", median_gpu_tokens_per_sec);
    printf("wall_tokens_per_sec=%.2f\n", median_wall_tokens_per_sec);
    printf("\n");
    printf("kv_reserved_bytes=%zu\n", kv_reserved_bytes);
    printf("execution_workspace_bytes=%zu\n", executor.execution_workspace.allocation_bytes());
    printf("rank0_arena_used_bytes=%zu\n", rank0_arena.used());
    printf("rank0_arena_committed_bytes=%zu\n", rank0_arena.committed());
    printf("roctx=%s\n", roctx_enabled ? "enabled" : "disabled");
    printf("\n");
    printf("run_detail:\n");
    for (int i = 0; i < opts.runs; ++i) {
        const double run_gpu_us_per_token =
            gpu_times_ms[i] * 1000.0 / static_cast<double>(opts.prompt_tokens);
        const double run_wall_us_per_token =
            wall_times_ms[i] * 1000.0 / static_cast<double>(opts.prompt_tokens);
        const double run_gpu_tokens_per_sec =
            static_cast<double>(opts.prompt_tokens) / (gpu_times_ms[i] / 1000.0);
        const double run_wall_tokens_per_sec =
            static_cast<double>(opts.prompt_tokens) / (wall_times_ms[i] / 1000.0);
        printf("  run=%d gpu_ms=%.4f wall_ms=%.4f gpu_us_per_token=%.2f wall_us_per_token=%.2f "
               "gpu_tokens_per_sec=%.2f wall_tokens_per_sec=%.2f\n",
               i, gpu_times_ms[i], wall_times_ms[i], run_gpu_us_per_token, run_wall_us_per_token,
               run_gpu_tokens_per_sec, run_wall_tokens_per_sec);
    }

    if (!opts.output.empty()) {
        FILE* out = fopen(opts.output.c_str(), "a");
        if (out == nullptr) {
            fprintf(stderr, "cannot open output file: %s\n", opts.output.c_str());
            return 1;
        }
        if (ftell(out) == 0) {
            fprintf(out,
                "schema_version,device,mode,prompt_tokens,page_tokens,runs,warmup,"
                "gpu_elapsed_ms_median,wall_elapsed_ms_median,"
                "gpu_ms_min,gpu_ms_p10,gpu_ms_p90,gpu_ms_stddev,"
                "gpu_us_per_token,wall_us_per_token,gpu_tokens_per_sec,"
                "wall_tokens_per_sec,kv_reserved_bytes,roctx_enabled,tp\n");
        }
        fprintf(out,
            "6,%d,%s,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f,%.2f,%.2f,%.2f,%zu,%d,%d\n",
            opts.devices[0],
            opts.mode.c_str(),
            opts.prompt_tokens,
            opts.page_tokens,
            opts.runs,
            opts.warmup,
            median_gpu_ms,
            median_wall_ms,
            min_gpu_ms,
            p10_gpu_ms,
            p90_gpu_ms,
            stddev_gpu_ms,
            median_gpu_us_per_token,
            median_wall_us_per_token,
            median_gpu_tokens_per_sec,
            median_wall_tokens_per_sec,
            kv_reserved_bytes,
            roctx_enabled,
            opts.tp);
        fclose(out);
    }

    hip_err = hipEventDestroy(start_event);
    if (hip_err != hipSuccess) {
        fprintf(stderr, "hipEventDestroy failed: %s\n", hipGetErrorString(hip_err));
        return 1;
    }
    hip_err = hipEventDestroy(stop_event);
    if (hip_err != hipSuccess) {
        fprintf(stderr, "hipEventDestroy failed: %s\n", hipGetErrorString(hip_err));
        return 1;
    }

    if (tp_coordinator != nullptr) {
        for (int r = 0; r < tp_coordinator->tp_size(); ++r) {
            auto rank_shutdown = tp_coordinator->rank(r).arena().shutdown();
            if (!rank_shutdown.ok()) {
                fprintf(stderr, "rank %d arena shutdown failed: %s\n", r,
                        rank_shutdown.message().c_str());
                return 1;
            }
        }
    } else {
        auto shutdown_st = tp1_arena->shutdown();
        if (!shutdown_st.ok()) {
            fprintf(stderr, "arena shutdown failed: %s\n", shutdown_st.message().c_str());
            return 1;
        }
    }

    return 0;
}
