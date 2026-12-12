#include "atomic_output.h"
#include "bench_executor_config.h"
#include "bench_runners.h"
#include "executor_build.h"
#include "bench_rope.h"
#include "inkling2.h"

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/gpu_memory_manager.h>
#include <shelf/models/loaded_model.h>
#include <shelf/models/model_descriptor.h>
#include <shelf/models/model_weights_factory.h>
#include <shelf/models/tp_rank_model.h>
#include <shelf/runtime/decode_backend.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/scheduling_types.h>
#include <shelf/models/qwen35/weights/tp_rank_model.h>
#include <shelf/runtime/tp/tensor_parallel.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/models/qwen35/weights/model_weights.h>
#include <shelf/runtime/state_types.h>
#include <shelf/core/status.h>
#include <shelf/core/gpu/cleanup.h>
#include <shelf/models/qwen35/model/gdn_state_layout.h>
#include <shelf/runtime/loop_gate.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#ifdef SHELF_HAS_ROCTX
#include <rocprofiler-sdk-roctx/roctx.h>
#endif

namespace {

using shelf::bench::TgOptions;
using shelf::bench::TgResult;

void print_usage(FILE* out) {
    fprintf(out,
        "Usage: shelf-bench tg [options]\n"
        "  --mode forward|greedy        (default forward)\n"
        "  --context N                  (default 128)\n"
        "  --tokens N                   (default 8)\n"
        "  --prefill-chunk N            (default 128)\n"
        "  --warmup N                   (default 0)\n"
        "  --compute-logits 0|1         (default 1)\n"
        "  --device LIST                comma separated GPUs, one per tensor-parallel *\n"
        "                                expert-parallel rank (default 0; e.g. --device 0,2)\n"
        "  --tensor-parallel N          tensor parallel degree 1 | 2 | 4 (default 1)\n"
        "  --expert-parallel N          expert parallel degree 1 | 2 | 4 (default 1, alias --ep)\n"
        "  --backbone-tp N              backbone TP degree within EP stage 0 | 1 | 2 (default 0 = auto)\n"
        "  --model-dir PATH             (required)\n"
        "  --page-tokens N              (default 16)\n"
        "  --kv-cache-dtype bf16|fp8|rotg4[:FORMAT]  (default bf16; e.g. rotg4, rotg4:k4v4, rotg4:k5v4)\n"
        "  --kv-vram-tokens N         cap RotG4 VRAM KV tokens and offload older pages to Host L2 (default 0)\n"
        "  --kv-vram-sink-tokens N    leading sink tokens kept resident in VRAM (default 512)\n"
        "  --kv-l2-cache-mb MODE      far VRAM 8-way LRU cache: auto | 0 | N (default auto)\n"
        "  --rope-factor auto | 1 | 2 | 4  (default auto)\n"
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

        "  --output PATH                (default none)\n"
        "  --gap-keepalive US           (default 0 = off; keep the CP awake)\n"
        "  --gap-keepalive-flags N      (default hipEventDisableSystemFence;\n"
        "                                -1 = hipEventCreate)\n"
        "  --perf-stats-output PATH     (default none; per-kernel dispatch counters JSON, needs SHELF_QWEN35_PERF_STATS=1)\n"
        "  --tokens-file PATH           PSKLDTOK corpus file used as the context\n"
        "  --tokens-offset N            corpus position to start the context (default 0)\n"
        "  --decode-backend TYPE        hip (default)\n"
        "  --loop-adapter PATH          retrofitted looped Qwen adapter safetensors or directory\n"
        "  --loop-depth T               recurrent middle-layer loop passes T >= 1\n"
        "  --loop-gate MODE             LoopCD-Hidden gate: think | always | off (default think)\n"
        "  --loop-cd-alpha F            LoopCD-Hidden extrapolation alpha (< 0 = auto)\n"
        );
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

bool parse_bool(const std::string& value, bool& out) {
    if (value == "1" || value == "true" || value == "yes") {
        out = true;
        return true;
    }
    if (value == "0" || value == "false" || value == "no") {
        out = false;
        return true;
    }
    return false;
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

bool parse_args(int argc, char** argv, TgOptions& opts) {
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
        if (key == "--mode") {
            opts.mode = need_value();
        } else if (key == "--context") {
            if (!parse_int(need_value(), opts.context) || opts.context < 0) {
                fprintf(stderr, "invalid --context\n");
                return false;
            }
        } else if (key == "--tokens") {
            if (!parse_int(need_value(), opts.tokens) || opts.tokens < 1) {
                fprintf(stderr, "invalid --tokens\n");
                return false;
            }
        } else if (key == "--prefill-chunk") {
            if (!parse_int(need_value(), opts.prefill_chunk) || opts.prefill_chunk < 1) {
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
        } else if (key == "--warmup") {
            if (!parse_int(need_value(), opts.warmup) || opts.warmup < 0) {
                fprintf(stderr, "invalid --warmup\n");
                return false;
            }
        } else if (key == "--compute-logits") {
            if (!parse_bool(need_value(), opts.compute_logits)) {
                fprintf(stderr, "invalid --compute-logits\n");
                return false;
            }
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
        } else if (key == "--expert-parallel" || key == "--ep") {
            if (!parse_int(need_value(), opts.ep) ||
                (opts.ep != 1 && opts.ep != 2 && opts.ep != 4)) {
                fprintf(stderr, "--expert-parallel must be 1, 2 or 4\n");
                return false;
            }
        } else if (key == "--backbone-tp") {
            if (!parse_int(need_value(), opts.backbone_tp) ||
                (opts.backbone_tp != 0 && opts.backbone_tp != 1 && opts.backbone_tp != 2)) {
                fprintf(stderr, "--backbone-tp must be 0, 1 or 2\n");
                return false;
            }
        } else if (key == "--model-dir") {
            opts.model_dir = need_value();
        } else if (key == "--page-tokens") {
            if (!parse_int(need_value(), opts.page_tokens) || opts.page_tokens < 1) {
                fprintf(stderr, "invalid --page-tokens\n");
                return false;
            }
        } else if (key == "--kv-cache-dtype") {
            opts.kv_cache_dtype = need_value();
            shelf::kernel::KVCacheDType parsed = shelf::kernel::KVCacheDType::BF16;
            if (!shelf::bench::parse_kv_cache_dtype(
                    opts.kv_cache_dtype, parsed, opts.rotg4_format)) {
                fprintf(stderr, "invalid --kv-cache-dtype\n");
                return false;
            }
        } else if (key == "--kv-vram-tokens") {
            int val = 0;
            if (!parse_int(need_value(), val) || val < 0) {
                fprintf(stderr, "invalid --kv-vram-tokens\n");
                return false;
            }
            opts.kv_vram_tokens = static_cast<uint32_t>(val);
        } else if (key == "--kv-vram-sink-tokens") {
            int val = 0;
            if (!parse_int(need_value(), val) || val < 0 ||
                static_cast<uint32_t>(val) >= shelf::state::kDefaultVramSinkTokens) {
                fprintf(stderr, "invalid --kv-vram-sink-tokens\n");
                return false;
            }
            opts.kv_vram_sink_tokens = static_cast<uint32_t>(val);
        } else if (key == "--kv-l2-cache-mb") {
            const std::string raw = need_value();
            if (!shelf::state::parse_kv_l2_cache_mb(raw.c_str(), opts.kv_l2_cache)) {
                fprintf(stderr, "invalid --kv-l2-cache-mb\n");
                return false;
            }
        } else if (key == "--rope-factor") {
            opts.rope_factor = need_value();
            if (opts.rope_factor != "auto" && opts.rope_factor != "1" &&
                opts.rope_factor != "2" && opts.rope_factor != "4") {
                fprintf(stderr, "invalid --rope-factor (expected auto | 1 | 2 | 4)\n");
                return false;
            }
        } else if (key == "--arena-gib") {
            const std::string text = need_value();
            if (text == "auto") {
                opts.arena_auto = true;
            } else if (!parse_double(text, opts.arena_gib) || !shelf::bench::valid_arena_gib(opts.arena_gib)) {
                fprintf(stderr, "invalid --arena-gib (expected N or auto)\n");
                return false;
            } else {
                opts.arena_auto = false;
            }
        } else if (key == "--decode-backend") {
            if (!shelf::runtime::parse_decode_backend(
                    need_value().c_str(), &opts.decode_backend)) {
                fprintf(stderr, "invalid --decode-backend\n");
                return false;
            }
        } else if (key == "--loop-adapter") {
            opts.loop_adapter = need_value();
        } else if (key == "--loop-depth") {
            if (!parse_int(need_value(), opts.loop_depth) || opts.loop_depth <= 0 || opts.loop_depth > 32) {
                fprintf(stderr, "invalid --loop-depth (expected 1..32)\n");
                return false;
            }
        } else if (key == "--loop-gate") {
            opts.loop_gate = need_value();
            shelf::runtime::LoopGateMode parsed_gate = shelf::runtime::LoopGateMode::Think;
            if (!shelf::runtime::parse_loop_gate_mode(opts.loop_gate, parsed_gate)) {
                fprintf(stderr, "invalid --loop-gate (expected think, always, or off)\n");
                return false;
            }
        } else if (key == "--loop-cd-alpha") {
            if (!parse_double(need_value(), opts.loop_cd_alpha) || !std::isfinite(opts.loop_cd_alpha) ||
                opts.loop_cd_alpha > 2.0 || !std::isfinite(static_cast<float>(opts.loop_cd_alpha))) {
                fprintf(stderr, "invalid --loop-cd-alpha\n");
                return false;
            }
        } else if (key == "--output") {
            opts.output = need_value();
        } else if (key == "--perf-stats-output") {
            opts.perf_stats_output = need_value();
        } else if (key == "--tokens-file") {
            opts.tokens_file = need_value();
        } else if (key == "--tokens-offset") {
            if (!parse_int(need_value(), opts.tokens_offset) || opts.tokens_offset < 0) {
                fprintf(stderr, "invalid --tokens-offset\n");
                return false;
            }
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
            const std::string v = need_value();
            if (v != "0" && v != "1") {
                fprintf(stderr, "invalid --moe-cache-oracle (expected 0 or 1)\n");
                return false;
            }
            if (!apply_env_string(v, "SHELF_MOE_CACHE_ORACLE")) return false;
        } else if (key == "--moe-cache-decay") {
            if (!apply_env_u32(need_value(), "SHELF_MOE_CACHE_DECAY")) return false;
        } else if (key == "--moe-cache-log-interval") {
            if (!apply_env_u32(need_value(), "SHELF_MOE_CACHE_LOG_INTERVAL")) return false;
        } else if (key == "--ple-hot-cache-gib") {
            if (!apply_env_u32(need_value(), "SHELF_PLE_HOT_CACHE_GIB")) return false;
        } else if (key == "--ple-prefault") {
            const std::string v = need_value();
            if (v != "0" && v != "1") {
                fprintf(stderr, "invalid --ple-prefault (expected 0 or 1)\n");
                return false;
            }
            if (!apply_env_string(v, "SHELF_PLE_PREFAULT")) return false;
        } else if (key == "--lm-head-int8") {
            if (!apply_env_u32(need_value(), "SHELF_LM_HEAD_INT8")) return false;
        } else if (key == "--pcie-frac") {
            if (!apply_env_double(need_value(), "SHELF_PCIE_FRAC")) return false;
        } else if (key == "--pcie-gbps") {
            if (!apply_env_double(need_value(), "SHELF_PCIE_GBPS")) return false;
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
    if (opts.mode == "greedy" && !opts.compute_logits) {
        fprintf(stderr, "greedy mode requires --compute-logits 1\n");
        return false;
    }
    if (opts.model_dir.empty()) {
        fprintf(stderr, "--model-dir is required\n");
        return false;
    }
    if (opts.backbone_tp > 1 && (opts.tp != 1 || opts.ep <= 1 || (opts.ep % opts.backbone_tp) != 0)) {
        fprintf(stderr, "--backbone-tp > 1 requires --tensor-parallel 1 and --expert-parallel divisible by --backbone-tp\n");
        return false;
    }
    const std::size_t parallel_width =
        static_cast<std::size_t>(opts.tp) * static_cast<std::size_t>(opts.ep);
    if (opts.devices.size() != parallel_width) {
        fprintf(stderr,
                "--device expects %zu entries for tensor-parallel %d * expert-parallel %d, "
                "got %zu\n",
                parallel_width, opts.tp, opts.ep, opts.devices.size());
        return false;
    }
    std::vector<int> sorted_devices = opts.devices;
    std::sort(sorted_devices.begin(), sorted_devices.end());
    if (std::adjacent_find(sorted_devices.begin(), sorted_devices.end()) !=
        sorted_devices.end()) {
        fprintf(stderr, "--device entries must be unique\n");
        return false;
    }
    if (opts.loop_depth > 1 && opts.loop_adapter.empty()) {
        fprintf(stderr, "--loop-depth > 1 requires --loop-adapter\n");
        return false;
    }
    if (!opts.loop_adapter.empty() && (opts.tp != 1 || opts.ep != 1)) {
        fprintf(stderr, "--loop-adapter requires --tensor-parallel 1 and --expert-parallel 1\n");
        return false;
    }
    if (opts.loop_depth == 0) {
        opts.loop_depth = opts.loop_adapter.empty() ? 1 : 2;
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

void roctx_range_push(const char* name) {
#ifdef SHELF_HAS_ROCTX
    roctxRangePush(name);
#else
    (void)name;
#endif
}

void roctx_range_pop() {
#ifdef SHELF_HAS_ROCTX
    roctxRangePop();
#endif
}

void dump_decode_stats(const std::string& out, hipStream_t stream, uint32_t tokens) {
    if (out.empty()) return;
    ::shelf::runtime::perf_stats_dump(out.c_str(), tokens);
    if (::shelf::runtime::semantic_timing_enabled()) {
        std::string sem_path = out;
        const std::string::size_type slash = sem_path.find_last_of('/');
        sem_path = (slash != std::string::npos) ? sem_path.substr(0, slash + 1) + "semantic_timing.csv"
                                                : "semantic_timing.csv";
        ::shelf::runtime::semantic_timing_end(stream, sem_path.c_str());
    }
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

struct PreparedTgPlan {
    std::optional<::shelf::runtime::EffectiveRopeProfile> rope_profile;
    ::shelf::runtime::ExecutorConfig exec_config;
    uint32_t required_seq_len = 0;
    uint32_t num_pages = 0;
    shelf::kernel::KVCacheDType kv_dtype = shelf::kernel::KVCacheDType::BF16;
    shelf::kernel::RotG4KVCacheFormat rotg4_format{};
};

int prepare_tg_plan(const TgOptions& opts, PreparedTgPlan& plan) {
    if (!shelf::bench::parse_kv_cache_dtype(opts.kv_cache_dtype, plan.kv_dtype, plan.rotg4_format)) {
        fprintf(stderr, "invalid --kv-cache-dtype: %s\n", opts.kv_cache_dtype.c_str());
        return 2;
    }
    auto rope_profile_result = shelf::bench::resolve_bench_rope_profile(
        opts.model_dir, opts.rope_factor);
    if (!rope_profile_result.ok()) {
        fprintf(stderr, "rope profile: %s\n", rope_profile_result.status().message().c_str());
        return 1;
    }
    plan.rope_profile = rope_profile_result.release();
    auto config_result = shelf::bench::make_tg_executor_config(
        opts.prefill_chunk, opts.tokens, opts.warmup, opts.context,
        opts.decode_backend, plan.rope_profile);
    if (!config_result.ok()) {
        fprintf(stderr, "%s\n", config_result.status().message().c_str());
        return 2;
    }
    plan.exec_config = config_result.release();
    plan.required_seq_len = plan.exec_config.max_context_tokens;
    plan.num_pages =
        ceil_div(plan.required_seq_len, static_cast<uint32_t>(opts.page_tokens)) + 1u;
    if (plan.rope_profile.has_value()) {
        const shelf::Status rope_status = shelf::bench::check_bench_rope_len(
            *plan.rope_profile, opts.rope_factor, plan.required_seq_len);
        if (!rope_status.ok()) {
            fprintf(stderr, "%s\n", rope_status.message().c_str());
            return 1;
        }
    }
    shelf::runtime::LoopGateMode gate_mode = shelf::runtime::LoopGateMode::Think;
    (void)shelf::runtime::parse_loop_gate_mode(opts.loop_gate, gate_mode);
    const uint32_t eff_depth =
        static_cast<uint32_t>(opts.loop_depth == 0 ? (opts.loop_adapter.empty() ? 1 : 2)
                                                   : opts.loop_depth);
    plan.exec_config.loop_depth = eff_depth;
    plan.exec_config.loop_gate = gate_mode;
    plan.exec_config.loop_cd_alpha = shelf::runtime::resolve_effective_loop_cd_alpha(
        eff_depth, gate_mode, static_cast<float>(opts.loop_cd_alpha));
    return 0;
}

int run_tg_with_runtime(const TgOptions& opts,
                        const PreparedTgPlan& plan,
                        const shelf::qwen_hybrid::QwenHybridConfig& tc,
                        shelf::state::SequenceSlotPool& seq_pool,
                        shelf::state::GdnStatePool& rec_pool,
                        shelf::state::PagedKVPool& kv_pool,
                        ::shelf::runtime::Executor& executor,
                        const shelf::gpu::GpuArena& rank0_arena,
                        ::shelf::runtime::TpCoordinator* tp_coordinator,
                        hipStream_t stream,
                        FILE* out,
                        TgResult* result_out) {
    const uint32_t vocab_size = static_cast<uint32_t>(tc.vocab_size);

    struct StatsOnExit {
        const std::string& out_path;
        hipStream_t stream;
        bool fired = false;
        ~StatsOnExit() {
            if (fired || out_path.empty()) return;
            dump_decode_stats(out_path, stream, 0u);
            std::fprintf(stderr, "decode counters written for the failed run: %s\n",
                         out_path.c_str());
        }
    } stats_on_exit{opts.perf_stats_output, stream};

    auto seq_result = shelf::state::create_paged_sequence_state(
        seq_pool, rec_pool, kv_pool, plan.required_seq_len, stream);
    if (!seq_result.ok()) {
        fprintf(stderr, "create_paged_sequence_state failed: %s\n",
                seq_result.status().message().c_str());
        return 1;
    }
    shelf::state::PagedSequenceState seq = seq_result.release();
    bool seq_released = false;
    auto cleanup_seq = [&]() -> int {
        if (seq_released) return 0;
        seq_released = true;
        int err = 0;
        if (tp_coordinator != nullptr) {
            shelf::Status mirror_st = tp_coordinator->on_sequence_released(seq);
            if (!mirror_st.ok()) {
                fprintf(stderr, "tp sequence mirror release failed: %s\n",
                        mirror_st.message().c_str());
                err = 1;
            }
        }
        auto release_st = shelf::state::release_paged_sequence_state(seq, stream);
        if (!release_st.ok()) {
            fprintf(stderr, "release_paged_sequence_state failed: %s\n",
                    release_st.message().c_str());
            err = 1;
        }
        return err;
    };

    if (tp_coordinator != nullptr) {
        shelf::Status mirror_status = tp_coordinator->on_sequence_created(seq);
        if (!mirror_status.ok()) {
            fprintf(stderr, "tp sequence mirror failed: %s\n",
                    mirror_status.message().c_str());
            (void)cleanup_seq();
            return 1;
        }
    }

    auto run_batch = [&](const ::shelf::runtime::ScheduledBatch& batch)
        -> shelf::Result<::shelf::runtime::BatchExecutionOutput> {
        if (tp_coordinator != nullptr) return tp_coordinator->on_execute(batch);
        return ::shelf::runtime::execute_batch(executor, batch, stream);
    };

    int32_t token_id = 1;
    if (token_id < 0 || static_cast<std::size_t>(token_id) >= vocab_size) {
        fprintf(stderr, "token_id out of vocab range: vocab_size=%zu\n",
                static_cast<std::size_t>(vocab_size));
        (void)cleanup_seq();
        return 1;
    }

    std::vector<int32_t> context_tokens(static_cast<std::size_t>(opts.context), token_id);
    if (!opts.tokens_file.empty()) {
        context_tokens = read_token_corpus(opts.tokens_file);
        if (context_tokens.empty()) {
            fprintf(stderr, "failed to read token corpus: %s\n", opts.tokens_file.c_str());
            (void)cleanup_seq();
            return 1;
        }
        if (static_cast<std::size_t>(opts.tokens_offset) >= context_tokens.size()) {
            fprintf(stderr, "tokens-offset %d >= corpus size %zu\n",
                    opts.tokens_offset, context_tokens.size());
            (void)cleanup_seq();
            return 1;
        }
        if (static_cast<std::size_t>(opts.tokens_offset) + static_cast<std::size_t>(opts.context)
            > context_tokens.size()) {
            fprintf(stderr, "tokens-offset %d + context %d exceeds corpus size %zu\n",
                    opts.tokens_offset, opts.context, context_tokens.size());
            (void)cleanup_seq();
            return 1;
        }
        context_tokens.erase(
            context_tokens.begin(),
            context_tokens.begin() + static_cast<std::size_t>(opts.tokens_offset));
        context_tokens.resize(static_cast<std::size_t>(opts.context));
        for (int32_t t : context_tokens) {
            if (t < 0 || static_cast<std::size_t>(t) >= vocab_size) {
                fprintf(stderr, "corpus token %d out of vocab range: vocab_size=%zu\n",
                        t, static_cast<std::size_t>(vocab_size));
                (void)cleanup_seq();
                return 1;
            }
        }
    }

    const uint32_t chunk = std::min<uint32_t>(
        static_cast<uint32_t>(opts.prefill_chunk), plan.exec_config.max_batch_rows);
    uint32_t processed = 0;
    while (processed < static_cast<uint32_t>(opts.context)) {
        const uint32_t chunk_len = std::min(chunk, static_cast<uint32_t>(opts.context) - processed);
        ::shelf::runtime::ScheduledRequest req;
        req.sequence = &seq; req.handle = seq.request_handle();
        req.execution_class = shelf::runtime::ExecutionClass::PREFILL;
        req.token_begin = 0;
        req.num_tokens = chunk_len;
        req.prefix_tokens = seq.position;
        req.compute_logits = false;
        req.sample = false;
        std::vector<::shelf::runtime::ScheduledRequest> reqs = {req};
        ::shelf::runtime::ScheduledBatch batch;
        batch.token_ids = context_tokens.data() + processed;
        batch.requests = reqs;
        batch.num_tokens = chunk_len;
        batch.num_requests = 1;
        batch.num_decode_requests = 0;
        batch.num_verify_requests = 0;
        batch.num_prefill_requests = 1;
        auto st = run_batch(batch);
        if (!st.ok()) {
            fprintf(stderr, "context population failed at %u: %s\n", processed,
                    st.status().message().c_str());
            (void)cleanup_seq();
            return 1;
        }
        (void)st.release();
        processed += chunk_len;
    }

    hipError_t hip_err = hipStreamSynchronize(stream);
    if (hip_err != hipSuccess) {
        fprintf(stderr, "context sync failed: %s\n", hipGetErrorString(hip_err));
        (void)cleanup_seq();
        return 1;
    }

    auto run_decode_step = [&](bool compute_logits, bool sample) -> shelf::Status {
        std::vector<int32_t> token_ids = {token_id};
        ::shelf::runtime::ScheduledRequest req;
        req.sequence = &seq; req.handle = seq.request_handle();
        req.execution_class = shelf::runtime::ExecutionClass::DECODE;
        req.token_begin = 0;
        req.num_tokens = 1;
        req.prefix_tokens = seq.position;
        req.compute_logits = compute_logits;
        req.sample = sample;
        std::vector<::shelf::runtime::ScheduledRequest> reqs = {req};
        ::shelf::runtime::ScheduledBatch batch;
        batch.token_ids = token_ids.data();
        batch.requests = reqs;
        batch.num_tokens = 1;
        batch.num_requests = 1;
        batch.num_decode_requests = 1;
        batch.num_verify_requests = 0;
        batch.num_prefill_requests = 0;
        auto res = run_batch(batch);
        if (!res.ok()) return res.status();
        (void)res.release();
        return shelf::Status::make_ok();
    };

    for (int i = 0; i < opts.warmup; ++i) {
        auto st = run_decode_step(false, false);
        if (!st.ok()) {
            fprintf(stderr, "warmup forward failed at %d: %s\n", i, st.message().c_str());
            (void)cleanup_seq();
            return 1;
        }
    }

    hip_err = hipStreamSynchronize(stream);
    if (hip_err != hipSuccess) {
        fprintf(stderr, "warmup sync failed: %s\n", hipGetErrorString(hip_err));
        (void)cleanup_seq();
        return 1;
    }

    hipEvent_t start_event = nullptr;
    hipEvent_t stop_event = nullptr;
    hip_err = hipEventCreate(&start_event);
    if (hip_err != hipSuccess) {
        fprintf(stderr, "hipEventCreate failed: %s\n", hipGetErrorString(hip_err));
        (void)cleanup_seq();
        return 1;
    }
    hip_err = hipEventCreate(&stop_event);
    if (hip_err != hipSuccess) {
        (void)hipEventDestroy(start_event);
        fprintf(stderr, "hipEventCreate failed: %s\n", hipGetErrorString(hip_err));
        (void)cleanup_seq();
        return 1;
    }

    std::vector<hipEvent_t> token_start_events(static_cast<std::size_t>(opts.tokens), nullptr);
    std::vector<hipEvent_t> token_stop_events(static_cast<std::size_t>(opts.tokens), nullptr);
    auto destroy_all_events = [&]() {
        for (hipEvent_t& ev : token_start_events) {
            if (ev != nullptr) {
                shelf::gpu::discard_cleanup_result(hipEventDestroy(ev));
                ev = nullptr;
            }
        }
        for (hipEvent_t& ev : token_stop_events) {
            if (ev != nullptr) {
                shelf::gpu::discard_cleanup_result(hipEventDestroy(ev));
                ev = nullptr;
            }
        }
        if (start_event != nullptr) {
            shelf::gpu::discard_cleanup_result(hipEventDestroy(start_event));
            start_event = nullptr;
        }
        if (stop_event != nullptr) {
            shelf::gpu::discard_cleanup_result(hipEventDestroy(stop_event));
            stop_event = nullptr;
        }
    };

    for (int i = 0; i < opts.tokens; ++i) {
        if (hipEventCreate(&token_start_events[static_cast<std::size_t>(i)]) != hipSuccess ||
            hipEventCreate(&token_stop_events[static_cast<std::size_t>(i)]) != hipSuccess) {
            fprintf(stderr, "per-token event create failed\n");
            destroy_all_events();
            (void)cleanup_seq();
            return 1;
        }
    }

    roctx_resume();
    ::shelf::runtime::perf_stats_reset();
    if (::shelf::runtime::semantic_timing_enabled())
        ::shelf::runtime::semantic_timing_begin(stream, 8192);
    roctx_range_push("SHELF_TG_MEASURED_DECODE");

    std::atomic<bool> keepalive_stop{false};
    hipStream_t keepalive_stream = nullptr;
    hipEvent_t keepalive_event = nullptr;
    std::thread keepalive_thread;
    auto stop_keepalive = [&]() {
        if (keepalive_thread.joinable()) {
            keepalive_stop.store(true, std::memory_order_relaxed);
            keepalive_thread.join();
        }
        if (keepalive_stream != nullptr) {
            (void)hipStreamSynchronize(keepalive_stream);
        }
        if (keepalive_event != nullptr) {
            (void)hipEventDestroy(keepalive_event);
            keepalive_event = nullptr;
        }
        if (keepalive_stream != nullptr) {
            (void)hipStreamDestroy(keepalive_stream);
            keepalive_stream = nullptr;
        }
    };
    if (opts.gap_keepalive > 0) {
        if (hipStreamCreate(&keepalive_stream) != hipSuccess) {
            fprintf(stderr, "keepalive hipStreamCreate failed\n");
            roctx_range_pop();
            roctx_pause();
            destroy_all_events();
            (void)cleanup_seq();
            return 1;
        }
        const hipError_t ev_err = (opts.gap_keepalive_flags >= 0)
            ? hipEventCreateWithFlags(&keepalive_event,
                                      static_cast<unsigned>(opts.gap_keepalive_flags))
            : hipEventCreate(&keepalive_event);
        if (ev_err != hipSuccess) {
            stop_keepalive();
            roctx_range_pop();
            roctx_pause();
            destroy_all_events();
            (void)cleanup_seq();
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

    auto abort_measured = [&]() -> int {
        stop_keepalive();
        roctx_range_pop();
        roctx_pause();
        destroy_all_events();
        (void)cleanup_seq();
        return 1;
    };

    auto wall_start = std::chrono::high_resolution_clock::now();
    hip_err = hipEventRecord(start_event, stream);
    if (hip_err != hipSuccess) {
        fprintf(stderr, "hipEventRecord failed: %s\n", hipGetErrorString(hip_err));
        return abort_measured();
    }

    bool has_logits_summary = false;
    int logits_argmax = 0;
    float logits_max = 0.0f;
    float logits_sum = 0.0f;
    bool has_greedy_tokens = false;
    int64_t greedy_token_sum = 0;
    std::vector<int32_t> sampled_tokens;

    if (opts.mode == "forward") {
        ::shelf::runtime::BatchExecutionOutput last_out;
        for (int i = 0; i < opts.tokens; ++i) {
            hip_err = hipEventRecord(token_start_events[static_cast<std::size_t>(i)], stream);
            if (hip_err != hipSuccess) {
                fprintf(stderr, "hipEventRecord failed at %d: %s\n", i,
                        hipGetErrorString(hip_err));
                return abort_measured();
            }
            std::vector<int32_t> token_ids = {token_id};
            ::shelf::runtime::ScheduledRequest req;
            req.sequence = &seq; req.handle = seq.request_handle();
            req.execution_class = shelf::runtime::ExecutionClass::DECODE;
            req.token_begin = 0;
            req.num_tokens = 1;
            req.prefix_tokens = seq.position;
            req.compute_logits = opts.compute_logits;
            req.sample = false;
            std::vector<::shelf::runtime::ScheduledRequest> reqs = {req};
            ::shelf::runtime::ScheduledBatch batch;
            batch.token_ids = token_ids.data();
            batch.requests = reqs;
            batch.num_tokens = 1;
            batch.num_requests = 1;
            batch.num_decode_requests = 1;
            batch.num_verify_requests = 0;
            batch.num_prefill_requests = 0;
            auto res = run_batch(batch);
            if (!res.ok()) {
                fprintf(stderr, "forward failed at %d: %s\n", i, res.status().message().c_str());
                return abort_measured();
            }
            last_out = std::move(res.release());
            hip_err = hipEventRecord(token_stop_events[static_cast<std::size_t>(i)], stream);
            if (hip_err != hipSuccess) {
                fprintf(stderr, "hipEventRecord failed at %d: %s\n", i,
                        hipGetErrorString(hip_err));
                return abort_measured();
            }
        }
        hip_err = hipEventRecord(stop_event, stream);
        if (hip_err != hipSuccess) {
            fprintf(stderr, "hipEventRecord failed: %s\n", hipGetErrorString(hip_err));
            return abort_measured();
        }
        hip_err = hipEventSynchronize(stop_event);
        if (hip_err != hipSuccess) {
            fprintf(stderr, "hipEventSynchronize failed: %s\n", hipGetErrorString(hip_err));
            return abort_measured();
        }
        if (opts.compute_logits && last_out.num_outputs == 1) {
            std::vector<float> logits(vocab_size);
            hip_err = hipMemcpy(logits.data(), last_out.logits.data<float>(),
                                vocab_size * sizeof(float), hipMemcpyDeviceToHost);
            if (hip_err != hipSuccess) {
                fprintf(stderr, "logits copy failed: %s\n", hipGetErrorString(hip_err));
                return abort_measured();
            }
            int argmax = 0;
            float maxv = logits[0];
            float sum = 0.0f;
            for (std::size_t v = 0; v < vocab_size; ++v) {
                sum += logits[v];
                if (logits[v] > maxv) { maxv = logits[v]; argmax = static_cast<int>(v); }
            }
            has_logits_summary = true;
            logits_argmax = argmax;
            logits_max = maxv;
            logits_sum = sum;
            if (out != nullptr) {
                fprintf(out, "LOGITS argmax=%d max=%.6f sum=%.3f\n", argmax, maxv, sum);
            }
            if (!opts.output.empty()) {
                shelf::bench::AtomicOutput output;
                FILE* file = output.open(opts.output);
                if (!file || std::fwrite(logits.data(), sizeof(float), vocab_size, file) != vocab_size ||
                    !output.commit()) {
                    fprintf(stderr, "failed to write logits: %s\n", opts.output.c_str());
                    return abort_measured();
                }
            }
        }
    } else {
        has_greedy_tokens = true;
        sampled_tokens.reserve(static_cast<std::size_t>(opts.tokens));
        for (int i = 0; i < opts.tokens; ++i) {
            hip_err = hipEventRecord(token_start_events[static_cast<std::size_t>(i)], stream);
            if (hip_err != hipSuccess) {
                fprintf(stderr, "hipEventRecord failed at %d: %s\n", i,
                        hipGetErrorString(hip_err));
                return abort_measured();
            }
            std::vector<int32_t> token_ids = {token_id};
            ::shelf::runtime::ScheduledRequest req;
            req.sequence = &seq; req.handle = seq.request_handle();
            req.execution_class = shelf::runtime::ExecutionClass::DECODE;
            req.token_begin = 0;
            req.num_tokens = 1;
            req.prefix_tokens = seq.position;
            req.compute_logits = true;
            req.sample = true;
            std::vector<::shelf::runtime::ScheduledRequest> reqs = {req};
            ::shelf::runtime::ScheduledBatch batch;
            batch.sampled_ids_only = tp_coordinator != nullptr;
            batch.token_ids = token_ids.data();
            batch.requests = reqs;
            batch.num_tokens = 1;
            batch.num_requests = 1;
            batch.num_decode_requests = 1;
            batch.num_verify_requests = 0;
            batch.num_prefill_requests = 0;
            auto res = run_batch(batch);
            if (!res.ok()) {
                fprintf(stderr, "greedy forward failed at %d: %s\n", i, res.status().message().c_str());
                return abort_measured();
            }
            ::shelf::runtime::BatchExecutionOutput batch_out = std::move(res.release());
            if (batch_out.num_outputs != 1) {
                fprintf(stderr, "greedy: expected 1 output, got %u\n", batch_out.num_outputs);
                return abort_measured();
            }
            int32_t sampled = -1;
            hip_err = hipMemcpy(&sampled, batch_out.sampled_tokens.data<int32_t>(),
                                sizeof(int32_t), hipMemcpyDeviceToHost);
            if (hip_err != hipSuccess) {
                fprintf(stderr, "greedy sample copy failed at %d: %s\n", i, hipGetErrorString(hip_err));
                return abort_measured();
            }
            hip_err = hipStreamSynchronize(stream);
            if (hip_err != hipSuccess) {
                fprintf(stderr, "greedy sync failed at %d: %s\n", i, hipGetErrorString(hip_err));
                return abort_measured();
            }
            token_id = sampled;
            sampled_tokens.push_back(sampled);
            greedy_token_sum += sampled;
            hip_err = hipEventRecord(token_stop_events[static_cast<std::size_t>(i)], stream);
            if (hip_err != hipSuccess) {
                fprintf(stderr, "hipEventRecord failed at %d: %s\n", i,
                        hipGetErrorString(hip_err));
                return abort_measured();
            }
        }
        if (out != nullptr) {
            fprintf(out, "GREEDY_TOKEN_SUM=%lld\n", static_cast<long long>(greedy_token_sum));
            fprintf(out, "GREEDY_FIRST_TOKENS=");
            for (std::size_t i = 0; i < sampled_tokens.size() && i < 8; ++i) {
                if (i > 0) fprintf(out, ",");
                fprintf(out, "%d", sampled_tokens[i]);
            }
            fprintf(out, "\n");
        }
        hip_err = hipEventRecord(stop_event, stream);
        if (hip_err != hipSuccess) {
            fprintf(stderr, "hipEventRecord failed: %s\n", hipGetErrorString(hip_err));
            return abort_measured();
        }
        hip_err = hipEventSynchronize(stop_event);
        if (hip_err != hipSuccess) {
            fprintf(stderr, "hipEventSynchronize failed: %s\n", hipGetErrorString(hip_err));
            return abort_measured();
        }
    }

    auto wall_stop = std::chrono::high_resolution_clock::now();

    stats_on_exit.fired = true;
    dump_decode_stats(opts.perf_stats_output, stream, static_cast<uint32_t>(opts.tokens));
    stop_keepalive();

    roctx_range_pop();
    roctx_pause();

    float gpu_ms = 0.0f;
    hip_err = hipEventElapsedTime(&gpu_ms, start_event, stop_event);
    if (hip_err != hipSuccess) {
        fprintf(stderr, "hipEventElapsedTime failed: %s\n", hipGetErrorString(hip_err));
        destroy_all_events();
        (void)cleanup_seq();
        return 1;
    }

    const double wall_ms =
        std::chrono::duration<double, std::milli>(wall_stop - wall_start).count();

    const uint32_t measured_tokens = static_cast<uint32_t>(opts.tokens);
    const double gpu_us_per_token = gpu_ms * 1000.0 / static_cast<double>(measured_tokens);
    const double wall_us_per_token = wall_ms * 1000.0 / static_cast<double>(measured_tokens);
    const double gpu_tokens_per_sec =
        static_cast<double>(measured_tokens) / (gpu_ms / 1000.0);
    const double wall_tokens_per_sec =
        static_cast<double>(measured_tokens) / (wall_ms / 1000.0);
    std::vector<float> token_ms(static_cast<std::size_t>(opts.tokens));
    for (int i = 0; i < opts.tokens; ++i) {
        hip_err = hipEventElapsedTime(&token_ms[static_cast<std::size_t>(i)],
                                      token_start_events[static_cast<std::size_t>(i)],
                                      token_stop_events[static_cast<std::size_t>(i)]);
        if (hip_err != hipSuccess) {
            fprintf(stderr, "hipEventElapsedTime failed at %d: %s\n", i,
                    hipGetErrorString(hip_err));
            destroy_all_events();
            (void)cleanup_seq();
            return 1;
        }
    }
    destroy_all_events();

    std::sort(token_ms.begin(), token_ms.end());
    const double gpu_us_per_token_p50 = token_ms[token_ms.size() / 2u] * 1000.0;
    const double gpu_tokens_per_sec_p50 = 1000000.0 / gpu_us_per_token_p50;

    const int final_position = opts.context + static_cast<int>(measured_tokens);
    const char* mode_label = opts.mode.c_str();

    const uint32_t kv_used_pages = seq.kv_pool()->num_used_pages();
    const std::size_t kv_reserved_bytes = seq.kv_pool()->reserved_bytes();
    const int roctx_enabled = roctx_available() ? 1 : 0;

    if (out != nullptr) {
        fprintf(out, "Shelf Decode Benchmark\n");
        fprintf(out, "\n");
#ifdef SHELF_GIT_SHA
        fprintf(out, "git_sha=%s\n", SHELF_GIT_SHA);
#endif
        fprintf(out, "device=%d\n", opts.devices[0]);
        fprintf(out, "devices=");
        for (std::size_t i = 0; i < opts.devices.size(); ++i) {
            if (i > 0) fprintf(out, ",");
            fprintf(out, "%d", opts.devices[i]);
        }
        fprintf(out, "\n");
        fprintf(out, "tp=%d\n", opts.tp);
        fprintf(out, "ep=%d\n", opts.ep);
        fprintf(out, "mode=%s\n", mode_label);
        fprintf(out, "context=%d\n", opts.context);
        fprintf(out, "tokens=%d\n", opts.tokens);
        fprintf(out, "warmup=%d\n", opts.warmup);
        fprintf(out, "compute_logits=%d\n", opts.compute_logits ? 1 : 0);
        fprintf(out, "page_tokens=%d\n", opts.page_tokens);
        fprintf(out, "kv_cache_dtype=%s\n", opts.kv_cache_dtype.c_str());
        fprintf(out, "\n");
        fprintf(out, "gpu_ms=%.4f\n", gpu_ms);
        fprintf(out, "wall_ms=%.4f\n", wall_ms);
        fprintf(out, "gpu_us_per_token=%.2f\n", gpu_us_per_token);
        fprintf(out, "wall_us_per_token=%.2f\n", wall_us_per_token);
        fprintf(out, "gpu_tokens_per_sec=%.2f\n", gpu_tokens_per_sec);
        fprintf(out, "gpu_us_per_token_p50=%.2f\n", gpu_us_per_token_p50);
        fprintf(out, "gpu_tokens_per_sec_p50=%.2f\n", gpu_tokens_per_sec_p50);
        fprintf(out, "wall_tokens_per_sec=%.2f\n", wall_tokens_per_sec);
        fprintf(out, "\n");
        fprintf(out, "final_position=%d\n", final_position);
        fprintf(out, "kv_used_pages=%u\n", kv_used_pages);
        fprintf(out, "kv_reserved_bytes=%zu\n", kv_reserved_bytes);
        fprintf(out, "rank0_arena_used_bytes=%zu\n", rank0_arena.used());
        fprintf(out, "rank0_arena_committed_bytes=%zu\n", rank0_arena.committed());
        fprintf(out, "roctx=%s\n", roctx_enabled ? "enabled" : "disabled");
    }

    if (!opts.output.empty() && opts.mode == "greedy") {
        FILE* csv = fopen(opts.output.c_str(), "a");
        if (csv == nullptr) {
            fprintf(stderr, "cannot open output file: %s\n", opts.output.c_str());
            (void)cleanup_seq();
            return 1;
        }
        if (ftell(csv) == 0) {
            fprintf(csv,
                "schema_version,device,tp,mode,context_start,measured_tokens,"
                "compute_logits,page_tokens,gpu_elapsed_ms,wall_elapsed_ms,"
                "gpu_us_per_token,wall_us_per_token,gpu_tokens_per_sec,"
                "wall_tokens_per_sec,final_position,kv_used_pages,"
                "kv_reserved_bytes,roctx_enabled\n");
        }
        fprintf(csv,
            "3,%d,%d,%s,%d,%d,%d,%d,%.4f,%.4f,%.2f,%.2f,%.2f,%.2f,%d,%u,%zu,%d\n",
            opts.devices[0],
            opts.tp,
            mode_label,
            opts.context,
            static_cast<int>(measured_tokens),
            opts.compute_logits ? 1 : 0,
            opts.page_tokens,
            gpu_ms,
            wall_ms,
            gpu_us_per_token,
            wall_us_per_token,
            gpu_tokens_per_sec,
            wall_tokens_per_sec,
            final_position,
            kv_used_pages,
            kv_reserved_bytes,
            roctx_enabled);
        if (fclose(csv) != 0) {
            fprintf(stderr, "failed to write output file: %s\n", opts.output.c_str());
            return 1;
        }
    }

    if (result_out != nullptr) {
        TgResult r;
        r.mode = opts.mode;
        r.context = opts.context;
        r.tokens = opts.tokens;
        r.warmup = opts.warmup;
        r.compute_logits = opts.compute_logits;
        r.page_tokens = opts.page_tokens;
        r.kv_cache_dtype = opts.kv_cache_dtype;
        r.gpu_ms = static_cast<double>(gpu_ms);
        r.wall_ms = wall_ms;
        r.gpu_us_per_token = gpu_us_per_token;
        r.wall_us_per_token = wall_us_per_token;
        r.gpu_tokens_per_sec = gpu_tokens_per_sec;
        r.gpu_us_per_token_p50 = gpu_us_per_token_p50;
        r.gpu_tokens_per_sec_p50 = gpu_tokens_per_sec_p50;
        r.wall_tokens_per_sec = wall_tokens_per_sec;
        r.final_position = final_position;
        r.kv_used_pages = kv_used_pages;
        r.kv_reserved_bytes = kv_reserved_bytes;
        r.arena_used_bytes = rank0_arena.used();
        r.arena_committed_bytes = rank0_arena.committed();
        r.has_logits_summary = has_logits_summary;
        r.logits_argmax = logits_argmax;
        r.logits_max = logits_max;
        r.logits_sum = logits_sum;
        r.has_greedy_tokens = has_greedy_tokens;
        r.greedy_token_sum = greedy_token_sum;
        r.sampled_tokens = std::move(sampled_tokens);
        *result_out = std::move(r);
    }

    return cleanup_seq();
}

}

namespace shelf::bench {

int run_tg_loaded(const TgOptions& opts,
                  const shelf::models::LoadedModel& model,
                  shelf::gpu::GpuArena& arena,
                  hipStream_t stream,
                  FILE* out,
                  TgResult* result_out) {
    PreparedTgPlan plan;
    const int prep_rc = prepare_tg_plan(opts, plan);
    if (prep_rc != 0) return prep_rc;

    if (model.has_looped_adapter()) {
        plan.exec_config.loop_cd_alpha = model.resolve_loop_cd_alpha(
            plan.exec_config.loop_depth, plan.exec_config.loop_gate,
            static_cast<float>(opts.loop_cd_alpha));
    }

    roctx_pause();

    const auto& tc = model.hybrid_config();
    const uint32_t kv_heads = static_cast<uint32_t>(tc.num_key_value_heads);
    const uint32_t head_dim = static_cast<uint32_t>(tc.attention_head_dim);
    const uint32_t eff_loop = plan.exec_config.loop_depth;
    const uint32_t num_attn_layers =
        eff_loop > 1u ? model.effective_attention_layers(eff_loop)
                      : count_attention_layers(tc);

    auto seq_pool_result =
        shelf::state::SequenceSlotPool::create(arena, 1, plan.num_pages);
    if (!seq_pool_result.ok()) {
        fprintf(stderr, "SequenceSlotPool::create failed: %s\n",
                seq_pool_result.status().message().c_str());
        return 1;
    }
    auto seq_pool = std::make_unique<shelf::state::SequenceSlotPool>(seq_pool_result.release());

    const auto gdn_layout = eff_loop > 1u
        ? shelf::qwen_hybrid::make_gdn_state_layout_local(
              tc, model.effective_gdn_layers(eff_loop),
              static_cast<uint32_t>(tc.linear_num_key_heads),
              static_cast<uint32_t>(tc.linear_num_value_heads))
        : shelf::qwen35::make_qwen35_gdn_state_layout(tc);
    auto rec_pool_result = shelf::state::GdnStatePool::create(arena, 1, gdn_layout);
    if (!rec_pool_result.ok()) {
        fprintf(stderr, "GdnStatePool::create failed: %s\n",
                rec_pool_result.status().message().c_str());
        return 1;
    }
    auto rec_pool = std::make_unique<shelf::state::GdnStatePool>(rec_pool_result.release());

    uint32_t kv_vram_pages = plan.num_pages;
    uint32_t kv_host_pages = 0u;
    uint32_t kv_far_lru_slots = 0u;
    if (plan.kv_dtype == shelf::kernel::KVCacheDType::ROTG4 && opts.kv_vram_tokens > 0u) {
        const uint32_t pt = static_cast<uint32_t>(opts.page_tokens);
        kv_vram_pages = (opts.kv_vram_tokens + pt - 1u) / pt + 1u;
        kv_host_pages = plan.num_pages + 256u;
        shelf::state::FarLruPlanInputs lru_in{};
        lru_in.host_num_pages = kv_host_pages;
        lru_in.num_layers = num_attn_layers;
        lru_in.active_seqs = 1u;
        lru_in.kv_heads = kv_heads;
        lru_in.compress_ratio = 4u;
        lru_in.rotg4_format = plan.rotg4_format;
        lru_in.free_vram_bytes = arena.capacity() > arena.used() ? arena.capacity() - arena.used() : 0u;
        lru_in.config = opts.kv_l2_cache;
        const auto lru_plan = shelf::state::plan_rotg4_far_lru(lru_in);
        kv_far_lru_slots = lru_plan.enabled ? lru_plan.slots_per_layer : 0u;
    }
    auto kv_pool_result = shelf::state::PagedKVPool::create(
        arena, kv_vram_pages, static_cast<uint32_t>(opts.page_tokens),
        num_attn_layers, kv_heads, head_dim, plan.kv_dtype, plan.rotg4_format,
        kv_host_pages, kv_far_lru_slots, opts.kv_vram_sink_tokens);
    if (!kv_pool_result.ok()) {
        fprintf(stderr, "PagedKVPool::create failed: %s\n",
                kv_pool_result.status().message().c_str());
        return 1;
    }
    auto kv_pool = std::make_unique<shelf::state::PagedKVPool>(kv_pool_result.release());

    auto exec_result = shelf_bench::build_executor(
        model, *seq_pool, *rec_pool, *kv_pool, arena, plan.exec_config);
    if (!exec_result.ok()) {
        fprintf(stderr, "create_model_executor failed: %s\n",
                exec_result.status().message().c_str());
        return 1;
    }
    auto executor = std::make_unique<::shelf::runtime::Executor>(exec_result.release());

    const int rc = run_tg_with_runtime(
        opts, plan, tc, *seq_pool, *rec_pool, *kv_pool, *executor,
        arena, nullptr, stream, out, result_out);

    const hipError_t sync_err = hipStreamSynchronize(stream);
    const shelf::Status shut_st = ::shelf::runtime::executor_shutdown(*executor);
    executor.reset();
    kv_pool.reset();
    rec_pool.reset();
    seq_pool.reset();
    if (rc != 0) return rc;
    if (sync_err != hipSuccess) {
        fprintf(stderr, "tg final sync failed: %s\n", hipGetErrorString(sync_err));
        return 1;
    }
    if (!shut_st.ok()) {
        fprintf(stderr, "tg executor shutdown failed: %s\n", shut_st.message().c_str());
        return 1;
    }
    return 0;
}

int run_tg_loaded_tp(const TgOptions& opts,
                     shelf::runtime::TpCoordinator& tp_coordinator,
                     FILE* out,
                     TgResult* result_out) {
    PreparedTgPlan plan;
    const int prep_rc = prepare_tg_plan(opts, plan);
    if (prep_rc != 0) return prep_rc;
    hipStream_t stream = tp_coordinator.rank(0).stream();
    const auto tc = *shelf::models::rank_hybrid_config(tp_coordinator.rank(0).rank_model());
    return run_tg_with_runtime(
        opts, plan, tc,
        tp_coordinator.rank(0).sequence_pool(),
        tp_coordinator.rank(0).gdn_pool(),
        tp_coordinator.rank(0).kv_pool(),
        tp_coordinator.rank(0).executor(),
        tp_coordinator.rank(0).arena(),
        &tp_coordinator, stream, out, result_out);
}

}

int run_tg(int argc, char** argv) {
    TgOptions opts;
    if (!parse_args(argc, argv, opts)) {
        print_usage(stderr);
        return 2;
    }

    const auto backbone = shelf::models::validate_backbone_tp(opts.model_dir, opts.backbone_tp);
    if (!backbone.ok()) {
        fprintf(stderr, "%s\n", backbone.message().c_str());
        return 2;
    }
    const auto inkling = shelf::inkling2::probe_config(opts.model_dir);
    if (!inkling.ok()) {
        fprintf(stderr, "%s\n", inkling.status().message().c_str());
        return 1;
    }
    if (inkling.value() && !opts.loop_adapter.empty()) {
        fprintf(stderr, "--loop-adapter requires dense Qwen or Qwen3.8-Flash-Next\n");
        return 2;
    }
    if (inkling.value()) {
        if (opts.tp != 1 || opts.ep != 1 || opts.kv_cache_dtype != "bf16" ||
            opts.rope_factor != "auto" || !opts.compute_logits || !opts.output.empty() ||
            !opts.perf_stats_output.empty() || opts.gap_keepalive || opts.prefill_chunk != 128 ||
            opts.page_tokens != 16) {
            fprintf(stderr, "inkling2 tg requires single GPU, BF16 KV and logits\n");
            return 2;
        }
        return shelf::bench::run_inkling({
            .kind = shelf::bench::InklingBench::Decode, .model_dir = opts.model_dir,
            .tokens_file = opts.tokens_file, .device = opts.devices[0], .arena_gib = opts.arena_gib,
            .context = static_cast<std::size_t>(opts.context), .tokens = static_cast<std::size_t>(opts.tokens),
            .warmup = static_cast<std::size_t>(opts.warmup), .offset = static_cast<std::size_t>(opts.tokens_offset),
            .greedy = opts.mode == "greedy", .dump = {}, .compare = {}}, *inkling.value());
    }

    roctx_pause();

    hipError_t hip_err = hipSetDevice(opts.devices[0]);
    if (hip_err != hipSuccess) {
        fprintf(stderr, "hipSetDevice failed: %s\n", hipGetErrorString(hip_err));
        return 1;
    }

    std::size_t arena_bytes = 0;
    if (opts.arena_auto) {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        hip_err = hipMemGetInfo(&free_bytes, &total_bytes);
        if (hip_err != hipSuccess) {
            fprintf(stderr, "hipMemGetInfo failed: %s\n", hipGetErrorString(hip_err));
            return 1;
        }
        const std::size_t margin = 820ull * 1024ull * 1024ull;
        arena_bytes = free_bytes > margin ? free_bytes - margin : free_bytes / 2u;
        if (arena_bytes == 0) {
            fprintf(stderr, "no VRAM available for the arena\n");
            return 1;
        }
        fprintf(stderr, "tg arena auto: free=%zu capacity=%zu\n", free_bytes, arena_bytes);
    } else {
        arena_bytes = static_cast<std::size_t>(opts.arena_gib * 1024.0 * 1024.0 * 1024.0);
    }

    if (opts.tp == 1 && opts.ep == 1) {
        hipStream_t stream = nullptr;
        hip_err = hipStreamCreate(&stream);
        if (hip_err != hipSuccess) {
            fprintf(stderr, "hipStreamCreate failed: %s\n", hipGetErrorString(hip_err));
            return 1;
        }

        auto arena_result = shelf::gpu::GpuArena::create(opts.devices[0], arena_bytes);
        if (!arena_result.ok()) {
            fprintf(stderr, "GpuArena::create failed: %s\n",
                    arena_result.status().message().c_str());
            (void)hipStreamDestroy(stream);
            return 1;
        }
        auto tp1_arena = std::make_unique<shelf::gpu::GpuArena>(arena_result.release());

        auto model_result =
            shelf::models::LoadedModel::load(opts.model_dir, *tp1_arena, stream);
        if (!model_result.ok()) {
            fprintf(stderr, "model load failed: %s\n",
                    model_result.status().message().c_str());
            (void)tp1_arena->shutdown();
            (void)hipStreamDestroy(stream);
            return 1;
        }
        auto tp1_model = std::make_unique<shelf::models::LoadedModel>(model_result.release());

        if (!opts.loop_adapter.empty()) {
            const shelf::Status loop_st = tp1_model->load_looped_adapter(
                opts.loop_adapter, opts.model_dir, static_cast<uint32_t>(opts.loop_depth),
                *tp1_arena, stream);
            if (!loop_st.ok()) {
                fprintf(stderr, "load_looped_adapter failed: %s\n",
                        loop_st.message().c_str());
                tp1_model.reset();
                (void)tp1_arena->shutdown();
                (void)hipStreamDestroy(stream);
                return 1;
            }
        }

        hip_err = hipStreamSynchronize(stream);
        if (hip_err != hipSuccess) {
            fprintf(stderr, "weight sync failed: %s\n", hipGetErrorString(hip_err));
            tp1_model.reset();
            (void)tp1_arena->shutdown();
            (void)hipStreamDestroy(stream);
            return 1;
        }

        const int rc = shelf::bench::run_tg_loaded(
            opts, *tp1_model, *tp1_arena, stream, stdout, nullptr);

        tp1_model.reset();
        const shelf::Status shutdown_st = tp1_arena->shutdown();
        const hipError_t destroy_err = hipStreamDestroy(stream);
        if (rc != 0) return rc;
        if (!shutdown_st.ok()) {
            fprintf(stderr, "arena shutdown failed: %s\n", shutdown_st.message().c_str());
            return 1;
        }
        if (destroy_err != hipSuccess) {
            fprintf(stderr, "hipStreamDestroy failed: %s\n", hipGetErrorString(destroy_err));
            return 1;
        }
        return 0;
    }

    PreparedTgPlan plan;
    const int prep_rc = prepare_tg_plan(opts, plan);
    if (prep_rc != 0) return prep_rc;

    ::shelf::runtime::TpCoordinatorConfig tp_cfg;
    tp_cfg.model_dir = opts.model_dir;
    tp_cfg.devices = opts.devices;
    tp_cfg.tensor_parallel = static_cast<std::uint32_t>(opts.tp);
    tp_cfg.expert_parallel = static_cast<std::uint32_t>(opts.ep);
    tp_cfg.backbone_tp_size = static_cast<std::uint32_t>(opts.backbone_tp);
    tp_cfg.max_batch_rows = plan.exec_config.max_batch_rows;
    tp_cfg.max_scheduled_requests = 1;
    tp_cfg.max_scheduled_output_rows = 1;
    tp_cfg.max_seq_len = plan.required_seq_len;
    tp_cfg.page_tokens = static_cast<uint32_t>(opts.page_tokens);
    tp_cfg.kv_cache_dtype = plan.kv_dtype;
    tp_cfg.rotg4_kv_format = plan.rotg4_format;
    tp_cfg.kv_vram_tokens = opts.kv_vram_tokens;
    tp_cfg.kv_vram_sink_tokens = opts.kv_vram_sink_tokens;
    tp_cfg.kv_l2_cache = opts.kv_l2_cache;
    if (plan.rope_profile.has_value()) tp_cfg.rope_profile = *plan.rope_profile;
    auto memory_result = shelf::gpu::GpuMemoryManager::create(opts.devices, arena_bytes);
    if (!memory_result.ok()) {
        fprintf(stderr, "GpuMemoryManager::create failed: %s\n",
                memory_result.status().message().c_str());
        return 1;
    }
    auto tp_memory = std::make_unique<shelf::gpu::GpuMemoryManager>(memory_result.release());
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
    auto tp_coordinator = tp_result.release();
    hipStream_t stream = tp_coordinator->rank(0).stream();
    const auto tc = *shelf::models::rank_hybrid_config(tp_coordinator->rank(0).rank_model());

    const int rc = run_tg_with_runtime(
        opts, plan, tc,
        tp_coordinator->rank(0).sequence_pool(),
        tp_coordinator->rank(0).gdn_pool(),
        tp_coordinator->rank(0).kv_pool(),
        tp_coordinator->rank(0).executor(),
        tp_coordinator->rank(0).arena(),
        tp_coordinator.get(), stream, stdout, nullptr);

    tp_coordinator.reset();
    return rc;
}
