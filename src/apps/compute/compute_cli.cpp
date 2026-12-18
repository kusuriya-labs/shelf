#include "compute_cli.h"
#include "device_list.h"
#include "arena_budget.h"
#include "sampling_value.h"
#include <shelf/kernels/kv_types.h>
#include <shelf/runtime/dflash2_config.h>
#include <shelf/runtime/memory_plan.h>
#include <shelf/models/model_policy.h>

#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace shelf::app {
namespace {

bool parse_uint(const char* s, unsigned long& out) {
    if (s == nullptr || *s == '\0') return false;
    char* end = nullptr;
    out = std::strtoul(s, &end, 10);
    return end != s && *end == '\0';
}

template<class Integer>
bool parse_nonnegative_integer(const char* s, Integer& out) {
    if (s == nullptr || *s < '0' || *s > '9') return false;
    const char* end = s + std::strlen(s);
    auto result = std::from_chars(s, end, out);
    return result.ec == std::errc{} && result.ptr == end;
}

bool parse_sampling_value(const char* s, double upper_bound, float& out) {
    char* end = nullptr;
    errno = 0;
    const double value = std::strtod(s, &end);
    return end != s && *end == '\0' && errno != ERANGE &&
           narrow_sampling_value(value, upper_bound, out);
}

bool parse_presence_penalty_arg(const char* s, float& out) {
    char* end = nullptr;
    const double value = std::strtod(s, &end);
    return end != s && *end == '\0' && narrow_presence_penalty(value, out);
}

bool lookup_thinking_tokens_from_model_dir(const std::string& model_dir,
                                           int32_t& open_token,
                                           int32_t& close_token,
                                           std::string& error) {
    open_token = -1;
    close_token = -1;
    if (model_dir.empty()) {
        error = "model_dir is empty";
        return false;
    }
    const std::filesystem::path tokenizer_path =
        std::filesystem::path(model_dir) / "tokenizer.json";
    std::ifstream in(tokenizer_path);
    if (!in.is_open()) {
        error = "failed to open " + tokenizer_path.string();
        return false;
    }
    nlohmann::json tj;
    try {
        in >> tj;
    } catch (const nlohmann::json::exception& e) {
        error = "failed to parse " + tokenizer_path.string() + ": " + e.what();
        return false;
    }
    if (tj.is_object() && tj.contains("model") && tj["model"].is_object() &&
        tj["model"].contains("vocab") && tj["model"]["vocab"].is_object()) {
        const auto& vocab = tj["model"]["vocab"];
        auto find_id = [&](const char* key, int32_t& dst) {
            auto it = vocab.find(key);
            if (it != vocab.end() && it->is_number_integer()) {
                const int64_t tid = it->get<int64_t>();
                if (tid >= 0 && tid <= std::numeric_limits<int32_t>::max()) {
                    dst = static_cast<int32_t>(tid);
                }
            }
        };
        find_id("<think>", open_token);
        find_id("</think>", close_token);
    }
    if (tj.is_object() && tj.contains("added_tokens") && tj["added_tokens"].is_array()) {
        for (const auto& item : tj["added_tokens"]) {
            if (!item.is_object() || !item.contains("id") || !item.contains("content")) {
                continue;
            }
            if (!item["id"].is_number_integer() || !item["content"].is_string()) {
                continue;
            }
            const int64_t tid = item["id"].get<int64_t>();
            if (tid < 0 || tid > std::numeric_limits<int32_t>::max()) continue;
            const std::string content = item["content"].get<std::string>();
            if (content == "<think>") open_token = static_cast<int32_t>(tid);
            if (content == "</think>") close_token = static_cast<int32_t>(tid);
        }
    }
    return true;
}



bool parse_float(const char* s, float& out) {
    if (s == nullptr || *s == '\0') return false;
    char* end = nullptr;
    out = std::strtof(s, &end);
    return end != s && *end == '\0';
}

bool parse_u64(const char* s, uint64_t& out) {
    if (s == nullptr || *s == '\0') return false;
    char* end = nullptr;
    out = std::strtoull(s, &end, 10);
    return end != s && *end == '\0';
}

}  // namespace

void compute_usage(const char* prog) {
    printf("usage: %s [options]\n", prog);
    printf("\nShelf inference runtime for Qwen 3.5 dense and grouped-expert models"
           " on AMD RDNA4\n");
    printf("options:\n");
    printf("  --model-dir PATH       BF16 or quantized model directory (auto-detected via\n");
    printf("                         shelf_quantization.json) (required)\n");
    printf("  --input-ids-file PATH  whitespace separated or PSKLDTOK binary prompt token ids\n");
    printf("  --max-new-tokens N     max tokens to generate (default 32)\n");
    printf("  --max-seq-len N|auto   max sequence length or auto (default auto: sizes up to 131072 within model/VRAM limits; PLaMo 3: 2048)\n");
    printf("  --arena-gib N|auto|-N  arena GiB: N - 0.3 (N > 0.3); -N = total VRAM\n"
           "                         minus (N + 0.3); auto = free VRAM minus 1.125 GiB\n");
    printf("                         (default auto)\n");
    printf("  --page-tokens N        paged KV page size in tokens (default 16)\n");
    printf("  --max-concurrent-requests N  max in-flight requests (default 4)\n");
    printf("  --max-num-batched-tokens N   token budget per scheduled step; also sets\n");
    printf("                         the executor row bucket (default 2048)\n");
    printf("  --prefill-chunk N      prompt tokens per prefill step; also caps the row\n"
           "                         bucket (default 512; serve caps max-num-batched-tokens\n"
           "                         when given)\n");
    printf("  --prefill-decode-interval N  prefill が N 回連続したら decode を優先する（既定 1、0 で無効）\n");
    printf("  --ple-prefetch 0|1      prefetch the next PLE rows during prefill (default 1)\n");
    printf("  --ple-prefault 0|1      prefault mmap PLE table on load when RAM allows (default 1)\n");
    printf("  --device N|N,M         distinct GPU indices (default 0); without parallel flags,\n"
           "                         select TP or EP for supported multi-GPU models\n");
    printf("  --resolve-parallel     print TP, EP and backbone TP as JSON and exit before GPU initialization\n");
    printf("  --tensor-parallel N    tensor parallel degree 1 | 2 | 4 (default 1 outside auto mode)\n");
    printf("                          Flash-Next EXL3 TP=2/4: automatic 128-element expert sharding (EP=1)\n");
    printf("  --expert-parallel N    expert parallel degree 1 | 2 | 4 (default 1 outside auto mode, alias --ep)\n");
    printf("  --backbone-tp N        backbone TP degree within EP stage 0 | 1 | 2 (default 0 = auto)\n");
    printf("  --pipeline-parallel N  pipeline-parallel stage count (default 1)\n");
    printf("  --kv-cache-dtype TYPE  auto | bf16 | fp8 | rotg4 | rotg4:k4v4 | rotg4:k5v4[:s0|s16] (default auto: rotg4:k4v4 on supported models, rotg4:k4v4:s0 with --kv-tier-dir, bf16 otherwise)\n");
    printf("  --rope-factor MODE     auto | 1 | 2 | 4; static YaRN rope factor\n");
    printf("                         (default auto = model config: native unless the\n");
    printf("                         checkpoint requests yarn)\n");
    printf("  --decode-backend TYPE  hip (default)\n");
    printf("  --verify-weights 0|1      verify quantized payload CRC32 on load (default 0)\n");
    printf("  --dump-logits PATH      append per-step sampled logits rows (raw f32) to PATH\n");
    printf("                          row k aligns with GENERATED_IDS[k] (prefill row first)\n");
    printf("  --hidden-taps LIST      comma separated layer ids (max 8) for intermediate\n");
    printf("                          hidden capture; dump to SHELF_DEBUG_HIDDEN_FILE\n");
    printf("  --tensor-parallel-combine-f32 0|1  keep row-parallel combine output in f32 (default 0 =\n");
    printf("                          bf16 round as today; tp only)\n");
    printf("  --tp-transport NAME     tensor parallel transport selection\n");
    printf("  --temperature F        sampling temperature (default 0 = greedy)\n");
    printf("  --top-p F              nucleus sampling threshold in (0, 1] (default 1)\n");
    printf("  --min-p F              min-p threshold in [0, 1] (default 0 = disabled)\n");
    printf("  --presence-penalty F   presence penalty in [-2, 2] (default 0 = disabled)\n");
    printf("  --top-k N              keep the N highest logits (default 0 = disabled)\n");
    printf("  --seed N               sampling seed (default 0)\n");
    printf("  --post-thinking-temperature F  temperature override after thinking close token (opt-in)\n");
    printf("  --post-thinking-top-p F  top-p override after thinking close token (opt-in)\n");
    printf("  --post-thinking-min-p F  min-p override after thinking close token (opt-in)\n");
    printf("  --post-thinking-presence-penalty F  presence penalty override after thinking close token (opt-in)\n");
    printf("  --post-thinking-top-k N  top-k override after thinking close token (opt-in)\n");
    printf("  --post-thinking-close-token ID  thinking close token ID for post-thinking override (default auto from tokenizer.json)\n");
    printf("  --post-thinking-open-token ID   thinking open token ID for post-thinking override (default auto from tokenizer.json)\n");
    printf("  --moe-cpu               use AVX2 cold experts (single GPU, EXL3)\n");
    printf("  --moe-host-experts N    routed experts per layer kept in host memory (default 0)\n");
    printf("  --moe-cache-swap-budget N   expert cache swap budget (default 96)\n");
    printf("  --moe-cache-min-gain N  minimum frequency gain to swap (default 150)\n");
    printf("  --moe-cache-rebalance-steps N  rebalance interval in steps (default 4)\n");
    printf("  --moe-cache-rebalance-routes N  rebalance interval in routes (0 = auto)\n");
    printf("  --moe-cache-decay N     halve expert frequency at this count (default 4096)\n");
    printf("  --moe-cache-log-interval N  expert cache hit-rate log interval (default 64)\n");
    printf("  --moe-cache-oracle 0|1  log cache oracle decisions (default 0)\n");
    printf("  --ple-hot-cache-gib N   pinned host block cache for PLE; 0 = full resident (default 0)\n");
    printf("  --lm-head-int8 0|1      quantize the BF16 lm head to INT8 W32 on load (default 1)\n");
    printf("  --pcie-frac F           share of PCIe the runtime may use (default 0.25)\n");
    printf("  --pcie-gbps F           assumed PCIe bandwidth in GB/s (default 25)\n");
    printf("  --dflash2-model-dir PATH  DFlash2 draft model directory; enables\n");
    printf("                            speculative decoding (greedy / stochastic)\n");
    printf("  --dflash2-tree-budget N|auto  木検証の行数（既定は 0 で chain を使用）\n");
    printf("                         auto は生成中の要求が投機中の 1 件だけなら 10 行、それ以外は 8 行\n");
    printf("  --dflash2-tree-extra B  enable experimental tree verification (B=0,1,2,4)\n");
    printf("  --dflash2-drafts N     speculative draft tokens per round (default 7)\n");
    printf("  --dflash2-adaptive     要求ごとの DFlash2 受理率と並列度コストに応じてドラフト数を調整する（既定 ON）\n");
    printf("  --no-dflash2-adaptive  DFlash2 の動的ドラフト数調整を無効化し固定幅で実行する\n");
    printf("  --dflash2-prefill-rows N  drafter prefill rows (default from the model)\n");
    printf("  --dflash2-radix-topn N  reserved for compatibility (no effect)\n");
    printf("  --dflash2-max-sessions N  requests that may speculate at once (serve; default\n");
    printf("                            min(--max-concurrent-requests, 8)); the rest decode\n");
    printf("                            without speculation\n");
    printf("  --dflash2-stats 0|1    print speculative decode statistics (default 1)\n");
    printf("  --mtp                  force-enable the checkpoint's MTP block as the drafter\n"
           "                         (default auto: enabled when checkpoint has embedded MTP weights and no competing drafter)\n");
    printf("  --no-mtp               disable MTP drafting even when embedded MTP weights exist\n");
    printf("  --mtp-dir PATH         load the qwen35moe MTP tensors from this checkpoint (implies --mtp on one device)\n");
    printf("  --mtp-window N         draft attention window in tokens (0 = full context)\n");
    printf("  --mtp-sink N           attention-sink tokens kept before the window\n");
    printf("  --mtp-drafts N         speculative draft tokens per round (0 disables MTP; 1..%u forces MTP;\n"
           "                         default auto: 2 for Qwen4 1-layer MTP with 1-GPU c=1 GPU-MCU K=4+Dyn-K,\n"
           "                         7 otherwise)\n",
           shelf::models::max_mtp_drafts());
    printf("  --mtp-stats 0|1        print MTP speculative decode statistics (default 1)\n");
    printf("  --spec-verify-budget N  total speculative verify row budget per step\n"
           "                         limiting sum(1 + K_i) <= N across active sessions\n"
           "                         (default 0 = auto)\n");
    printf("  --spec-budget-policy MODE  speculative verify budget allocation policy:\n"
           "                         auto | concentrate | balanced (default auto)\n");
    printf("  --ngram-cache          use standalone online n-gram drafting without MTP or DFlash2\n");
    printf("  --ngram                enable online n-gram / suffix speculative decoding\n");
    printf("                         (standalone verify when no drafter, or hybrid prompt copy\n");
    printf("                         with --dflash2-model-dir / --mtp; auto-enabled with --mtp\n");
    printf("                         on single GPU unless --no-ngram is set)\n");
    printf("  --no-ngram             disable online n-gram hybrid speculation\n");
    printf("  --vision               enable native GPU vision encoder (opt-in; also SHELF_VISION=1)\n");
    printf("  --no-vision            disable native GPU vision encoder (overrides --vision / SHELF_VISION)\n");
    printf("  --ngram-drafts N       maximum n-gram draft tokens per round (default 15; standalone\n");
    printf("                         supports 3, 7, or 15 with HIP Graph verify)\n");
    printf("  --ngram-min-match N    minimum suffix match length (0 = auto: 4 greedy,\n");
    printf("                         6 stochastic; default 0)\n");
    printf("  --ngram-max-match N    maximum suffix match length (default 32)\n");
    printf("  --ngram-stats 0|1      print online n-gram statistics (default 1)\n");
    printf("  --prefix-cache 0|1     enable prefix cache (default 1)\n");
    printf("  --working-set-reserve-gib N    arena headroom kept free for the working set\n");
    printf("                                 (executor workspace allocated after the\n");
    printf("                                 memory plan; 0 = size it from the row\n");
    printf("                                 bucket, default 0)\n");
    printf("  --prefix-cache-checkpoints MODE  stored prefix checkpoints in host memory:\n");
    printf("                                 auto | 1..65535 (default auto)\n");
    printf("  --prefix-cache-strategy MODE   radix | slot (default radix)\n");
    printf("  --prefix-cache-policy MODE     geometric | keep-all | tip-only (default geometric)\n");
    printf("  --prefix-cache-save-interval N  periodic checkpoint spacing in tokens;\n");
    printf("                                 0 = disable periodic checkpoints (default 4096)\n");
    printf("  --kv-tier-dir PATH     optional L2/L3 kv-tier NVMe cache directory (default disabled)\n");
    printf("  --kv-tier-l2-mib N     kv-tier L2 host RAM capacity in MiB (default 1024)\n");
    printf("  --kv-tier-l3-mib N     kv-tier L3 NVMe capacity in MiB (default 8192)\n");
    printf("  --kv-vram-tokens N     cap RotG4 VRAM KV tokens and offload older pages to Host L2 (default 0 = full VRAM)\n");
    printf("  --kv-vram-sink-tokens N  leading sink tokens kept resident in VRAM when L2 offload is active (default 512)\n");
    printf("  --kv-l2-cache-mb MODE  persistent far VRAM 8-way LRU cache for L2 Host KV: auto | 0 | N (default auto)\n");
    printf("  --loop-adapter PATH    retrofitted looped Qwen adapter safetensors or directory\n");
    printf("  --loop-depth T         recurrent middle-layer loop passes T >= 1 (default 2 with adapter)\n");
    printf("  --loop-gate MODE       LoopCD-Hidden gate: think | always | off (default think)\n");
    printf("  --loop-cd-alpha F      LoopCD-Hidden extrapolation alpha (< 0 = auto 0.15 for T >= 3)\n");
    printf("  --ja-langmix-guard     enable `post-</think>` Japanese mixed-script guard (default off)\n");
    printf("  --logit-bias-file PATH  optional token logit bias file (text `id:bias` or JSON object, <= -100 bans)\n");
    printf("  --serve-stdio          serve JSON Lines generation requests on stdin/stdout\n");
    printf("  --help                 show this help\n");
}

std::size_t safetensors_dir_bytes(const std::string& dir) {
    std::size_t total = 0;
    std::error_code ec;
    const std::filesystem::path root(dir);
    if (!std::filesystem::is_directory(root, ec)) {
        return 0;
    }
    for (const auto& entry : std::filesystem::directory_iterator(root, ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec)) continue;
        const std::string name = entry.path().filename().string();
        constexpr std::size_t kSuffix = 12;
        if (name.size() <= kSuffix ||
            name.compare(name.size() - kSuffix, kSuffix, ".safetensors") != 0) {
            continue;
        }
        total += static_cast<std::size_t>(entry.file_size(ec));
    }
    return total;
}

int parse_compute_options(int argc, char** argv, ComputeOptions& opt) {
    auto& model_dir = opt.model_dir;
    auto& input_ids_file = opt.input_ids_file;
    auto& max_new_tokens = opt.max_new_tokens;
    auto& max_seq_len = opt.max_seq_len;
    auto& arena_gib = opt.arena_gib;
    auto& arena_gib_auto = opt.arena_gib_auto;
    auto& page_tokens = opt.page_tokens;
        auto& max_num_batched_tokens = opt.max_num_batched_tokens;
        auto& prefill_chunk = opt.prefill_chunk;
        auto& prefill_chunk_set = opt.prefill_chunk_set;
        auto& prefill_decode_interval = opt.prefill_decode_interval;
auto& max_concurrent_requests = opt.max_concurrent_requests;
    auto& devices = opt.devices;
    auto& tp = opt.tp;
    auto& expert_parallel = opt.expert_parallel;
    auto& backbone_tp = opt.backbone_tp;
    auto& pipeline_parallel = opt.pipeline_parallel;
    auto& kv_cache_dtype = opt.kv_cache_dtype;
    shelf::runtime::DecodeBackend& decode_backend = opt.decode_backend;
    auto& verify_weights = opt.verify_weights;
    auto& dump_logits_path = opt.dump_logits_path;
    auto& hidden_taps = opt.hidden_taps;
    auto& tp_combine_f32 = opt.tp_combine_f32;
    auto& serve_stdio = opt.serve_stdio;
    shelf::runtime::SamplingConfig& sampling = opt.sampling;
    auto& dflash2_model_dir = opt.dflash2_model_dir;
    auto& dflash2_drafts = opt.dflash2_drafts;
    auto& dflash2_max_sessions = opt.dflash2_max_sessions;
    auto& dflash2_stats = opt.dflash2_stats;
    auto& mtp = opt.mtp;
    auto& mtp_drafts = opt.mtp_drafts;
    auto& mtp_stats = opt.mtp_stats;
    auto& ngram = opt.ngram;
    auto& ngram_drafts = opt.ngram_drafts;
    auto& ngram_min_match = opt.ngram_min_match;
    auto& ngram_max_match = opt.ngram_max_match;
    auto& ngram_stats = opt.ngram_stats;
    auto& prefix_cache_enabled = opt.prefix_cache_enabled;
    auto& prefix_cache_checkpoints = opt.prefix_cache_checkpoints;
    auto& prefix_cache_strategy = opt.prefix_cache_strategy;
    auto& prefix_cache_policy = opt.prefix_cache_policy;
    auto& prefix_cache_save_interval = opt.prefix_cache_save_interval;
    auto& working_set_reserve_gib = opt.working_set_reserve_gib;
    auto& rope_factor = opt.rope_factor;
    unsigned long top_k = 0;
    bool tier_capacity_set = false;
    constexpr uint64_t max_tier_mib = std::numeric_limits<int64_t>::max() >> 20;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--help") == 0 ||
            (argv[i][0] == '-' && argv[i][1] == 'h' && argv[i][2] == '\0')) {
            compute_usage(argv[0]);
            return kComputeParseHelp;
        } else if (std::strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) {
            model_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--input-ids-file") == 0 && i + 1 < argc) {
            input_ids_file = argv[++i];
        } else if (std::strcmp(argv[i], "--max-new-tokens") == 0 && i + 1 < argc) {
            if (!parse_uint(argv[++i], max_new_tokens)) { fprintf(stderr, "bad --max-new-tokens\n"); return kComputeParseError; }
        } else if (std::strcmp(argv[i], "--max-seq-len") == 0 && i + 1 < argc) {
            const char* value = argv[++i];
            if (std::strcmp(value, "auto") == 0) {
                opt.max_seq_len_auto = true;
                max_seq_len = 0;
            } else if (!parse_nonnegative_integer(value, max_seq_len) || max_seq_len == 0 ||
                       max_seq_len >= UINT32_MAX - 1u) {
                fprintf(stderr, "bad --max-seq-len\n");
                return kComputeParseError;
            } else {
                opt.max_seq_len_auto = false;
            }
        } else if (std::strcmp(argv[i], "--arena-gib") == 0 && i + 1 < argc) {
            const char* value = argv[++i];
            if (std::strcmp(value, "auto") == 0) {
                arena_gib_auto = true;
            } else {
                char* end = nullptr;
                errno = 0;
                const double gib = std::strtod(value, &end);
                std::size_t bytes = 0;
                if (errno != 0 || end == value || *end != '\0' || !arena_budget_bytes(gib, bytes)) {
                    fprintf(stderr, "bad --arena-gib (expected N > 0.3, -N or auto; adjusted capacity must be representable)\n");
                    return kComputeParseError;
                }
                arena_gib_auto = false;
                arena_gib = gib;
            }
        } else if (std::strcmp(argv[i], "--page-tokens") == 0 && i + 1 < argc) {
            if (!parse_nonnegative_integer(argv[++i], page_tokens) || page_tokens == 0 ||
                page_tokens > UINT32_MAX) { fprintf(stderr, "bad --page-tokens\n"); return kComputeParseError; }
        } else if (std::strcmp(argv[i], "--max-concurrent-requests") == 0 && i + 1 < argc) {
            if (!parse_uint(argv[++i], max_concurrent_requests) || max_concurrent_requests == 0) {
                fprintf(stderr, "bad --max-concurrent-requests\n"); return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--max-num-batched-tokens") == 0 && i + 1 < argc) {
            if (!parse_uint(argv[++i], max_num_batched_tokens) || max_num_batched_tokens < 16u ||
                max_num_batched_tokens > 8192u) {
                fprintf(stderr, "bad --max-num-batched-tokens (16..8192)\n");
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--prefill-chunk") == 0 && i + 1 < argc) {
            if (!parse_uint(argv[++i], prefill_chunk) || prefill_chunk < 16u ||
                prefill_chunk > 8192u) {
                fprintf(stderr, "bad --prefill-chunk (16..8192)\n");
                return kComputeParseError;
            }
            prefill_chunk_set = true;
        } else if (std::strcmp(argv[i], "--prefill-decode-interval") == 0 && i + 1 < argc) {
            if (!parse_uint(argv[++i], prefill_decode_interval) ||
                prefill_decode_interval > 1024u) {
                fprintf(stderr, "bad --prefill-decode-interval (0..1024)\n");
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--resolve-parallel") == 0) {
            opt.resolve_parallel_only = true;
        } else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            if (!parse_devices(argv[++i], devices)) { fprintf(stderr, "bad --device\n"); return kComputeParseError; }
        } else if (std::strcmp(argv[i], "--tensor-parallel") == 0 && i + 1 < argc) {
            if (!parse_uint(argv[++i], tp) || (tp != 1 && tp != 2 && tp != 4)) {
                fprintf(stderr, "bad --tensor-parallel (expected 1, 2 or 4)\n");
                return kComputeParseError;
            }
            opt.tp_explicit = true;
        } else if ((std::strcmp(argv[i], "--expert-parallel") == 0 || std::strcmp(argv[i], "--ep") == 0) && i + 1 < argc) {
            if (!parse_uint(argv[++i], expert_parallel) ||
                (expert_parallel != 1 && expert_parallel != 2 && expert_parallel != 4)) {
                fprintf(stderr, "bad --expert-parallel (expected 1, 2 or 4)\n");
                return kComputeParseError;
            }
            opt.expert_parallel_explicit = true;
        } else if (std::strcmp(argv[i], "--backbone-tp") == 0 && i + 1 < argc) {
            if (!parse_uint(argv[++i], backbone_tp) ||
                (backbone_tp != 0 && backbone_tp != 1 && backbone_tp != 2)) {
                fprintf(stderr, "bad --backbone-tp (expected 0, 1 or 2)\n");
                return kComputeParseError;
            }
            opt.backbone_tp_explicit = true;
        } else if (std::strcmp(argv[i], "--pipeline-parallel") == 0 && i + 1 < argc) {
            if (!parse_nonnegative_integer(argv[++i], pipeline_parallel) || pipeline_parallel < 1 || pipeline_parallel > 65536) {
                fprintf(stderr, "bad --pipeline-parallel (expected 1..65536)\n");
                return kComputeParseError;
            }
            opt.pipeline_parallel_explicit = true;
        } else if (std::strcmp(argv[i], "--kv-cache-dtype") == 0 && i + 1 < argc) {
            kv_cache_dtype = argv[++i];
            shelf::kernel::RotG4KVCacheFormat rotg4_format{};
            if (kv_cache_dtype != "auto" && kv_cache_dtype != "bf16" && kv_cache_dtype != "fp8" &&
                !shelf::kernel::parse_rotg4_kv_cache_format(kv_cache_dtype, rotg4_format)) {
                fprintf(stderr, "bad --kv-cache-dtype: %s\n", kv_cache_dtype.c_str());
                return kComputeParseError;
            }
            opt.kv_cache_dtype_auto = (kv_cache_dtype == "auto");
        } else if (std::strcmp(argv[i], "--rope-factor") == 0 && i + 1 < argc) {
            rope_factor = argv[++i];
            if (rope_factor != "auto" && rope_factor != "1" && rope_factor != "2" &&
                rope_factor != "4") {
                fprintf(stderr,
                        "bad --rope-factor: %s (expected auto | 1 | 2 | 4)\n",
                        rope_factor.c_str());
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--decode-backend") == 0 && i + 1 < argc) {
            const char* backend_text = argv[++i];
            if (!shelf::runtime::parse_decode_backend(backend_text,
                                                          &decode_backend)) {
                fprintf(stderr, "bad --decode-backend: %s (expected hip)\n",
                        backend_text);
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--verify-weights") == 0 && i + 1 < argc) {
            verify_weights = std::atoi(argv[++i]);
            if (verify_weights != 0 && verify_weights != 1) {
                fprintf(stderr, "bad --verify-weights (expected 0 or 1)\n");
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--dump-logits") == 0 && i + 1 < argc) {
            dump_logits_path = argv[++i];
        } else if (std::strcmp(argv[i], "--hidden-taps") == 0 && i + 1 < argc) {
            hidden_taps = argv[++i];
        } else if (std::strcmp(argv[i], "--tensor-parallel-combine-f32") == 0 && i + 1 < argc) {
            tp_combine_f32 = std::atoi(argv[++i]);
            if (tp_combine_f32 != 0 && tp_combine_f32 != 1) {
                fprintf(stderr, "bad --tensor-parallel-combine-f32 (expected 0 or 1)\n");
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--temperature") == 0 && i + 1 < argc) {
            if (!parse_sampling_value(argv[++i], max_sampling_temperature, sampling.temperature)) { fprintf(stderr, "bad --temperature\n"); return kComputeParseError; }
        } else if (std::strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
            if (!parse_sampling_value(argv[++i], 1.0, sampling.top_p)) { fprintf(stderr, "bad --top-p\n"); return kComputeParseError; }
        } else if (std::strcmp(argv[i], "--min-p") == 0 && i + 1 < argc) {
            if (!parse_sampling_value(argv[++i], 1.0, sampling.min_p)) { fprintf(stderr, "bad --min-p\n"); return kComputeParseError; }
        } else if (std::strcmp(argv[i], "--presence-penalty") == 0 && i + 1 < argc) {
            if (!parse_presence_penalty_arg(argv[++i], sampling.presence_penalty)) { fprintf(stderr, "bad --presence-penalty\n"); return kComputeParseError; }
        } else if (std::strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            if (!parse_uint(argv[++i], top_k)) { fprintf(stderr, "bad --top-k\n"); return kComputeParseError; }
            sampling.top_k = static_cast<uint32_t>(top_k);
        } else if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            if (!parse_u64(argv[++i], sampling.seed)) { fprintf(stderr, "bad --seed\n"); return kComputeParseError; }
        } else if (std::strcmp(argv[i], "--post-thinking-temperature") == 0 && i + 1 < argc) {
            float value = 0.0f;
            if (!parse_sampling_value(argv[++i], max_sampling_temperature, value)) { fprintf(stderr, "bad --post-thinking-temperature\n"); return kComputeParseError; }
            opt.post_thinking.temperature = value;
        } else if (std::strcmp(argv[i], "--post-thinking-top-p") == 0 && i + 1 < argc) {
            float value = 0.0f;
            if (!parse_sampling_value(argv[++i], 1.0, value)) { fprintf(stderr, "bad --post-thinking-top-p\n"); return kComputeParseError; }
            opt.post_thinking.top_p = value;
        } else if (std::strcmp(argv[i], "--post-thinking-min-p") == 0 && i + 1 < argc) {
            float value = 0.0f;
            if (!parse_sampling_value(argv[++i], 1.0, value)) { fprintf(stderr, "bad --post-thinking-min-p\n"); return kComputeParseError; }
            opt.post_thinking.min_p = value;
        } else if (std::strcmp(argv[i], "--post-thinking-presence-penalty") == 0 && i + 1 < argc) {
            float value = 0.0f;
            if (!parse_presence_penalty_arg(argv[++i], value)) { fprintf(stderr, "bad --post-thinking-presence-penalty\n"); return kComputeParseError; }
            opt.post_thinking.presence_penalty = value;
        } else if (std::strcmp(argv[i], "--post-thinking-top-k") == 0 && i + 1 < argc) {
            uint32_t value = 0u;
            if (!parse_nonnegative_integer(argv[++i], value)) { fprintf(stderr, "bad --post-thinking-top-k\n"); return kComputeParseError; }
            opt.post_thinking.top_k = value;
        } else if (std::strcmp(argv[i], "--post-thinking-close-token") == 0 && i + 1 < argc) {
            int32_t value = -1;
            if (!parse_nonnegative_integer(argv[++i], value)) { fprintf(stderr, "bad --post-thinking-close-token\n"); return kComputeParseError; }
            opt.post_thinking.close_token = value;
            opt.post_thinking.close_token_set = true;
        } else if (std::strcmp(argv[i], "--post-thinking-open-token") == 0 && i + 1 < argc) {
            int32_t value = -1;
            if (!parse_nonnegative_integer(argv[++i], value)) { fprintf(stderr, "bad --post-thinking-open-token\n"); return kComputeParseError; }
            opt.post_thinking.open_token = value;
            opt.post_thinking.open_token_set = true;
        } else if (std::strcmp(argv[i], "--dflash2-model-dir") == 0 && i + 1 < argc) {
            dflash2_model_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--dflash2-adaptive") == 0) {
            opt.dflash2_adaptive = true;
            opt.dflash2_adaptive_set = true;
        } else if (std::strcmp(argv[i], "--no-dflash2-adaptive") == 0) {
            opt.dflash2_adaptive = false;
            opt.no_dflash2_adaptive_set = true;
        } else if (std::strcmp(argv[i], "--dflash2-drafts") == 0 && i + 1 < argc) {
            if (!parse_uint(argv[++i], dflash2_drafts) || dflash2_drafts == 0 ||
                dflash2_drafts >= shelf::runtime::kMaxBlockSize) {
                fprintf(stderr, "bad --dflash2-drafts\n");
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--dflash2-tree-budget") == 0 && i + 1 < argc) {
            const char* value = argv[++i];
            opt.dflash2_tree_budget_explicit = true;
            opt.dflash2_tree_budget_auto = std::strcmp(value, "auto") == 0;
            if (opt.dflash2_tree_budget_auto) opt.dflash2_tree_budget = 10;
            if (opt.dflash2_tree || (!opt.dflash2_tree_budget_auto && !parse_uint(value, opt.dflash2_tree_budget)) ||
                (opt.dflash2_tree_budget != 0 && opt.dflash2_tree_budget < 2) || opt.dflash2_tree_budget > 512) {
                fprintf(stderr, "invalid or conflicting --dflash2-tree-budget\n");
                return kComputeParseError;
            }
            opt.dflash2_tree = opt.dflash2_tree_budget != 0;
        } else if (std::strcmp(argv[i], "--dflash2-tree-extra") == 0 && i + 1 < argc) {
            if (opt.dflash2_tree) { fprintf(stderr, "tree options are exclusive\n"); return kComputeParseError; }
            if (!parse_uint(argv[++i], opt.dflash2_tree_extra) ||
                (opt.dflash2_tree_extra != 0 && opt.dflash2_tree_extra != 1 &&
                 opt.dflash2_tree_extra != 2 && opt.dflash2_tree_extra != 4)) {
                fprintf(stderr, "--dflash2-tree-extra expects 0, 1, 2, or 4\n");
                return kComputeParseError;
            }
            opt.dflash2_tree = true;
        } else if (std::strcmp(argv[i], "--dflash2-max-sessions") == 0 && i + 1 < argc) {
            if (!parse_uint(argv[++i], dflash2_max_sessions) || dflash2_max_sessions == 0) {
                fprintf(stderr, "bad --dflash2-max-sessions\n");
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--dflash2-stats") == 0 && i + 1 < argc) {
            dflash2_stats = std::atoi(argv[++i]);
            if (dflash2_stats != 0 && dflash2_stats != 1) {
                fprintf(stderr, "bad --dflash2-stats (expected 0 or 1)\n");
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--mtp") == 0) {
            opt.mtp_mode = shelf::models::MtpMode::ForceOn;
            mtp = true;
        } else if (std::strcmp(argv[i], "--no-mtp") == 0) {
            opt.mtp_mode = shelf::models::MtpMode::ForceOff;
            mtp = false;
        } else if (std::strcmp(argv[i], "--mtp-dir") == 0 && i + 1 < argc) {
            opt.mtp_dir = argv[++i];
            if (opt.mtp_dir.find_first_not_of(" \t\r\n") == std::string::npos) {
                fprintf(stderr, "bad --mtp-dir (expected non-empty path)\n");
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--mtp-drafts") == 0 && i + 1 < argc) {
            if (!parse_uint(argv[++i], mtp_drafts) ||
                mtp_drafts > shelf::models::max_mtp_drafts()) {
                fprintf(stderr, "bad --mtp-drafts (expected 0..%u)\n",
                        shelf::models::max_mtp_drafts());
                return kComputeParseError;
            }
            opt.mtp_drafts_explicit = true;
            opt.mtp_drafts_zero = (mtp_drafts == 0u);
        } else if (std::strcmp(argv[i], "--mtp-stats") == 0 && i + 1 < argc) {
            mtp_stats = std::atoi(argv[++i]);
            if (mtp_stats != 0 && mtp_stats != 1) {
                fprintf(stderr, "bad --mtp-stats (expected 0 or 1)\n");
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--ngram-cache") == 0) {
            opt.ngram_cache = true;
            ngram = true;
        } else if (std::strcmp(argv[i], "--ngram") == 0) {
            ngram = true;
        } else if (std::strcmp(argv[i], "--no-ngram") == 0) {
            opt.no_ngram = true;
        } else if (std::strcmp(argv[i], "--vision") == 0) {
            opt.vision = true;
        } else if (std::strcmp(argv[i], "--no-vision") == 0) {
            opt.no_vision = true;
        } else if (std::strcmp(argv[i], "--ngram-drafts") == 0 && i + 1 < argc) {
            if (!parse_uint(argv[++i], ngram_drafts) || ngram_drafts == 0 ||
                ngram_drafts > 64) {
                fprintf(stderr, "bad --ngram-drafts (expected 1..64)\n");
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--ngram-min-match") == 0 && i + 1 < argc) {
            if (!parse_uint(argv[++i], ngram_min_match) ||
                (ngram_min_match != 0 && ngram_min_match < 2) ||
                ngram_min_match > 32768) {
                fprintf(stderr, "bad --ngram-min-match (expected 0 or 2..32768)\n");
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--ngram-max-match") == 0 && i + 1 < argc) {
            if (!parse_uint(argv[++i], ngram_max_match) || ngram_max_match < 2 ||
                ngram_max_match > 32768) {
                fprintf(stderr, "bad --ngram-max-match (expected 2..32768)\n");
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--ngram-stats") == 0) {
            if (i + 1 < argc && (std::strcmp(argv[i + 1], "0") == 0 ||
                                 std::strcmp(argv[i + 1], "1") == 0)) {
                ngram_stats = std::atoi(argv[++i]);
            } else {
                ngram_stats = 1;
            }
        } else if (std::strcmp(argv[i], "--prefix-cache") == 0 && i + 1 < argc) {
            prefix_cache_enabled = std::atoi(argv[++i]);
            if (prefix_cache_enabled != 0 && prefix_cache_enabled != 1) {
                fprintf(stderr, "bad --prefix-cache (expected 0 or 1)\n");
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--mtp-window") == 0 && i + 1 < argc) {
            char* end = nullptr;
            const unsigned long v = std::strtoul(argv[++i], &end, 10);
            if (end == argv[i] || *end != '\0') return kComputeParseError;
            opt.mtp_window = v;
        } else if (std::strcmp(argv[i], "--mtp-sink") == 0 && i + 1 < argc) {
            char* end = nullptr;
            const unsigned long v = std::strtoul(argv[++i], &end, 10);
            if (end == argv[i] || *end != '\0') return kComputeParseError;
            opt.mtp_sink = v;
        } else if (std::strcmp(argv[i], "--working-set-reserve-gib") == 0 && i + 1 < argc) {
            if (!parse_uint(argv[++i], working_set_reserve_gib)) {
                fprintf(stderr, "bad --working-set-reserve-gib\n");
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--prefix-cache-checkpoints") == 0 &&
                   i + 1 < argc) {
            const char* value = argv[++i];
            if (std::strcmp(value, "auto") == 0) {
                prefix_cache_checkpoints = 0;
            } else if (!parse_uint(value, prefix_cache_checkpoints) ||
                       prefix_cache_checkpoints == 0 || prefix_cache_checkpoints > 65535) {
                fprintf(stderr, "bad --prefix-cache-checkpoints (expected auto or 1..65535)\n");
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--prefix-cache-strategy") == 0 &&
                   i + 1 < argc) {
            const char* value = argv[++i];
            if (std::strcmp(value, "radix") == 0) {
                prefix_cache_strategy = 0;
            } else if (std::strcmp(value, "slot") == 0) {
                prefix_cache_strategy = 1;
            } else {
                fprintf(stderr, "bad --prefix-cache-strategy (expected radix or slot)\n");
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--prefix-cache-policy") == 0 &&
                   i + 1 < argc) {
            const char* value = argv[++i];
            if (!shelf::inference::prefix::parse_prefix_cache_policy(value, prefix_cache_policy)) {
                fprintf(stderr, "bad --prefix-cache-policy (expected geometric, keep-all, or tip-only)\n");
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--prefix-cache-save-interval") == 0 &&
                   i + 1 < argc) {
            if (!parse_uint(argv[++i], prefix_cache_save_interval) ||
                prefix_cache_save_interval > 65536u) {
                fprintf(stderr, "bad --prefix-cache-save-interval (expected 0..65536)\n");
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--kv-tier-dir") == 0 && i + 1 < argc) {
            opt.kv_tier_dir = argv[++i];
            if (opt.kv_tier_dir.find_first_not_of(" \t\r\n") == std::string::npos) {
                fprintf(stderr, "bad --kv-tier-dir (expected non-empty path)\n");
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--kv-tier-l2-mib") == 0 && i + 1 < argc) {
            tier_capacity_set = true;
            if (!parse_nonnegative_integer(argv[++i], opt.kv_tier_l2_mib) ||
                opt.kv_tier_l2_mib == 0 || opt.kv_tier_l2_mib > max_tier_mib) {
                fprintf(stderr, "bad --kv-tier-l2-mib\n");
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--kv-tier-l3-mib") == 0 && i + 1 < argc) {
            tier_capacity_set = true;
            if (!parse_nonnegative_integer(argv[++i], opt.kv_tier_l3_mib) ||
                opt.kv_tier_l3_mib == 0 || opt.kv_tier_l3_mib > max_tier_mib) {
                fprintf(stderr, "bad --kv-tier-l3-mib\n");
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--kv-vram-tokens") == 0 && i + 1 < argc) {
            if (!parse_uint(argv[++i], opt.kv_vram_tokens) || opt.kv_vram_tokens > UINT32_MAX) {
                fprintf(stderr, "bad --kv-vram-tokens\n");
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--kv-vram-sink-tokens") == 0 && i + 1 < argc) {
            if (!parse_uint(argv[++i], opt.kv_vram_sink_tokens) ||
                opt.kv_vram_sink_tokens >= shelf::state::kDefaultVramSinkTokens) {
                fprintf(stderr, "bad --kv-vram-sink-tokens\n");
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--kv-l2-cache-mb") == 0 && i + 1 < argc) {
            if (!shelf::state::parse_kv_l2_cache_mb(argv[++i], opt.kv_l2_cache)) {
                fprintf(stderr, "bad --kv-l2-cache-mb (expected auto, 0, or positive MiB)\n");
                return kComputeParseError;
            }
            opt.kv_l2_cache_set = true;
        } else if (std::strcmp(argv[i], "--serve-stdio") == 0) {
            serve_stdio = true;
        } else if (std::strcmp(argv[i], "--moe-cpu") == 0) {
            opt.tuning.moe_cpu = true;
        } else if (std::strcmp(argv[i], "--moe-host-experts") == 0 && i + 1 < argc) {
            unsigned long value = 0;
            if (!parse_uint(argv[++i], value)) {
                fprintf(stderr, "bad --moe-host-experts\n");
                return kComputeParseError;
            }
            opt.tuning.moe_host_experts = static_cast<std::uint32_t>(value);
        } else if (std::strcmp(argv[i], "--moe-cache-swap-budget") == 0 && i + 1 < argc) {
            unsigned long value = 0;
            if (!parse_uint(argv[++i], value)) {
                fprintf(stderr, "bad --moe-cache-swap-budget\n");
                return kComputeParseError;
            }
            opt.tuning.moe_cache.swap_budget = static_cast<std::uint32_t>(value);
        } else if (std::strcmp(argv[i], "--moe-cache-min-gain") == 0 && i + 1 < argc) {
            unsigned long value = 0;
            if (!parse_uint(argv[++i], value)) {
                fprintf(stderr, "bad --moe-cache-min-gain\n");
                return kComputeParseError;
            }
            opt.tuning.moe_cache.min_gain = static_cast<std::uint32_t>(value);
        } else if (std::strcmp(argv[i], "--moe-cache-rebalance-steps") == 0 && i + 1 < argc) {
            unsigned long value = 0;
            if (!parse_uint(argv[++i], value)) {
                fprintf(stderr, "bad --moe-cache-rebalance-steps\n");
                return kComputeParseError;
            }
            opt.tuning.moe_cache.rebalance_steps = static_cast<std::uint32_t>(value);
        } else if (std::strcmp(argv[i], "--moe-cache-rebalance-routes") == 0 && i + 1 < argc) {
            unsigned long value = 0;
            if (!parse_uint(argv[++i], value)) {
                fprintf(stderr, "bad --moe-cache-rebalance-routes\n");
                return kComputeParseError;
            }
            opt.tuning.moe_cache.rebalance_routes = static_cast<std::uint32_t>(value);
        } else if (std::strcmp(argv[i], "--moe-cache-oracle") == 0 && i + 1 < argc) {
            unsigned long value = 0;
            if (!parse_uint(argv[++i], value) || value > 1u) {
                fprintf(stderr, "bad --moe-cache-oracle (expected 0 or 1)\n");
                return kComputeParseError;
            }
            opt.tuning.moe_cache.oracle = value != 0u;
        } else if (std::strcmp(argv[i], "--moe-cache-decay") == 0 && i + 1 < argc) {
            unsigned long value = 0;
            if (!parse_uint(argv[++i], value) || value == 0u) {
                fprintf(stderr, "bad --moe-cache-decay\n");
                return kComputeParseError;
            }
            opt.tuning.moe_cache.decay = static_cast<std::uint32_t>(value);
        } else if (std::strcmp(argv[i], "--moe-cache-log-interval") == 0 && i + 1 < argc) {
            unsigned long value = 0;
            if (!parse_uint(argv[++i], value) || value == 0u) {
                fprintf(stderr, "bad --moe-cache-log-interval\n");
                return kComputeParseError;
            }
            opt.tuning.moe_cache.log_interval = static_cast<std::uint32_t>(value);
        } else if (std::strcmp(argv[i], "--ple-hot-cache-gib") == 0 && i + 1 < argc) {
            unsigned long value = 0;
            if (!parse_uint(argv[++i], value)) {
                fprintf(stderr, "bad --ple-hot-cache-gib (expected a non-negative integer)\n");
                return kComputeParseError;
            }
            opt.tuning.ple_hot_cache_gib = static_cast<std::uint32_t>(value);
        } else if (std::strcmp(argv[i], "--lm-head-int8") == 0 && i + 1 < argc) {
            unsigned long value = 0;
            if (!parse_uint(argv[++i], value) || value > 1u) {
                fprintf(stderr, "bad --lm-head-int8 (expected 0 or 1)\n");
                return kComputeParseError;
            }
            opt.tuning.lm_head_int8 = value != 0u;
        } else if (std::strcmp(argv[i], "--pcie-frac") == 0 && i + 1 < argc) {
            float value = 0.0f;
            if (!parse_float(argv[++i], value) || value <= 0.0f || value > 1.0f) {
                fprintf(stderr, "bad --pcie-frac (expected 0 < F <= 1)\n");
                return kComputeParseError;
            }
            opt.tuning.pcie_frac = static_cast<double>(value);
        } else if (std::strcmp(argv[i], "--pcie-gbps") == 0 && i + 1 < argc) {
            float value = 0.0f;
            if (!parse_float(argv[++i], value) || value <= 0.0f) {
                fprintf(stderr, "bad --pcie-gbps\n");
                return kComputeParseError;
            }
            opt.tuning.pcie_gbps = static_cast<double>(value);
        } else if (std::strcmp(argv[i], "--ple-prefetch") == 0 && i + 1 < argc) {
            unsigned long value = 0;
            if (!parse_uint(argv[++i], value) || value > 1u) {
                fprintf(stderr, "bad --ple-prefetch (expected 0 or 1)\n");
                return kComputeParseError;
            }
            opt.tuning.ple_prefetch = value != 0u;
        } else if (std::strcmp(argv[i], "--ple-prefault") == 0 && i + 1 < argc) {
            unsigned long value = 0;
            if (!parse_uint(argv[++i], value) || value > 1u) {
                fprintf(stderr, "bad --ple-prefault (expected 0 or 1)\n");
                return kComputeParseError;
            }
            opt.tuning.ple_prefault = value != 0u;
        } else if (std::strcmp(argv[i], "--dflash2-prefill-rows") == 0 && i + 1 < argc) {
            unsigned long value = 0;
            if (!parse_uint(argv[++i], value) || value == 0u) {
                fprintf(stderr, "bad --dflash2-prefill-rows\n");
                return kComputeParseError;
            }
            opt.tuning.dflash2_prefill_rows = static_cast<std::uint32_t>(value);
        } else if (std::strcmp(argv[i], "--dflash2-radix-topn") == 0 && i + 1 < argc) {
            unsigned long value = 0;
            if (!parse_uint(argv[++i], value) || value == 0u) {
                fprintf(stderr, "bad --dflash2-radix-topn\n");
                return kComputeParseError;
            }
            opt.tuning.dflash2_radix_topn = static_cast<std::uint32_t>(value);
        } else if (std::strcmp(argv[i], "--tp-transport") == 0 && i + 1 < argc) {
            opt.tuning.tp_transport = argv[++i];
        } else if (std::strcmp(argv[i], "--spec-verify-budget") == 0 && i + 1 < argc) {
            unsigned long value = 0;
            if (!parse_uint(argv[++i], value) || value > 8192u) {
                fprintf(stderr, "bad --spec-verify-budget (expected integer in 0..8192)\n");
                return kComputeParseError;
            }
            opt.spec_verify_budget = value;
        } else if (std::strcmp(argv[i], "--spec-budget-policy") == 0 && i + 1 < argc) {
            if (!shelf::runtime::parse_spec_budget_policy(argv[++i], opt.spec_budget_policy)) {
                fprintf(stderr, "bad --spec-budget-policy (expected auto|concentrate|balanced)\n");
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--loop-adapter") == 0 && i + 1 < argc) {
            opt.loop_adapter = argv[++i];
        } else if (std::strcmp(argv[i], "--loop-depth") == 0 && i + 1 < argc) {
            unsigned long value = 0;
            if (!parse_uint(argv[++i], value) || value == 0u || value > 32u) {
                fprintf(stderr, "bad --loop-depth (expected integer in 1..32)\n");
                return kComputeParseError;
            }
            opt.loop_depth = value;
        } else if (std::strcmp(argv[i], "--loop-gate") == 0 && i + 1 < argc) {
            if (!shelf::runtime::parse_loop_gate_mode(argv[++i], opt.loop_gate)) {
                fprintf(stderr, "bad --loop-gate (expected think|always|off)\n");
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--loop-cd-alpha") == 0 && i + 1 < argc) {
            float value = 0.0f;
            if (!parse_float(argv[++i], value) || !std::isfinite(value) || value > 2.0f) {
                fprintf(stderr, "bad --loop-cd-alpha (expected finite alpha <= 2; negative selects auto)\n");
                return kComputeParseError;
            }
            opt.loop_cd_alpha = value;
        } else if (std::strcmp(argv[i], "--ja-langmix-guard") == 0) {
            opt.ja_langmix_guard = true;
        } else if (std::strcmp(argv[i], "--logit-bias-file") == 0 && i + 1 < argc) {
            opt.logit_bias_file = argv[++i];
            if (opt.logit_bias_file.empty()) {
                fprintf(stderr, "bad --logit-bias-file (expected non-empty path)\n");
                return kComputeParseError;
            }
        } else {
            fprintf(stderr, "unknown argument: %s\n", argv[i]);
            compute_usage(argv[0]);
            return kComputeParseError;
        }
    }

    if (tier_capacity_set && opt.kv_tier_dir.empty()) {
        fprintf(stderr, "--kv-tier-l2-mib / --kv-tier-l3-mib require --kv-tier-dir\n");
        return kComputeParseError;
    }
    if (opt.mtp_drafts_zero && opt.mtp_mode == shelf::models::MtpMode::ForceOn) {
        fprintf(stderr, "--mtp and --mtp-drafts 0 are mutually exclusive\n");
        return kComputeParseError;
    }
    if (opt.mtp_drafts_explicit && !opt.mtp_drafts_zero &&
        opt.mtp_mode == shelf::models::MtpMode::ForceOff) {
        fprintf(stderr, "--no-mtp and --mtp-drafts > 0 are mutually exclusive\n");
        return kComputeParseError;
    }
    if (opt.mtp_mode == shelf::models::MtpMode::Auto) {
        if (opt.mtp_drafts_zero) {
            opt.mtp_mode = shelf::models::MtpMode::ForceOff;
            opt.mtp = false;
        } else if (!opt.mtp_dir.empty() || (opt.mtp_drafts_explicit && opt.mtp_drafts > 0u)) {
            opt.mtp_mode = shelf::models::MtpMode::ForceOn;
            opt.mtp = true;
        }
    }
    return kComputeParseOk;
}

int resolve_compute_parallel_options(ComputeOptions& opt) {
    if (opt.devices.size() <= 1u || opt.tp_explicit || opt.expert_parallel_explicit ||
        opt.pipeline_parallel_explicit || opt.backbone_tp_explicit) {
        return kComputeParseOk;
    }
    if (opt.model_dir.empty()) {
        fprintf(stderr, "model-dir required\n");
        return kComputeParseError;
    }
    {
        std::vector<int> unique_devices = opt.devices;
        std::sort(unique_devices.begin(), unique_devices.end());
        if (std::adjacent_find(unique_devices.begin(), unique_devices.end()) !=
            unique_devices.end()) {
            fprintf(stderr, "--device entries must be unique\n");
            return kComputeParseError;
        }
    }
    auto auto_res = shelf::models::resolve_auto_parallel_config(
        opt.model_dir, static_cast<std::uint32_t>(opt.devices.size()));
    if (!auto_res.ok()) {
        fprintf(stderr, "%s\n", auto_res.status().message().c_str());
        return kComputeParseError;
    }
    opt.tp = auto_res.value().tensor_parallel;
    opt.expert_parallel = auto_res.value().expert_parallel;
    opt.backbone_tp = auto_res.value().backbone_tp;
    opt.parallel_auto = true;
    return kComputeParseOk;
}

int validate_compute_options(const ComputeOptions& opt) {
    const auto& model_dir = opt.model_dir;
    const auto& input_ids_file = opt.input_ids_file;
    const auto& max_new_tokens = opt.max_new_tokens;
    const auto& max_seq_len = opt.max_seq_len;
    const auto& arena_gib = opt.arena_gib;
    const auto& page_tokens = opt.page_tokens;
    const auto& max_concurrent_requests = opt.max_concurrent_requests;
    const auto& devices = opt.devices;
    const auto& tp = opt.tp;
    const auto& expert_parallel = opt.expert_parallel;
    const auto& pipeline_parallel = opt.pipeline_parallel;
    const shelf::runtime::DecodeBackend& decode_backend = opt.decode_backend;
    const auto& verify_weights = opt.verify_weights;
    const auto& dump_logits_path = opt.dump_logits_path;
    const auto& serve_stdio = opt.serve_stdio;
    const shelf::runtime::SamplingConfig& sampling = opt.sampling;
    const auto& dflash2_model_dir = opt.dflash2_model_dir;
    const auto& dflash2_drafts = opt.dflash2_drafts;
    const auto& dflash2_stats = opt.dflash2_stats;
    const auto& mtp = opt.mtp;
    const auto& mtp_drafts = opt.mtp_drafts;
    const auto& mtp_stats = opt.mtp_stats;
    const auto& prefix_cache_enabled = opt.prefix_cache_enabled;
    const auto& prefix_cache_checkpoints = opt.prefix_cache_checkpoints;
    const auto& working_set_reserve_gib = opt.working_set_reserve_gib;
    if (opt.dflash2_adaptive_set && opt.no_dflash2_adaptive_set) {
        fprintf(stderr, "--dflash2-adaptive and --no-dflash2-adaptive are mutually exclusive\n");
        return kComputeParseError;
    }
    if (opt.dflash2_adaptive_set && dflash2_model_dir.empty()) {
        fprintf(stderr, "--dflash2-adaptive requires --dflash2-model-dir\n");
        return kComputeParseError;
    }
    if (opt.no_dflash2_adaptive_set && dflash2_model_dir.empty()) {
        fprintf(stderr, "--no-dflash2-adaptive requires --dflash2-model-dir\n");
        return kComputeParseError;
    }
    if (model_dir.empty()) {
        fprintf(stderr, "model-dir required\n");
        return kComputeParseError;
    }
    if (tp != 1 && tp != 2 && tp != 4) {
        fprintf(stderr, "--tensor-parallel must be 1, 2 or 4\n");
        return kComputeParseError;
    }
    if (opt.backbone_tp > 1 && (tp != 1 || expert_parallel <= 1 || (expert_parallel % opt.backbone_tp) != 0)) {
        fprintf(stderr, "--backbone-tp > 1 requires --tensor-parallel 1 and --expert-parallel divisible by --backbone-tp\n");
        return kComputeParseError;
    }
    const std::size_t parallel_width =
        static_cast<std::size_t>(pipeline_parallel) *
        static_cast<std::size_t>(expert_parallel) *
        static_cast<std::size_t>(tp);
    if (devices.size() != parallel_width) {
        fprintf(stderr,
                "--device expects %zu entries for pipeline_parallel %lu * expert_parallel %lu "
                "* tensor_parallel %lu, got %zu\n",
                parallel_width, pipeline_parallel, expert_parallel, tp, devices.size());
        return kComputeParseError;
    }
    if (pipeline_parallel > 1) {
        if (!dflash2_model_dir.empty()) {
            fprintf(stderr, "--pipeline-parallel does not support DFlash2 speculative decoding\n");
            return kComputeParseError;
        }
        if (!dump_logits_path.empty()) {
            fprintf(stderr, "--pipeline-parallel does not support --dump-logits\n");
            return kComputeParseError;
        }
        if (!opt.hidden_taps.empty()) {
            fprintf(stderr, "--pipeline-parallel does not support --hidden-taps\n");
            return kComputeParseError;
        }
    }
    {
        std::vector<int> unique_devices = devices;
        std::sort(unique_devices.begin(), unique_devices.end());
        if (std::adjacent_find(unique_devices.begin(), unique_devices.end()) !=
            unique_devices.end()) {
            fprintf(stderr, "--device entries must be unique\n");
            return kComputeParseError;
        }
    }

    const bool dflash_enabled = !dflash2_model_dir.empty();
    if (opt.dflash2_tree_budget_auto && dflash2_drafts != 7) {
        fprintf(stderr, "auto tree budget requires 7 drafts\n");
        return kComputeParseError;
    }
    if (opt.dflash2_tree_budget != 0 && opt.dflash2_tree_budget < dflash2_drafts + 1) {
        fprintf(stderr, "tree budget must include anchor and all draft positions\n");
        return kComputeParseError;
    }
    if (serve_stdio && opt.dflash2_tree_budget > 32) {
        fprintf(stderr, "serve dflash2 tree budget must be at most 32 rows\n");
        return kComputeParseError;
    }
    if (serve_stdio && opt.dflash2_tree_budget > dflash2_drafts + 1 &&
        std::getenv("SHELF_GDN_VERIFY_CHUNKED") != nullptr &&
        (std::getenv("SHELF_GDN_VERIFY_CHUNKED")[0] == '\0' ||
         std::getenv("SHELF_GDN_VERIFY_CHUNKED")[0] == '0')) {
        fprintf(stderr, "serve dflash2 tree requires chunked GDN verify\n");
        return kComputeParseError;
    }
    if (opt.dflash2_tree && (!dflash_enabled || (serve_stdio && opt.dflash2_tree_budget == 0) || tp != 1 || sampling.temperature != 0.0f)) {
        fprintf(stderr, "--dflash2-tree-extra requires single-request DFlash2, TP=1, and greedy sampling\n");
        return kComputeParseError;
    }
    if (dflash_enabled) {
        if (!dump_logits_path.empty()) {
            fprintf(stderr, "dflash2 speculative decoding does not support --dump-logits\n");
            return kComputeParseError;
        }
    }
    std::error_code path_error;
    if (!opt.kv_tier_dir.empty()) {
        const auto status = std::filesystem::status(opt.kv_tier_dir, path_error);
        if (status.type() != std::filesystem::file_type::not_found &&
            !std::filesystem::is_directory(status)) {
            fprintf(stderr, "invalid --kv-tier-dir directory\n");
            return kComputeParseError;
        }
        if (!prefix_cache_enabled) {
            fprintf(stderr, "--kv-tier-dir requires --prefix-cache 1\n");
            return kComputeParseError;
        }
        if (tp != 1u || expert_parallel != 1u || pipeline_parallel != 1u) {
            fprintf(stderr,
                    "--kv-tier-dir requires single-rank execution (--tensor-parallel 1, --expert-parallel 1, --pipeline-parallel 1)\n");
            return kComputeParseError;
        }
    }
    const bool mtp_forced_on = opt.mtp_mode == shelf::models::MtpMode::ForceOn || mtp;
    if (opt.mtp_drafts_zero && opt.mtp_mode == shelf::models::MtpMode::ForceOn) {
        fprintf(stderr, "--mtp and --mtp-drafts 0 are mutually exclusive\n");
        return kComputeParseError;
    }
    if (opt.mtp_drafts_explicit && !opt.mtp_drafts_zero &&
        opt.mtp_mode == shelf::models::MtpMode::ForceOff) {
        fprintf(stderr, "--no-mtp and --mtp-drafts > 0 are mutually exclusive\n");
        return kComputeParseError;
    }
    if (!opt.mtp_dir.empty() &&
        (opt.mtp_mode == shelf::models::MtpMode::ForceOff || opt.mtp_drafts_zero ||
         tp != 1u || expert_parallel != 1u || pipeline_parallel != 1u)) {
        fprintf(stderr, "--mtp-dir requires --mtp on one device\n");
        return kComputeParseError;
    }
    if (!opt.mtp_dir.empty() && !std::filesystem::is_directory(opt.mtp_dir, path_error)) {
        fprintf(stderr, "mtp directory not found: %s\n", opt.mtp_dir.c_str());
        return kComputeParseError;
    }
    if (opt.loop_depth > 1u && opt.loop_adapter.empty()) {
        fprintf(stderr, "--loop-depth > 1 requires --loop-adapter\n");
        return kComputeParseError;
    }
    if (!opt.loop_adapter.empty() && (tp != 1 || pipeline_parallel != 1 || expert_parallel != 1 ||
                                      (mtp_forced_on && opt.loop_depth != 1u))) {
        fprintf(stderr, "--loop-adapter requires single-GPU dense Qwen3.5 or Qwen3.8-Flash-Next; MTP is unsupported at T > 1\n");
        return kComputeParseError;
    }
    if (opt.ngram_cache && (mtp_forced_on || dflash_enabled)) {
        fprintf(stderr, "--ngram-cache is mutually exclusive with --mtp and --dflash2-model-dir\n");
        return kComputeParseError;
    }
    if (mtp_forced_on) {
        if (dflash_enabled) {
            fprintf(stderr, "--mtp and --dflash2-model-dir are mutually exclusive\n");
            return kComputeParseError;
        }
        if (pipeline_parallel != 1) {
            fprintf(stderr, "--mtp currently requires --pipeline-parallel 1\n");
            return kComputeParseError;
        }
        if (!dump_logits_path.empty()) {
            fprintf(stderr, "MTP speculative decoding does not support --dump-logits\n");
            return kComputeParseError;
        }
        if (mtp_drafts > shelf::models::max_mtp_drafts()) {
            fprintf(stderr, "--mtp-drafts exceeds %u\n",
                    shelf::models::max_mtp_drafts());
            return kComputeParseError;
        }
    }


    if (opt.ngram && opt.no_ngram) {
        fprintf(stderr, "--ngram and --no-ngram are mutually exclusive\n");
        return kComputeParseError;
    }
    if (opt.ngram_min_match > opt.ngram_max_match) {
        fprintf(stderr, "--ngram-max-match must be >= --ngram-min-match\n");
        return kComputeParseError;
    }
    if (opt.ngram && pipeline_parallel != 1) {
        fprintf(stderr, "--ngram currently requires --pipeline-parallel 1\n");
        return kComputeParseError;
    }

    {
        const shelf::Status sampling_status =
            shelf::runtime::validate_sampling_config(sampling);
        if (!sampling_status.ok()) {
            fprintf(stderr, "invalid sampling option: %s\n",
                    sampling_status.message().c_str());
            return kComputeParseError;
        }
    }

    if (opt.post_thinking.any_set()) {
        if (serve_stdio) {
            fprintf(stderr, "--post-thinking-* cannot be set on CLI with --serve-stdio; pass post_thinking per JSON request\n");
            return kComputeParseError;
        }
        if (!opt.post_thinking.has_sampling_override()) {
            fprintf(stderr, "--post-thinking-close-token/--post-thinking-open-token requires at least one --post-thinking-* sampling override\n");
            return kComputeParseError;
        }
        const auto merged = opt.post_thinking.apply(sampling);
        const shelf::Status post_sampling_status =
            shelf::runtime::validate_sampling_config(merged);
        if (!post_sampling_status.ok()) {
            fprintf(stderr, "invalid post-thinking sampling option: %s\n",
                    post_sampling_status.message().c_str());
            return kComputeParseError;
        }
        if (opt.post_thinking.open_token_set && opt.post_thinking.close_token_set &&
            opt.post_thinking.open_token == opt.post_thinking.close_token) {
            fprintf(stderr, "--post-thinking-open-token and --post-thinking-close-token must differ\n");
            return kComputeParseError;
        }
        if (opt.dflash2_tree && merged.temperature != 0.0f) {
            fprintf(stderr, "--dflash2-tree-extra requires greedy post-thinking sampling\n");
            return kComputeParseError;
        }
    }

    return kComputeParseOk;
}

int resolve_compute_defaults(ComputeOptions& opt,
                             const shelf::models::ResolvedModelOptions& resolved,
                             std::string* error_out) {
    auto fail = [&](const std::string& msg) {
        if (error_out != nullptr) {
            *error_out = msg;
        } else {
            fprintf(stderr, "%s\n", msg.c_str());
        }
        return kComputeParseError;
    };

    opt.kv_cache_dtype_auto = (opt.kv_cache_dtype == "auto");
    if (opt.kv_cache_dtype == "auto") {
        if (resolved.supports_rotg4_kv) {
            opt.kv_cache_dtype = opt.kv_tier_dir.empty() ? "rotg4:k4v4" : "rotg4:k4v4:s0";
        } else {
            opt.kv_cache_dtype = "bf16";
        }
    }

    if (opt.mtp_mode == shelf::models::MtpMode::ForceOff) {
        opt.mtp = false;
        opt.mtp_auto = false;
    } else if (opt.mtp_mode == shelf::models::MtpMode::ForceOn) {
        if (!resolved.supports_embedded_mtp) {
            return fail(resolved.display_family + ": MTP speculative decoding is not supported");
        }
        if (!opt.mtp_dir.empty() && resolved.model_class != shelf::models::ModelClass::Moe) {
            return fail("--mtp-dir requires a Qwen3.5 MoE checkpoint");
        }
        if (opt.mtp_dir.empty() && !resolved.has_embedded_mtp_weights) {
            return fail("MTP requested (--mtp) but checkpoint has no embedded MTP weights");
        }
        opt.mtp = true;
        opt.mtp_auto = false;
    } else {
        opt.mtp_auto = true;
        const bool competing_spec = compute_dflash_enabled(opt) || opt.ngram ||
                                    !opt.dump_logits_path.empty() ||
                                    opt.pipeline_parallel != 1u ||
                                    (!opt.loop_adapter.empty() && opt.loop_depth != 1u);
        const bool topology_ok =
            resolved.supports_embedded_mtp &&
            (resolved.embedded_mtp_per_rank || (opt.tp == 1u && opt.expert_parallel == 1u));
        opt.mtp = !competing_spec && topology_ok && resolved.has_embedded_mtp_weights;
    }

    if (opt.max_seq_len_auto) {
        uint32_t target_max_seq = shelf::runtime::kDefaultAutoMaxSeqLenCap;
        if (resolved.native_max_seq_len != 0u) {
            target_max_seq = std::min(target_max_seq, resolved.native_max_seq_len);
        }
        opt.max_seq_len = target_max_seq;
    }
    return kComputeParseOk;
}

int resolve_compute_default_options(ComputeOptions& opt,
                                    shelf::models::ModelRuntimeRequest& requested_out,
                                    shelf::models::ResolvedModelOptions& resolved_out,
                                    std::string* error_out) {
    auto fail = [&](const std::string& msg) {
        if (error_out != nullptr) {
            *error_out = msg;
        } else {
            fprintf(stderr, "%s\n", msg.c_str());
        }
        return kComputeParseError;
    };

    shelf::models::ModelRuntimeRequest requested;
    requested.model_dir = opt.model_dir;
    requested.rope_factor = opt.rope_factor;
    requested.max_seq_len = opt.max_seq_len_auto ? 0u : static_cast<uint32_t>(opt.max_seq_len);
    requested.tensor_parallel = static_cast<uint32_t>(opt.tp);
    requested.expert_parallel = static_cast<uint32_t>(opt.expert_parallel);
    requested.pipeline_parallel = static_cast<uint32_t>(opt.pipeline_parallel);
    requested.mtp = (opt.mtp_mode == shelf::models::MtpMode::ForceOn);
    requested.mtp_drafts = static_cast<uint32_t>(opt.mtp_drafts);
    requested.dflash2 = compute_dflash_enabled(opt);
    requested.dflash2_drafts = static_cast<uint32_t>(opt.dflash2_drafts);
    if (requested.mtp && opt.tp > 1) {
        requested.private_target_weights = true;
        requested.private_target_lm_head = true;
    }
    if (compute_dflash_enabled(opt) && opt.tp > 1) {
        requested.private_target_weights = requested.mtp;
        requested.private_target_lm_head = requested.mtp;
    }

    auto resolved_result = shelf::models::resolve_model_options(requested);
    if (!resolved_result.ok()) {
        return fail(resolved_result.status().message());
    }
    shelf::models::ResolvedModelOptions resolved = resolved_result.release();
    const int def_rc = resolve_compute_defaults(opt, resolved, error_out);
    if (def_rc != kComputeParseOk) return def_rc;

    const bool mtp_changed = (requested.mtp != opt.mtp);
    requested.mtp = opt.mtp;
    requested.max_seq_len = static_cast<uint32_t>(opt.max_seq_len);
    if (opt.mtp && opt.tp > 1) {
        requested.private_target_weights = true;
        requested.private_target_lm_head = true;
    } else if (compute_dflash_enabled(opt) && opt.tp > 1) {
        requested.private_target_weights = false;
        requested.private_target_lm_head = false;
    }
    if (mtp_changed && opt.tp > 1) {
        auto rerun = shelf::models::resolve_model_options(requested);
        if (!rerun.ok()) return fail(rerun.status().message());
        resolved = rerun.release();
    }
    resolved.max_seq_len = static_cast<uint32_t>(opt.max_seq_len);
    requested_out = std::move(requested);
    resolved_out = std::move(resolved);
    return kComputeParseOk;
}

std::string format_kv_cache_dtype(shelf::kernel::KVCacheDType dtype,
                                  const shelf::kernel::RotG4KVCacheFormat& format) {
    if (dtype == shelf::kernel::KVCacheDType::FP8_E4M3) return "fp8";
    if (dtype == shelf::kernel::KVCacheDType::ROTG4) {
        std::string out = "rotg4:k" + std::to_string(format.k_bits) + "v" +
                          std::to_string(format.v_bits);
        if (format.sink_tokens == 0u) out += ":s0";
        return out;
    }
    return "bf16";
}

bool resolve_post_thinking_options(const ComputeOptions& opt,
                                   uint32_t vocab_size,
                                   shelf::runtime::PostThinkingSampling& out,
                                   std::string& error) {
    out = shelf::runtime::PostThinkingSampling{};
    if (!opt.post_thinking.has_sampling_override()) {
        return true;
    }
    int32_t open_token = opt.post_thinking.open_token_set ? opt.post_thinking.open_token : -1;
    int32_t close_token = opt.post_thinking.close_token_set ? opt.post_thinking.close_token : -1;
    if (!opt.post_thinking.close_token_set || !opt.post_thinking.open_token_set) {
        int32_t auto_open = -1;
        int32_t auto_close = -1;
        std::string lookup_err;
        if (lookup_thinking_tokens_from_model_dir(opt.model_dir, auto_open, auto_close,
                                                  lookup_err)) {
            if (!opt.post_thinking.close_token_set) close_token = auto_close;
            if (!opt.post_thinking.open_token_set) open_token = auto_open;
        } else if (!opt.post_thinking.close_token_set) {
            error = "failed to resolve </think> token for --post-thinking-*: " + lookup_err;
            return false;
        }
    }
    if (close_token < 0) {
        error = "could not resolve </think> token from tokenizer.json; pass --post-thinking-close-token";
        return false;
    }
    out.enabled = true;
    out.open_token = open_token;
    out.close_token = close_token;
    out.sampling = opt.post_thinking.apply(opt.sampling);
    const shelf::Status status = shelf::runtime::validate_post_thinking_sampling(out, vocab_size);
    if (!status.ok()) {
        error = status.message();
        return false;
    }
    return true;
}

}  // namespace shelf::app
