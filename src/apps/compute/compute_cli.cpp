#include "compute_cli.h"
#include "cli_help.h"
#include <iterator>
#include "device_list.h"
#include "arena_budget.h"
#include "sampling_value.h"
#include <shelf/kernels/kv_types.h>
#include <shelf/runtime/dflash2/dflash2_config.h>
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
#include <limits>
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

bool parse_u64(const char* s, uint64_t& out) {
    if (s == nullptr || *s == '\0') return false;
    char* end = nullptr;
    out = std::strtoull(s, &end, 10);
    return end != s && *end == '\0';
}

}  // namespace

void compute_usage(const char* prog, bool all) {
    static constexpr CliHelpEntry entries[] = {
        {"--model-dir PATH", "BF16 or quantized model directory (required)", CliHelpTier::Basic},
        {"--input-ids-file PATH", "whitespace separated or PSKLDTOK binary prompt token ids", CliHelpTier::Basic},
        {"--max-new-tokens N", "max tokens to generate (default 32)", CliHelpTier::Basic},
        {"--max-seq-len N|auto", "max sequence length or auto (default auto within model/VRAM limits)", CliHelpTier::Basic},
        {"--arena-gib N|auto|-N", "arena GiB: N > 0.3 gives N - 0.3; -N = total VRAM minus (N + 0.3), or auto (default auto)", CliHelpTier::Basic},
        {"--max-concurrent-requests N", "max in-flight requests (default 4)", CliHelpTier::Basic},
        {"--max-num-batched-tokens N", "token budget per scheduled step and executor row bucket (default 2048)", CliHelpTier::Basic},
        {"--prefill-chunk N", "prompt tokens per prefill step and row bucket cap (default 512)", CliHelpTier::Basic},
        {"--device N|N,M", "distinct GPU indices (default 0); select TP for supported multi-GPU models", CliHelpTier::Basic},
        {"--tensor-parallel N", "tensor parallel degree: a power of two (default 1 outside auto mode)", CliHelpTier::Basic},
        {"--kv-cache-dtype TYPE", "auto | bf16 | fp8 | rotg4[:k4v4|k5v4][:s16] (default auto)", CliHelpTier::Basic},
        {"--temperature F", "sampling temperature (default 0 = greedy)", CliHelpTier::Basic},
        {"--top-p F", "nucleus sampling threshold in (0, 1] (default 1)", CliHelpTier::Basic},
        {"--top-k N", "keep the N highest logits (default 0 = disabled)", CliHelpTier::Basic},
        {"--seed N", "sampling seed (default 0)", CliHelpTier::Basic},
        {"--dflash2-model-dir PATH", "DFlash2 draft model directory; enables speculative decoding", CliHelpTier::Basic},
        {"--mtp", "force-enable the checkpoint MTP block (default auto)", CliHelpTier::Basic},
        {"--no-mtp", "disable MTP drafting", CliHelpTier::Basic},
        {"--mtp-drafts N", "speculative draft tokens per round (0 disables MTP)", CliHelpTier::Basic},
        {"--spec-verify-budget N", "total speculative verify row budget per step (default 0 = auto)", CliHelpTier::Basic},
        {"--prefix-cache 0|1", "enable prefix cache (default 1)", CliHelpTier::Basic},
        {"--serve-stdio", "serve JSON Lines generation requests on stdin/stdout", CliHelpTier::Basic},
        {"-h, --help", "show Basic options", CliHelpTier::Basic},
        {"--help-all", "show Basic, Advanced, and Debug / experimental options", CliHelpTier::Basic},
        {"--page-tokens N", "paged KV page size in tokens (default 16)", CliHelpTier::Advanced},
        {"--prefill-decode-interval N", "prioritize decode after N consecutive prefills (default 1; 0 disables)", CliHelpTier::Advanced},
        {"--resolve-parallel", "print TP as JSON and exit before GPU initialization", CliHelpTier::Advanced},
        {"--rope-factor MODE", "auto | 1 | 2 | 4; static YaRN rope factor (default auto)", CliHelpTier::Advanced},
        {"--min-p F", "min-p threshold in [0, 1] (default 0 = disabled)", CliHelpTier::Advanced},
        {"--presence-penalty F", "presence penalty in [-2, 2] (default 0 = disabled)", CliHelpTier::Advanced},
        {"--moe-cpu", "use AVX2 cold experts (single GPU, EXL3)", CliHelpTier::Advanced},
        {"--moe-host-experts N", "routed experts per layer kept in host memory (default 0)", CliHelpTier::Advanced},
        {"--dflash2-tree-budget N|auto", "tree verify rows (default 0 = chain)", CliHelpTier::Advanced},
        {"--dflash2-drafts N", "speculative draft tokens per round (default 7)", CliHelpTier::Advanced},
        {"--dflash2-adaptive", "adjust DFlash2 draft count from acceptance and parallelism (default ON)", CliHelpTier::Advanced},
        {"--no-dflash2-adaptive", "disable dynamic DFlash2 draft count", CliHelpTier::Advanced},
        {"--dflash2-max-sessions N", "requests that may speculate at once (default min(max-concurrent-requests, 8))", CliHelpTier::Advanced},
        {"--spec-budget-policy MODE", "auto | concentrate | balanced (default auto)", CliHelpTier::Advanced},
        {"--ngram-cache", "use standalone online n-gram drafting without MTP or DFlash2", CliHelpTier::Advanced},
        {"--ngram", "enable online n-gram / suffix speculative decoding", CliHelpTier::Advanced},
        {"--no-ngram", "disable online n-gram hybrid speculation", CliHelpTier::Advanced},
        {"--vision", "enable vision input (also SHELF_VISION=1)", CliHelpTier::Advanced},
        {"--no-vision", "disable vision and override --vision / SHELF_VISION", CliHelpTier::Advanced},
        {"--vision-device auto|gpu|cpu", "Vision execution device (default auto; SHELF_VISION_DEVICE=cpu)", CliHelpTier::Advanced},
        {"--working-set-reserve-gib N", "arena headroom reserved for the working set (default 0)", CliHelpTier::Advanced},
        {"--prefix-cache-max-entries MODE", "stored host checkpoints: auto | 1..65535 (default auto)", CliHelpTier::Advanced},
        {"--prefix-cache-policy MODE", "geometric | keep-all | tip-only (default geometric)", CliHelpTier::Advanced},
        {"--prefix-cache-save-interval N", "periodic checkpoint spacing; 0 disables it (default 4096)", CliHelpTier::Advanced},
        {"--kv-tier-dir PATH", "optional L2/L3 kv-tier NVMe cache directory", CliHelpTier::Advanced},
        {"--kv-vram-tokens N", "cap RotG4 VRAM KV tokens and offload older pages to Host L2", CliHelpTier::Advanced},
        {"--kv-l2-cache-mb MODE", "far VRAM 8-way LRU cache: auto | 0 | N", CliHelpTier::Advanced},
        {"--loop-adapter PATH", "retrofitted looped Qwen adapter safetensors or directory", CliHelpTier::Advanced},
        {"--loop-depth T", "recurrent middle-layer loop passes (default 2 with adapter)", CliHelpTier::Advanced},
        {"--logit-bias-file PATH", "optional token logit bias file (id:bias or JSON object)", CliHelpTier::Advanced},
        {"--dump-logits PATH", "append per-step sampled logits rows (raw f32)", CliHelpTier::Debug},
        {"--hidden-taps LIST", "comma separated layer ids for intermediate hidden capture", CliHelpTier::Debug},
        {"--ja-langmix-guard", "enable post-thinking Japanese mixed-script guard", CliHelpTier::Debug},
    };
    printf("usage: %s [options]\n\n", prog);
    printf("Shelf inference runtime for Qwen 3.5 dense and grouped-expert models on AMD RDNA4\n");
    printf("Model-specific help: shelf-compute mistral5|hy4|inkling2 --help-all\n\n");
    print_cli_help_entries(stdout, entries, std::size(entries), all);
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
    auto& kv_cache_dtype = opt.kv_cache_dtype;
    auto& dump_logits_path = opt.dump_logits_path;
    auto& hidden_taps = opt.hidden_taps;
    auto& serve_stdio = opt.serve_stdio;
    shelf::scheduling::SamplingConfig& sampling = opt.sampling;
    auto& dflash2_model_dir = opt.dflash2_model_dir;
    auto& dflash2_drafts = opt.dflash2_drafts;
    auto& dflash2_max_sessions = opt.dflash2_max_sessions;
    auto& mtp = opt.mtp;
    auto& mtp_drafts = opt.mtp_drafts;
    auto& ngram = opt.ngram;
    auto& prefix_cache_enabled = opt.prefix_cache_enabled;
    auto& prefix_cache_max_entries = opt.prefix_cache_max_entries;
    auto& prefix_cache_policy = opt.prefix_cache_policy;
    auto& prefix_cache_save_interval = opt.prefix_cache_save_interval;
    auto& working_set_reserve_gib = opt.working_set_reserve_gib;
    auto& rope_factor = opt.rope_factor;
    unsigned long top_k = 0;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--help-all") == 0) {
            compute_usage(argv[0], true);
            return kComputeParseHelp;
        } else if (std::strcmp(argv[i], "--help") == 0 ||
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
            if (!parse_uint(argv[++i], tp) || tp > UINT32_MAX ||
                !shelf::models::is_power_of_two_degree(static_cast<std::uint32_t>(tp))) {
                fprintf(stderr, "bad --tensor-parallel (expected a power of two: 1, 2, 4, 8, ...)\n");
                return kComputeParseError;
            }
            opt.tp_explicit = true;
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
        } else if (std::strcmp(argv[i], "--dump-logits") == 0 && i + 1 < argc) {
            dump_logits_path = argv[++i];
        } else if (std::strcmp(argv[i], "--hidden-taps") == 0 && i + 1 < argc) {
            hidden_taps = argv[++i];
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
        } else if (std::strcmp(argv[i], "--dflash2-max-sessions") == 0 && i + 1 < argc) {
            if (!parse_uint(argv[++i], dflash2_max_sessions) || dflash2_max_sessions == 0) {
                fprintf(stderr, "bad --dflash2-max-sessions\n");
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--mtp") == 0) {
            opt.mtp_mode = shelf::models::MtpMode::ForceOn;
            mtp = true;
        } else if (std::strcmp(argv[i], "--no-mtp") == 0) {
            opt.mtp_mode = shelf::models::MtpMode::ForceOff;
            mtp = false;
        } else if (std::strcmp(argv[i], "--mtp-drafts") == 0 && i + 1 < argc) {
            if (!parse_uint(argv[++i], mtp_drafts) ||
                mtp_drafts > shelf::models::max_mtp_drafts()) {
                fprintf(stderr, "bad --mtp-drafts (expected 0..%u)\n",
                        shelf::models::max_mtp_drafts());
                return kComputeParseError;
            }
            opt.mtp_drafts_explicit = true;
            opt.mtp_drafts_zero = (mtp_drafts == 0u);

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
        } else if (std::strcmp(argv[i], "--vision-device") == 0 && i + 1 < argc) {
            const char* value = argv[++i];
            if (std::strcmp(value, "auto") != 0 && std::strcmp(value, "gpu") != 0 &&
                std::strcmp(value, "cpu") != 0) {
                fprintf(stderr, "bad --vision-device (expected auto, gpu, or cpu)\n");
                return kComputeParseError;
            }
            opt.vision_device = value;
        } else if (std::strcmp(argv[i], "--prefix-cache") == 0 && i + 1 < argc) {
            prefix_cache_enabled = std::atoi(argv[++i]);
            if (prefix_cache_enabled != 0 && prefix_cache_enabled != 1) {
                fprintf(stderr, "bad --prefix-cache (expected 0 or 1)\n");
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--working-set-reserve-gib") == 0 && i + 1 < argc) {
            if (!parse_uint(argv[++i], working_set_reserve_gib)) {
                fprintf(stderr, "bad --working-set-reserve-gib\n");
                return kComputeParseError;
            }
        } else if (std::strcmp(argv[i], "--prefix-cache-max-entries") == 0 &&
                   i + 1 < argc) {
            const char* value = argv[++i];
            if (std::strcmp(value, "auto") == 0) {
                prefix_cache_max_entries = 0;
            } else if (!parse_uint(value, prefix_cache_max_entries) ||
                       prefix_cache_max_entries == 0 || prefix_cache_max_entries > 65535) {
                fprintf(stderr, "bad --prefix-cache-max-entries (expected auto or 1..65535)\n");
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
        } else if (std::strcmp(argv[i], "--kv-vram-tokens") == 0 && i + 1 < argc) {
            if (!parse_uint(argv[++i], opt.kv_vram_tokens) || opt.kv_vram_tokens > UINT32_MAX) {
                fprintf(stderr, "bad --kv-vram-tokens\n");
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
        } else if (opt.mtp_drafts_explicit && opt.mtp_drafts > 0u) {
            opt.mtp_mode = shelf::models::MtpMode::ForceOn;
            opt.mtp = true;
        }
    }
    return kComputeParseOk;
}

int resolve_compute_parallel_options(ComputeOptions& opt) {
    if (opt.devices.size() <= 1u || opt.tp_explicit) {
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
    opt.parallel_auto = true;
    return kComputeParseOk;
}

int validate_compute_options(const ComputeOptions& opt) {
    if (compute_vision_enabled(opt) && opt.vision_device.empty()) {
        const char* device = std::getenv("SHELF_VISION_DEVICE");
        if (device && std::strcmp(device, "auto") && std::strcmp(device, "gpu") && std::strcmp(device, "cpu")) {
            fprintf(stderr, "bad SHELF_VISION_DEVICE (expected auto, gpu, or cpu)\n");
            return kComputeParseError;
        }
    }
    const auto& model_dir = opt.model_dir;
    const auto& devices = opt.devices;
    const auto& tp = opt.tp;
    const auto& dump_logits_path = opt.dump_logits_path;
    const auto& serve_stdio = opt.serve_stdio;
    const shelf::scheduling::SamplingConfig& sampling = opt.sampling;
    const auto& dflash2_model_dir = opt.dflash2_model_dir;
    const auto& dflash2_drafts = opt.dflash2_drafts;
    const auto& mtp = opt.mtp;
    const auto& mtp_drafts = opt.mtp_drafts;
    const auto& prefix_cache_enabled = opt.prefix_cache_enabled;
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
    if (tp > UINT32_MAX ||
        !shelf::models::is_power_of_two_degree(static_cast<std::uint32_t>(tp))) {
        fprintf(stderr, "--tensor-parallel must be a power of two (1, 2, 4, 8, ...)\n");
        return kComputeParseError;
    }
    const std::size_t parallel_width = static_cast<std::size_t>(tp);
    if (devices.size() != parallel_width) {
        fprintf(stderr,
                "--device expects %zu entries for tensor_parallel %lu, got %zu\n",
                parallel_width, tp, devices.size());
        return kComputeParseError;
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
    if (opt.dflash2_tree && (!dflash_enabled || (serve_stdio && opt.dflash2_tree_budget == 0) || tp != 1 || sampling.temperature != 0.0f)) {
        fprintf(stderr, "--dflash2-tree-budget requires DFlash2, TP=1, and greedy sampling\n");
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
        if (tp != 1u) {
            fprintf(stderr,
                    "--kv-tier-dir requires single-rank execution (--tensor-parallel 1)\n");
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
    if (opt.loop_depth > 1u && opt.loop_adapter.empty()) {
        fprintf(stderr, "--loop-depth > 1 requires --loop-adapter\n");
        return kComputeParseError;
    }
    if (!opt.loop_adapter.empty() &&
        (tp != 1 || (mtp_forced_on && opt.loop_depth != 1u))) {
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

    {
        const shelf::Status sampling_status =
            shelf::scheduling::validate_sampling_config(sampling);
        if (!sampling_status.ok()) {
            fprintf(stderr, "invalid sampling option: %s\n",
                    sampling_status.message().c_str());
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
            opt.kv_cache_dtype = resolved.default_rotg4_kv_dtype.empty() ? "rotg4:k4v4" : resolved.default_rotg4_kv_dtype;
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
        if (!resolved.has_embedded_mtp_weights) {
            return fail("MTP requested (--mtp) but checkpoint has no embedded MTP weights");
        }
        opt.mtp = true;
        opt.mtp_auto = false;
    } else {
        opt.mtp_auto = true;
        const bool competing_spec = compute_dflash_enabled(opt) || opt.ngram ||
                                    !opt.dump_logits_path.empty() ||
                                    (!opt.loop_adapter.empty() && opt.loop_depth != 1u);
        const bool topology_ok =
            resolved.supports_embedded_mtp &&
            (resolved.embedded_mtp_per_rank || opt.tp == 1u);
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
        return "rotg4:k" + std::to_string(format.k_bits) + "v" + std::to_string(format.v_bits);
    }
    return "bf16";
}

}  // namespace shelf::app
