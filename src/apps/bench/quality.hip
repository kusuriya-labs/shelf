#include "bench_executor_config.h"
#include "bench_runners.h"
#include "executor_build.h"
#include "bench_rope.h"
#include "inkling2.h"
#include "quality_core.h"

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/gpu_memory_manager.h>
#include <shelf/core/status.h>
#include <shelf/models/loaded_model.h>
#include <shelf/models/model_descriptor.h>
#include <shelf/models/tp_rank_model.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/scheduling_types.h>
#include <shelf/models/qwen35/weights/tp_rank_model.h>
#include <shelf/runtime/tp/tensor_parallel.h>
#include <shelf/runtime/state_types.h>
#include <shelf/models/qwen35/weights/model_weights.h>
#include <shelf/models/qwen35/model/gdn_state_layout.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace {

using shelf::bench::QualityOptions;
using shelf::bench::QualityResult;

void print_usage(FILE* out) {
    fprintf(out,
        "Usage: shelf-bench quality [options]\n"
        "  --model-dir PATH             (required)\n"
        "  --tokens-file PATH           PSKLDTOK corpus (required)\n"
        "  --context N                  tokens pre-filled before scoring (default 128)\n"
        "  --score-start-position N     first scored token position, 1-based absolute\n"
        "                                (default context+1; must be > context)\n"
        "  --positions N                scored positions (default 0 = to end, max 2048)\n"
        "  --prefill-chunk N            prefill chunk size (default 2048)\n"
        "  --batch-size N               identical teacher-forced sequences (default 1, max 64)\n"
        "  --kv-cache-dtype bf16|fp8|rotg4[:FORMAT] (default bf16; e.g. rotg4, rotg4:k4v4, rotg4:k5v4)\n"
        "  --rope-factor auto | 1 | 2 | 4 (default auto)\n"
        "  --page-tokens N              (default 16)\n"
        "  --arena-gib N|auto           (default auto = free VRAM minus 0.8 GiB)\n"
        "  --device LIST                comma separated GPUs, one per --tensor-parallel * --expert-parallel rank\n"
        "                                (default 0; e.g. --device 0,2)\n"
        "  --tensor-parallel N          1 | 2 | 4 (default 1)\n"
        "  --expert-parallel N          1 | 2 | 4 (default 1, alias --ep)\n"
        "  --backbone-tp N              0 | 1 | 2 (default 0 = auto)\n"
        "  --dump-prefill               prefill の各行も dump（batch 1、TP 1）\n"
        "  --dump PATH                  write teacher-forced logits rows\n"
        "  --compare PATH               compare against a baseline dump\n");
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

bool parse_args(int argc, char** argv, QualityOptions& opts) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        std::string key = arg;
        std::string value;
        bool has_value = false;
        const size_t eq = arg.find('=');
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
            return std::string(argv[++i]);
        };
        if (key == "--dump-prefill") {
            opts.dump_prefill = true;
        } else if (key == "--model-dir") {
            opts.model_dir = need_value();
        } else if (key == "--tokens-file") {
            opts.tokens_file = need_value();
        } else if (key == "--context") {
            if (!parse_int(need_value(), opts.context) || opts.context < 1) {
                fprintf(stderr, "invalid --context\n");
                return false;
            }
        } else if (key == "--score-start-position") {
            if (!parse_int(need_value(), opts.score_start) || opts.score_start < 0) {
                fprintf(stderr, "invalid --score-start-position\n");
                return false;
            }
        } else if (key == "--positions") {
            if (!parse_int(need_value(), opts.positions) || opts.positions < 0) {
                fprintf(stderr, "invalid --positions\n");
                return false;
            }
        } else if (key == "--prefill-chunk") {
            if (!parse_int(need_value(), opts.prefill_chunk) || opts.prefill_chunk < 1) {
                fprintf(stderr, "invalid --prefill-chunk\n");
                return false;
            }
        } else if (key == "--batch-size") {
            if (!parse_int(need_value(), opts.batch_size) || opts.batch_size < 1 || opts.batch_size > 64) {
                fprintf(stderr, "invalid --batch-size\n");
                return false;
            }
        } else if (key == "--page-tokens") {
            if (!parse_int(need_value(), opts.page_tokens) || opts.page_tokens < 1) {
                fprintf(stderr, "invalid --page-tokens\n");
                return false;
            }
        } else if (key == "--kv-cache-dtype") {
            const std::string dtype = need_value();
            opts.kv_cache_dtype = dtype;
            if (!shelf::bench::parse_kv_cache_dtype(dtype, opts.kv_dtype, opts.rotg4_format)) {
                fprintf(stderr, "invalid --kv-cache-dtype: %s\n", dtype.c_str());
                return false;
            }
        } else if (key == "--rope-factor") {
            opts.rope_factor = need_value();
            if (opts.rope_factor != "auto" && opts.rope_factor != "1" &&
                opts.rope_factor != "2" && opts.rope_factor != "4") {
                fprintf(stderr, "invalid --rope-factor (expected auto | 1 | 2 | 4)\n");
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
                fprintf(stderr, "invalid --tensor-parallel (expected 1, 2 or 4)\n");
                return false;
            }
        } else if (key == "--expert-parallel" || key == "--ep") {
            if (!parse_int(need_value(), opts.ep) ||
                (opts.ep != 1 && opts.ep != 2 && opts.ep != 4)) {
                fprintf(stderr, "invalid --expert-parallel (expected 1, 2 or 4)\n");
                return false;
            }
        } else if (key == "--backbone-tp") {
            if (!parse_int(need_value(), opts.backbone_tp) ||
                (opts.backbone_tp != 0 && opts.backbone_tp != 1 && opts.backbone_tp != 2)) {
                fprintf(stderr, "invalid --backbone-tp (expected 0, 1 or 2)\n");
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
        } else if (key == "--dump") {
            opts.dump_path = need_value();
        } else if (key == "--compare") {
            opts.compare_path = need_value();
        } else if (key == "--help" || key == "-h") {
            print_usage(stdout);
            exit(0);
        } else {
            fprintf(stderr, "unknown argument: %s\n", key.c_str());
            return false;
        }
    }
    if (opts.model_dir.empty()) {
        fprintf(stderr, "model-dir required\n");
        return false;
    }
    if (opts.tokens_file.empty()) {
        fprintf(stderr, "tokens-file required\n");
        return false;
    }
    if (opts.dump_path.empty() && opts.compare_path.empty()) {
        fprintf(stderr, "either --dump or --compare is required\n");
        return false;
    }
    if (opts.score_start != 0 && opts.score_start <= opts.context) {
        fprintf(stderr, "--score-start-position must be greater than --context\n");
        return false;
    }
    if (opts.backbone_tp > 1 && (opts.tp != 1 || opts.ep % opts.backbone_tp != 0)) {
        fprintf(stderr, "--backbone-tp 2 requires TP=1 and an even EP size\n");
        return false;
    }
    const int world_size = opts.tp * opts.ep;
    if (opts.devices.size() != static_cast<size_t>(world_size)) {
        fprintf(stderr, "--device expects %d entries for --tensor-parallel %d --expert-parallel %d, got %zu\n",
                world_size, opts.tp, opts.ep, opts.devices.size());
        return false;
    }
    if (opts.batch_size > 1 && world_size != 1) {
        fprintf(stderr, "--batch-size greater than 1 requires single GPU\n");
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

uint32_t ceil_div(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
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

shelf::bench::quality::KvDtype to_quality_dtype(shelf::kernel::KVCacheDType dtype) {
    if (dtype == shelf::kernel::KVCacheDType::FP8_E4M3)
        return shelf::bench::quality::KvDtype::Fp8E4M3;
    if (dtype == shelf::kernel::KVCacheDType::ROTG4)
        return shelf::bench::quality::KvDtype::RotG4;
    return shelf::bench::quality::KvDtype::Bf16;
}

struct PreparedQualityPlan {
    std::vector<int32_t> corpus;
    uint32_t context = 0;
    uint32_t score_start = 0;
    uint32_t positions = 0;
    uint32_t required_seq_len = 0;
    uint32_t batch_size = 0;
    uint32_t pages_per_sequence = 0;
    uint32_t num_pages = 0;
    std::optional<::shelf::runtime::EffectiveRopeProfile> rope_profile;
    ::shelf::runtime::ExecutorConfig exec_config;
    shelf::kernel::KVCacheDType kv_dtype = shelf::kernel::KVCacheDType::BF16;
    shelf::kernel::RotG4KVCacheFormat rotg4_format{};
};

int prepare_quality_plan(const QualityOptions& opts, PreparedQualityPlan& plan) {
    const int world_size = opts.tp * opts.ep;
    std::error_code ec;
    if (!opts.dump_path.empty() && !opts.compare_path.empty() &&
        (opts.dump_path == opts.compare_path ||
         std::filesystem::equivalent(opts.dump_path, opts.compare_path, ec))) {
        fprintf(stderr, "dump and comparison baseline must be different files\n");
        return 2;
    }
    if (opts.dump_prefill && (opts.batch_size != 1 || world_size != 1 ||
        opts.dump_path.empty() || !opts.compare_path.empty())) {
        fprintf(stderr, "--dump-prefill requires batch 1, single GPU, --dump and no --compare\n");
        return 2;
    }
    if (!opts.kv_cache_dtype.empty()) {
        if (!shelf::bench::parse_kv_cache_dtype(opts.kv_cache_dtype, plan.kv_dtype, plan.rotg4_format)) {
            fprintf(stderr, "invalid --kv-cache-dtype: %s\n", opts.kv_cache_dtype.c_str());
            return 2;
        }
    } else {
        plan.kv_dtype = opts.kv_dtype;
        plan.rotg4_format = opts.rotg4_format;
    }
    plan.corpus = read_token_corpus(opts.tokens_file);
    if (plan.corpus.empty()) {
        fprintf(stderr, "failed to read token corpus: %s\n", opts.tokens_file.c_str());
        return 1;
    }
    plan.context = static_cast<uint32_t>(opts.context);
    plan.score_start =
        opts.score_start == 0 ? plan.context + 1u : static_cast<uint32_t>(opts.score_start);
    if (opts.dump_prefill && plan.score_start != plan.context + 1u) {
        fprintf(stderr, "--dump-prefill requires score start context+1\n");
        return 1;
    }
    if (plan.score_start <= plan.context) {
        fprintf(stderr, "score start %u must be greater than context %u\n",
                plan.score_start, plan.context);
        return 1;
    }
    const uint32_t max_scorable =
        plan.corpus.size() > static_cast<std::size_t>(plan.score_start)
            ? static_cast<uint32_t>(plan.corpus.size() - static_cast<std::size_t>(plan.score_start))
            : 0u;
    if (max_scorable == 0u) {
        fprintf(stderr, "corpus too short for --context %d and --score-start-position %u\n",
                opts.context, plan.score_start);
        return 1;
    }
    plan.positions = opts.positions == 0 ? max_scorable : std::min<uint32_t>(
        static_cast<uint32_t>(opts.positions), max_scorable);
    plan.positions = std::min<uint32_t>(plan.positions, 2048u);
    if (static_cast<uint64_t>(plan.score_start) + plan.positions >
        static_cast<uint64_t>(plan.corpus.size())) {
        fprintf(stderr, "corpus too short for score start %u and %u positions\n",
                plan.score_start, plan.positions);
        return 1;
    }
    plan.required_seq_len = plan.score_start + plan.positions;
    auto rope_profile_result = shelf::bench::resolve_bench_rope_profile(
        opts.model_dir, opts.rope_factor);
    if (!rope_profile_result.ok()) {
        fprintf(stderr, "rope profile: %s\n", rope_profile_result.status().message().c_str());
        return 1;
    }
    plan.rope_profile = rope_profile_result.release();
    if (plan.rope_profile.has_value()) {
        const shelf::Status rope_status = shelf::bench::check_bench_rope_len(
            *plan.rope_profile, opts.rope_factor, plan.required_seq_len);
        if (!rope_status.ok()) {
            fprintf(stderr, "%s\n", rope_status.message().c_str());
            return 1;
        }
    }
    plan.batch_size = static_cast<uint32_t>(opts.batch_size);
    plan.pages_per_sequence =
        ceil_div(plan.required_seq_len, static_cast<uint32_t>(opts.page_tokens)) + 1u;
    plan.num_pages = plan.pages_per_sequence * plan.batch_size;
    plan.exec_config = shelf::bench::make_quality_executor_config(
        static_cast<uint32_t>(opts.prefill_chunk), plan.batch_size, plan.required_seq_len,
        opts.dump_prefill, plan.rope_profile);
    return 0;
}

int run_quality_with_runtime(const QualityOptions& opts,
                             const PreparedQualityPlan& plan,
                             const shelf::qwen_hybrid::QwenHybridConfig& tc,
                             shelf::state::SequenceSlotPool& seq_pool,
                             shelf::state::GdnStatePool& gdn_pool,
                             shelf::state::PagedKVPool& kv_pool,
                             ::shelf::runtime::Executor& executor,
                             const shelf::gpu::GpuArena& rank0_arena,
                             ::shelf::runtime::TpCoordinator* tp_coord,
                             hipStream_t stream,
                             FILE* out,
                             QualityResult* result_out) {
    const uint32_t vocab = static_cast<uint32_t>(tc.vocab_size);
    for (int32_t token : plan.corpus) {
        if (token < 0 || static_cast<uint32_t>(token) >= vocab) {
            fprintf(stderr, "corpus token %d out of vocab range: vocab=%u\n", token, vocab);
            return 1;
        }
    }

    std::vector<shelf::state::PagedSequenceState> sequences;
    sequences.reserve(plan.batch_size);
    auto release_sequences = [&]() {
        bool ok = true;
        for (auto& seq : sequences) {
            if (tp_coord != nullptr) {
                if (!tp_coord->on_sequence_released(seq).ok()) ok = false;
            }
            if (!shelf::state::release_paged_sequence_state(seq, stream).ok()) ok = false;
        }
        sequences.clear();
        if (!ok) fprintf(stderr, "quality sequence release failed\n");
        return ok;
    };

    for (uint32_t i = 0; i < plan.batch_size; ++i) {
        auto seq_result = shelf::state::create_paged_sequence_state(
            seq_pool, gdn_pool, kv_pool, plan.required_seq_len, stream);
        if (!seq_result.ok()) {
            fprintf(stderr, "create_paged_sequence_state failed: %s\n",
                    seq_result.status().message().c_str());
            release_sequences();
            return 1;
        }
        sequences.push_back(seq_result.release());
        if (tp_coord != nullptr) {
            shelf::Status mirror_status = tp_coord->on_sequence_created(sequences.back());
            if (!mirror_status.ok()) {
                fprintf(stderr, "tp sequence mirror failed: %s\n",
                        mirror_status.message().c_str());
                release_sequences();
                return 1;
            }
        }
    }

    shelf::bench::quality::DumpWriter writer;
    if (opts.dump_prefill &&
        !writer.open(opts.dump_path, vocab, to_quality_dtype(plan.kv_dtype), 1u)) {
        fprintf(stderr, "cannot open dump\n");
        release_sequences();
        return 1;
    }

    const uint32_t chunk = std::min<uint32_t>(
        static_cast<uint32_t>(opts.prefill_chunk),
        plan.exec_config.max_batch_rows / plan.batch_size);
    uint32_t processed = 0u;
    hipError_t hip_err = hipSuccess;
    while (processed < plan.context) {
        const uint32_t chunk_len = std::min(chunk, plan.context - processed);
        std::vector<::shelf::runtime::ScheduledRequest> reqs(plan.batch_size);
        std::vector<int32_t> token_ids;
        token_ids.reserve(static_cast<size_t>(plan.batch_size) * chunk_len);
        for (uint32_t i = 0; i < plan.batch_size; ++i) {
            auto& req = reqs[i];
            req.sequence = &sequences[i];
            req.handle = sequences[i].request_handle();
            req.execution_class = shelf::runtime::ExecutionClass::PREFILL;
            req.token_begin = i * chunk_len;
            req.num_tokens = chunk_len;
            req.prefix_tokens = sequences[i].position;
            req.compute_logits = opts.dump_prefill || tp_coord != nullptr;
            if (opts.dump_prefill) req.num_output_rows = chunk_len;
            req.sample = false;
            token_ids.insert(token_ids.end(),
                             plan.corpus.begin() + processed,
                             plan.corpus.begin() + processed + chunk_len);
        }
        ::shelf::runtime::ScheduledBatch batch;
        batch.token_ids = token_ids.data();
        batch.requests = reqs;
        batch.num_tokens = chunk_len * plan.batch_size;
        batch.num_requests = plan.batch_size;
        batch.num_decode_requests = 0u;
        batch.num_verify_requests = 0u;
        batch.num_prefill_requests = plan.batch_size;
        shelf::Result<::shelf::runtime::BatchExecutionOutput> exec_out{shelf::Status::invalid_state(
            "unbound batch execution", __FILE__, __LINE__)};
        if (tp_coord != nullptr) {
            exec_out = tp_coord->on_execute(batch);
        } else {
            exec_out = ::shelf::runtime::execute_batch(executor, batch, stream);
        }
        if (!exec_out.ok()) {
            fprintf(stderr, "context prefill failed at %u: %s\n", processed,
                    exec_out.status().message().c_str());
            release_sequences();
            return 1;
        }
        auto prefill_out = exec_out.release();
        if (opts.dump_prefill) {
            const size_t logits_stride =
                prefill_out.logits.ndim() == 2u ? prefill_out.logits.strides_data()[0] : 0u;
            if (prefill_out.num_outputs != chunk_len || prefill_out.logits.ndim() != 2u ||
                prefill_out.logits.dim(1) < vocab || logits_stride < vocab ||
                prefill_out.logits.element_size() != sizeof(float)) {
                fprintf(stderr, "unexpected prefill logits shape\n");
                release_sequences();
                return 1;
            }
            std::vector<float> rows(static_cast<size_t>(chunk_len) * vocab);
            hip_err = hipStreamSynchronize(stream);
            const hipError_t copy_err = (hip_err == hipSuccess)
                ? (logits_stride == vocab
                    ? hipMemcpy(rows.data(), prefill_out.logits.data<float>(),
                                rows.size() * sizeof(float), hipMemcpyDeviceToHost)
                    : hipMemcpy2D(rows.data(), vocab * sizeof(float),
                                  prefill_out.logits.data<float>(), logits_stride * sizeof(float),
                                  vocab * sizeof(float), chunk_len, hipMemcpyDeviceToHost))
                : hip_err;
            if (copy_err != hipSuccess) {
                fprintf(stderr, "prefill logits copy failed\n");
                release_sequences();
                return 1;
            }
            for (uint32_t row = 0; row < chunk_len; ++row) {
                const uint32_t pos = processed + row;
                if (!writer.write(plan.corpus[pos + 1u], pos + 1u,
                                  rows.data() + static_cast<size_t>(row) * vocab)) {
                    release_sequences();
                    return 1;
                }
            }
        }
        processed += chunk_len;
    }
    hip_err = hipStreamSynchronize(stream);
    if (hip_err != hipSuccess) {
        fprintf(stderr, "context sync failed: %s\n", hipGetErrorString(hip_err));
        release_sequences();
        return 1;
    }
    if (tp_coord != nullptr) {
        hip_err = hipStreamSynchronize(tp_coord->rank(0).stream());
        if (hip_err != hipSuccess) {
            fprintf(stderr, "tp prefill sync failed: %s\n", hipGetErrorString(hip_err));
            release_sequences();
            return 1;
        }
    }

    shelf::bench::quality::DumpReader reader;
    shelf::bench::quality::Metrics metrics;
    if (!opts.dump_path.empty() && !opts.dump_prefill) {
        if (!writer.open(opts.dump_path, vocab, to_quality_dtype(plan.kv_dtype), plan.score_start)) {
            fprintf(stderr, "cannot open --dump path: %s\n", opts.dump_path.c_str());
            release_sequences();
            return 1;
        }
    }
    if (!opts.compare_path.empty()) {
        std::string error;
        if (!reader.open(opts.compare_path, error)) {
            fprintf(stderr, "cannot open --compare path: %s (%s)\n",
                    opts.compare_path.c_str(), error.c_str());
            release_sequences();
            return 1;
        }
        if (reader.header().vocab != vocab) {
            fprintf(stderr, "baseline vocab %u does not match model vocab %u\n",
                    reader.header().vocab, vocab);
            release_sequences();
            return 1;
        }
        if (reader.header().positions != plan.positions) {
            fprintf(stderr, "baseline positions %llu does not match requested %u\n",
                    static_cast<unsigned long long>(reader.header().positions), plan.positions);
            release_sequences();
            return 1;
        }
        if (reader.header().reserved != 0u && reader.header().reserved != plan.score_start) {
            fprintf(stderr, "baseline score start %u does not match requested %u\n",
                    reader.header().reserved, plan.score_start);
            release_sequences();
            return 1;
        }
        if (reader.header().reserved == 0u) {
            fprintf(stderr, "baseline dump has no score start metadata; assuming %u\n",
                    plan.score_start);
        }
    }

    std::vector<float> host_logits(vocab);
    std::vector<float> baseline_logits;
    const uint32_t feed_begin = plan.context;
    const uint32_t feed_end = plan.score_start + plan.positions - 1u;
    for (uint32_t feed_index = feed_begin; feed_index < feed_end; ++feed_index) {
        const bool scoring = (feed_index + 1u) >= plan.score_start;
        const int32_t feed_token = plan.corpus[feed_index];
        const int32_t target = plan.corpus[feed_index + 1u];
        std::vector<int32_t> token_ids(plan.batch_size, feed_token);
        std::vector<::shelf::runtime::ScheduledRequest> reqs(plan.batch_size);
        for (uint32_t i = 0; i < plan.batch_size; ++i) {
            auto& req = reqs[i];
            req.sequence = &sequences[i];
            req.handle = sequences[i].request_handle();
            req.execution_class = shelf::runtime::ExecutionClass::DECODE;
            req.token_begin = i;
            req.num_tokens = 1u;
            req.prefix_tokens = sequences[i].position;
            req.compute_logits = true;
            req.sample = false;
        }
        ::shelf::runtime::ScheduledBatch batch;
        batch.token_ids = token_ids.data();
        batch.requests = reqs;
        batch.num_tokens = plan.batch_size;
        batch.num_requests = plan.batch_size;
        batch.num_decode_requests = plan.batch_size;
        batch.num_verify_requests = 0u;
        batch.num_prefill_requests = 0u;
        shelf::Result<::shelf::runtime::BatchExecutionOutput> result{shelf::Status::invalid_state(
            "unbound batch execution", __FILE__, __LINE__)};
        if (tp_coord != nullptr) {
            result = tp_coord->on_execute(batch);
        } else {
            result = ::shelf::runtime::execute_batch(executor, batch, stream);
        }
        if (!result.ok()) {
            fprintf(stderr, "teacher-forced step %u failed: %s\n", feed_index,
                    result.status().message().c_str());
            release_sequences();
            return 1;
        }
        ::shelf::runtime::BatchExecutionOutput batch_out = std::move(result.release());
        if (batch_out.num_outputs != plan.batch_size) {
            fprintf(stderr, "teacher-forced step %u produced %u outputs\n", feed_index,
                    batch_out.num_outputs);
            release_sequences();
            return 1;
        }
        const auto& logits = batch_out.logits;
        if (logits.ndim() != 2u || logits.dim(1) < vocab ||
            logits.element_size() != sizeof(float)) {
            fprintf(stderr,
                    "unexpected logits shape ndim=%zu dim0=%zu dim1=%zu elem=%zu\n",
                    logits.ndim(), logits.ndim() > 0u ? logits.dim(0) : 0u,
                    logits.ndim() > 1u ? logits.dim(1) : 0u, logits.element_size());
            release_sequences();
            return 1;
        }
        if (!scoring) continue;
        hip_err = hipStreamSynchronize(stream);
        if (hip_err != hipSuccess) {
            fprintf(stderr, "logits sync failed at %u: %s\n", feed_index,
                    hipGetErrorString(hip_err));
            release_sequences();
            return 1;
        }
        if (tp_coord != nullptr) {
            hip_err = hipStreamSynchronize(tp_coord->rank(0).stream());
            if (hip_err != hipSuccess) {
                fprintf(stderr, "tp logits sync failed at %u: %s\n", feed_index,
                        hipGetErrorString(hip_err));
                release_sequences();
                return 1;
            }
        }
        hip_err = hipMemcpy(host_logits.data(), logits.data<float>(), vocab * sizeof(float),
                            hipMemcpyDeviceToHost);
        if (hip_err != hipSuccess) {
            fprintf(stderr, "logits copy failed at %u: %s\n", feed_index,
                    hipGetErrorString(hip_err));
            release_sequences();
            return 1;
        }
        const uint32_t position = feed_index + 1u;
        if (!opts.dump_path.empty() && !writer.write(target, position, host_logits.data())) {
            fprintf(stderr, "dump write failed at %u\n", feed_index);
            release_sequences();
            return 1;
        }
        if (!opts.compare_path.empty()) {
            int32_t baseline_target = 0;
            uint32_t baseline_position = 0u;
            std::string error;
            if (!reader.read(baseline_logits, baseline_target, baseline_position, error)) {
                fprintf(stderr, "baseline read failed at %u: %s\n", feed_index, error.c_str());
                release_sequences();
                return 1;
            }
            if (baseline_target != target || baseline_position != position) {
                fprintf(stderr,
                        "baseline row %u mismatch target=%d/%d position=%u/%u\n",
                        feed_index, baseline_target, target, baseline_position, position);
                release_sequences();
                return 1;
            }
            shelf::bench::quality::accumulate_row(
                baseline_logits.data(), host_logits.data(), vocab, target, metrics);
        }
    }

    if (!opts.dump_path.empty() && !writer.close()) {
        fprintf(stderr, "dump close failed\n");
        release_sequences();
        return 1;
    }
    if (!opts.compare_path.empty() && !reader.close()) {
        fprintf(stderr, "baseline close failed\n");
        release_sequences();
        return 1;
    }

    const double base_ppl = shelf::bench::quality::perplexity(
        metrics.nll_base, metrics.positions);
    const double candidate_ppl = shelf::bench::quality::perplexity(
        metrics.nll_candidate, metrics.positions);
    const double delta_pct = base_ppl == 0.0
        ? 0.0
        : (candidate_ppl - base_ppl) / base_ppl * 100.0;
    const double nll_delta_mean = metrics.positions == 0u ? 0.0
        : (metrics.nll_candidate - metrics.nll_base) / static_cast<double>(metrics.positions);
    const double kl_mean = shelf::bench::quality::mean_kl(metrics);
    const double top1 = shelf::bench::quality::top1_agreement(metrics);
    const double top5 = shelf::bench::quality::top5_overlap(metrics);

    if (out != nullptr) {
        fprintf(out, "QUALITY_POSITIONS=%u\n", plan.positions);
        fprintf(out, "QUALITY_CONTEXT=%u\n", plan.context);
        fprintf(out, "QUALITY_BATCH_SIZE=%u\n", plan.batch_size);
        fprintf(out, "QUALITY_SCORE_START=%u\n", plan.score_start);
        fprintf(out, "QUALITY_VOCAB=%u\n", vocab);
        fprintf(out, "QUALITY_KV_DTYPE=%s\n",
                shelf::bench::quality::kv_dtype_name(to_quality_dtype(plan.kv_dtype)));
        if (!opts.dump_path.empty()) {
            fprintf(out, "QUALITY_DUMP=%s\n", opts.dump_path.c_str());
            fprintf(out, "QUALITY_DUMP_POSITIONS=%llu\n",
                    static_cast<unsigned long long>(writer.positions()));
        }
        if (!opts.compare_path.empty()) {
            fprintf(out, "QUALITY_BASELINE=%s\n", opts.compare_path.c_str());
            fprintf(out, "QUALITY_PPL_BASELINE=%.9g\n", base_ppl);
            fprintf(out, "QUALITY_PPL_CANDIDATE=%.9g\n", candidate_ppl);
            fprintf(out, "QUALITY_PPL_DELTA_PCT=%.9g\n", delta_pct);
            fprintf(out, "QUALITY_NLL_DELTA_MEAN=%.9g\n", nll_delta_mean);
            fprintf(out, "QUALITY_KL_MEAN=%.9g\n", kl_mean);
            fprintf(out, "QUALITY_TOP1_AGREEMENT=%.9g\n", top1);
            fprintf(out, "QUALITY_TOP5_OVERLAP=%.9g\n", top5);
            fprintf(out, "QUALITY_LOGIT_MAX_ABS_DELTA=%.9g\n", metrics.max_abs_delta);
        }
        fflush(out);
    }

    if (result_out != nullptr) {
        QualityResult r;
        r.positions = plan.positions;
        r.context = plan.context;
        r.batch_size = plan.batch_size;
        r.score_start = plan.score_start;
        r.vocab = vocab;
        r.kv_cache_dtype = opts.kv_cache_dtype.empty()
            ? shelf::bench::quality::kv_dtype_name(to_quality_dtype(plan.kv_dtype))
            : opts.kv_cache_dtype;
        r.dump_path = opts.dump_path;
        r.dump_positions = writer.positions();
        r.has_compare = !opts.compare_path.empty();
        r.compare_path = opts.compare_path;
        r.ppl_baseline = base_ppl;
        r.ppl_candidate = candidate_ppl;
        r.ppl_delta_pct = delta_pct;
        r.nll_delta_mean = nll_delta_mean;
        r.kl_mean = kl_mean;
        r.top1_agreement = top1;
        r.top5_overlap = top5;
        r.logit_max_abs_delta = metrics.max_abs_delta;
        r.arena_used_bytes = rank0_arena.used();
        r.arena_committed_bytes = rank0_arena.committed();
        *result_out = std::move(r);
    }

    return release_sequences() ? 0 : 1;
}

}

namespace shelf::bench {

int run_quality_loaded(const QualityOptions& opts,
                       const shelf::models::LoadedModel& model,
                       shelf::gpu::GpuArena& arena,
                       hipStream_t stream,
                       FILE* out,
                       QualityResult* result_out) {
    PreparedQualityPlan plan;
    const int prep_rc = prepare_quality_plan(opts, plan);
    if (prep_rc != 0) return prep_rc;

    const auto& tc = model.hybrid_config();
    const uint32_t kv_heads = static_cast<uint32_t>(tc.num_key_value_heads);
    const uint32_t head_dim = static_cast<uint32_t>(tc.attention_head_dim);
    const uint32_t num_attn_layers = count_attention_layers(tc);

    auto seq_pool_result =
        shelf::state::SequenceSlotPool::create(arena, plan.batch_size, plan.pages_per_sequence);
    if (!seq_pool_result.ok()) {
        fprintf(stderr, "SequenceSlotPool::create failed: %s\n",
                seq_pool_result.status().message().c_str());
        return 1;
    }
    auto seq_pool = std::make_unique<shelf::state::SequenceSlotPool>(seq_pool_result.release());

    auto gdn_pool_result = shelf::state::GdnStatePool::create(
        arena, plan.batch_size, shelf::qwen35::make_qwen35_gdn_state_layout(tc));
    if (!gdn_pool_result.ok()) {
        fprintf(stderr, "GdnStatePool::create failed: %s\n",
                gdn_pool_result.status().message().c_str());
        return 1;
    }
    auto gdn_pool = std::make_unique<shelf::state::GdnStatePool>(gdn_pool_result.release());

    auto kv_pool_result = shelf::bench::create_bench_kv_pool(
        arena, opts, plan.num_pages, plan.required_seq_len, plan.batch_size,
        num_attn_layers, kv_heads, head_dim, plan.kv_dtype, plan.rotg4_format);
    if (!kv_pool_result.ok()) {
        fprintf(stderr, "PagedKVPool::create failed: %s\n",
                kv_pool_result.status().message().c_str());
        return 1;
    }
    auto kv_pool = std::make_unique<shelf::state::PagedKVPool>(kv_pool_result.release());

    auto exec_result = shelf_bench::build_executor(
        model, *seq_pool, *gdn_pool, *kv_pool, arena, plan.exec_config);
    if (!exec_result.ok()) {
        fprintf(stderr, "create_model_executor failed: %s\n",
                exec_result.status().message().c_str());
        return 1;
    }
    auto executor = std::make_unique<::shelf::runtime::Executor>(exec_result.release());

    const int rc = run_quality_with_runtime(
        opts, plan, tc, *seq_pool, *gdn_pool, *kv_pool, *executor,
        arena, nullptr, stream, out, result_out);

    const hipError_t sync_err = hipStreamSynchronize(stream);
    const shelf::Status shut_st = ::shelf::runtime::executor_shutdown(*executor);
    executor.reset();
    kv_pool.reset();
    gdn_pool.reset();
    seq_pool.reset();
    if (rc != 0) return rc;
    if (sync_err != hipSuccess) {
        fprintf(stderr, "quality final sync failed: %s\n", hipGetErrorString(sync_err));
        return 1;
    }
    if (!shut_st.ok()) {
        fprintf(stderr, "quality executor shutdown failed: %s\n", shut_st.message().c_str());
        return 1;
    }
    return 0;
}

int run_quality_loaded_tp(const QualityOptions& opts,
                          shelf::runtime::TpCoordinator& tp_coordinator,
                          FILE* out,
                          QualityResult* result_out) {
    PreparedQualityPlan plan;
    const int prep_rc = prepare_quality_plan(opts, plan);
    if (prep_rc != 0) return prep_rc;
    hipStream_t stream = tp_coordinator.rank(0).stream();
    const auto tc = *shelf::models::rank_hybrid_config(tp_coordinator.rank(0).rank_model());
    return run_quality_with_runtime(
        opts, plan, tc,
        tp_coordinator.rank(0).sequence_pool(),
        tp_coordinator.rank(0).gdn_pool(),
        tp_coordinator.rank(0).kv_pool(),
        tp_coordinator.rank(0).executor(),
        tp_coordinator.rank(0).arena(),
        &tp_coordinator, stream, out, result_out);
}

}

int run_quality(int argc, char** argv) {
    QualityOptions opts;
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
    const int world_size = opts.tp * opts.ep;
    if (inkling.value()) {
        if (world_size != 1 || opts.batch_size != 1 || opts.kv_dtype != shelf::kernel::KVCacheDType::BF16 ||
            opts.rope_factor != "auto" || opts.dump_prefill || opts.prefill_chunk != 2048 ||
            opts.page_tokens != 16) {
            fprintf(stderr, "inkling2 quality requires single GPU, BF16 KV and batch size 1\n");
            return 2;
        }
        return shelf::bench::run_inkling({
            .kind = shelf::bench::InklingBench::Quality, .model_dir = opts.model_dir,
            .tokens_file = opts.tokens_file, .device = opts.devices[0], .arena_gib = opts.arena_gib,
            .context = static_cast<std::size_t>(opts.context), .tokens = static_cast<std::size_t>(opts.positions),
            .score_start = static_cast<std::size_t>(opts.score_start), .dump = opts.dump_path,
            .compare = opts.compare_path}, *inkling.value());
    }

    if (opts.dump_prefill && (opts.batch_size != 1 || world_size != 1 || opts.dump_path.empty() || !opts.compare_path.empty())) {
        fprintf(stderr, "--dump-prefill requires batch 1, single GPU, --dump and no --compare\n");
        return 2;
    }
    hipError_t hip_err = hipSetDevice(opts.devices[0]);
    if (hip_err != hipSuccess) {
        fprintf(stderr, "hipSetDevice failed: %s\n", hipGetErrorString(hip_err));
        return 1;
    }

    hipStream_t stream = nullptr;
    hip_err = hipStreamCreate(&stream);
    if (hip_err != hipSuccess) {
        fprintf(stderr, "hipStreamCreate failed: %s\n", hipGetErrorString(hip_err));
        return 1;
    }

    std::size_t arena_bytes = 0;
    if (opts.arena_auto) {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        hip_err = hipMemGetInfo(&free_bytes, &total_bytes);
        if (hip_err != hipSuccess) {
            fprintf(stderr, "hipMemGetInfo failed: %s\n", hipGetErrorString(hip_err));
            (void)hipStreamDestroy(stream);
            return 1;
        }
        const std::size_t margin = 820ull * 1024ull * 1024ull;
        arena_bytes = free_bytes > margin ? free_bytes - margin : free_bytes / 2u;
        if (arena_bytes == 0) {
            fprintf(stderr, "no VRAM available for the arena\n");
            (void)hipStreamDestroy(stream);
            return 1;
        }
        fprintf(stderr, "quality arena auto: free=%zu capacity=%zu\n", free_bytes, arena_bytes);
    } else {
        arena_bytes = static_cast<std::size_t>(opts.arena_gib * 1024.0 * 1024.0 * 1024.0);
    }

    if (world_size == 1) {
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
            fprintf(stderr, "model load failed: %s\n", model_result.status().message().c_str());
            (void)tp1_arena->shutdown();
            (void)hipStreamDestroy(stream);
            return 1;
        }
        auto tp1_loaded = std::make_unique<shelf::models::LoadedModel>(model_result.release());

        hip_err = hipStreamSynchronize(stream);
        if (hip_err != hipSuccess) {
            fprintf(stderr, "weight sync failed: %s\n", hipGetErrorString(hip_err));
            tp1_loaded.reset();
            (void)tp1_arena->shutdown();
            (void)hipStreamDestroy(stream);
            return 1;
        }

        const int rc = shelf::bench::run_quality_loaded(
            opts, *tp1_loaded, *tp1_arena, stream, stdout, nullptr);

        tp1_loaded.reset();
        const shelf::Status arena_st = tp1_arena->shutdown();
        const hipError_t destroy_err = hipStreamDestroy(stream);
        if (rc != 0) return rc;
        if (!arena_st.ok()) {
            fprintf(stderr, "arena shutdown failed: %s\n", arena_st.message().c_str());
            return 1;
        }
        if (destroy_err != hipSuccess) {
            fprintf(stderr, "hipStreamDestroy failed: %s\n", hipGetErrorString(destroy_err));
            return 1;
        }
        return 0;
    }

    PreparedQualityPlan plan;
    const int prep_rc = prepare_quality_plan(opts, plan);
    if (prep_rc != 0) {
        (void)hipStreamDestroy(stream);
        return prep_rc;
    }

    ::shelf::runtime::TpCoordinatorConfig tp_cfg;
    tp_cfg.model_dir = opts.model_dir;
    tp_cfg.devices = opts.devices;
    tp_cfg.tensor_parallel = static_cast<uint32_t>(opts.tp);
    tp_cfg.expert_parallel = static_cast<uint32_t>(opts.ep);
    tp_cfg.backbone_tp_size = static_cast<uint32_t>(opts.backbone_tp);
    tp_cfg.max_batch_rows = plan.exec_config.max_batch_rows;
    tp_cfg.max_scheduled_requests = plan.exec_config.max_scheduled_requests;
    tp_cfg.max_scheduled_output_rows = plan.exec_config.max_scheduled_output_rows;
    tp_cfg.max_seq_len = plan.required_seq_len;
    tp_cfg.page_tokens = static_cast<uint32_t>(opts.page_tokens);
    tp_cfg.kv_cache_dtype = plan.kv_dtype;
    tp_cfg.rotg4_kv_format = plan.rotg4_format;
    if (plan.rope_profile.has_value()) tp_cfg.rope_profile = *plan.rope_profile;
    auto memory_result = shelf::gpu::GpuMemoryManager::create(opts.devices, arena_bytes);
    if (!memory_result.ok()) {
        fprintf(stderr, "GpuMemoryManager::create failed: %s\n",
                memory_result.status().message().c_str());
        (void)hipStreamDestroy(stream);
        return 1;
    }
    auto tp_memory = std::make_unique<shelf::gpu::GpuMemoryManager>(memory_result.release());
    tp_cfg.memory = tp_memory.get();
    tp_cfg.working_set_reserve_bytes = 1ull * 1024ull * 1024ull * 1024ull;
    shelf::Status sel = shelf::models::select_tp_rank_model(tp_cfg);
    if (!sel.ok()) {
        fprintf(stderr, "tensor parallel rank model: %s\n", sel.message().c_str());
        (void)hipStreamDestroy(stream);
        return 1;
    }
    auto coord_result = ::shelf::runtime::TpCoordinator::create(tp_cfg);
    if (!coord_result.ok()) {
        fprintf(stderr, "TpCoordinator::create failed: %s\n",
                coord_result.status().message().c_str());
        (void)hipStreamDestroy(stream);
        return 1;
    }
    auto tp_coord = coord_result.release();
    fprintf(stderr, "quality tp coordinator: ranks=%d transport=%s\n",
            tp_coord->tp_size(), tp_coord->transport_name());
    const auto tc = *shelf::models::rank_hybrid_config(tp_coord->rank(0).rank_model());

    const int rc = run_quality_with_runtime(
        opts, plan, tc,
        tp_coord->rank(0).sequence_pool(),
        tp_coord->rank(0).gdn_pool(),
        tp_coord->rank(0).kv_pool(),
        tp_coord->rank(0).executor(),
        tp_coord->rank(0).arena(),
        tp_coord.get(), stream, stdout, nullptr);

    tp_coord.reset();
    (void)hipStreamDestroy(stream);
    return rc;
}
