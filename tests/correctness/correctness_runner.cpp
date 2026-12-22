#include <shelf/engine/compute_session.h>
#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/models/model_policy.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::vector<int32_t> read_ids_file(const std::string& path) {
    std::ifstream in(path);
    std::vector<int32_t> ids;
    int32_t value = 0;
    while (in >> value) ids.push_back(value);
    return ids;
}

std::vector<int> parse_devices(const std::string& spec) {
    std::vector<int> devices;
    std::size_t pos = 0;
    while (pos <= spec.size()) {
        const std::size_t comma = spec.find(',', pos);
        const std::string tok = spec.substr(
            pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (!tok.empty()) devices.push_back(std::atoi(tok.c_str()));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    if (devices.empty()) devices.push_back(0);
    return devices;
}

bool dump_taps(shelf::engine::ComputeSession& runtime,
               const std::string& dump_dir,
               const char* tag,
               std::size_t rows) {
    if (!runtime.has_target_hidden_taps() || dump_dir.empty()) return true;
    for (std::size_t t = 0;; ++t) {
        std::vector<float> values;
        std::size_t tap_rows = 0;
        std::size_t cols = 0;
        std::size_t layer = 0;
        const shelf::Status st =
            runtime.copy_target_hidden(t, values, tap_rows, cols, layer);
        if (!st.ok()) break;
        const std::size_t use_rows = rows < tap_rows ? rows : tap_rows;
        std::string path = dump_dir + "/" + tag + "_L" + std::to_string(layer) + ".bin";
        FILE* hf = std::fopen(path.c_str(), "wb");
        if (hf == nullptr) {
            std::fprintf(stderr, "cannot open hidden dump path %s\n", path.c_str());
            return false;
        }
        const std::size_t count = use_rows * cols;
        const std::size_t written = std::fwrite(values.data(), sizeof(float), count, hf);
        std::fclose(hf);
        if (written != count) {
            std::fprintf(stderr, "short write on %s\n", path.c_str());
            return false;
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_dir;
    std::string input_ids_file;
    std::string dump_hidden_dir;
    std::string hidden_taps;
    std::string devices_spec = "0";
    uint32_t max_new_tokens = 1;
    uint32_t max_seq_len = 512;
    uint32_t tp = 1;
    double arena_gib = 0.0;
    double working_set_reserve_gib = 0.0;
    bool arena_fixed = false;

    for (int i = 1; i < argc; ++i) {
        auto need = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing argument for %s\n", name);
                std::exit(2);
            }
            return argv[++i];
        };
        if (std::strcmp(argv[i], "--model-dir") == 0) {
            model_dir = need("--model-dir");
        } else if (std::strcmp(argv[i], "--input-ids-file") == 0) {
            input_ids_file = need("--input-ids-file");
        } else if (std::strcmp(argv[i], "--dump-hidden-dir") == 0) {
            dump_hidden_dir = need("--dump-hidden-dir");
        } else if (std::strcmp(argv[i], "--hidden-taps") == 0) {
            hidden_taps = need("--hidden-taps");
        } else if (std::strcmp(argv[i], "--device") == 0) {
            devices_spec = need("--device");
        } else if (std::strcmp(argv[i], "--max-new-tokens") == 0) {
            max_new_tokens = static_cast<uint32_t>(std::strtoul(need("--max-new-tokens"), nullptr, 10));
        } else if (std::strcmp(argv[i], "--max-seq-len") == 0) {
            max_seq_len = static_cast<uint32_t>(std::strtoul(need("--max-seq-len"), nullptr, 10));
        } else if (std::strcmp(argv[i], "--tensor-parallel") == 0) {
            tp = static_cast<uint32_t>(std::strtoul(need("--tensor-parallel"), nullptr, 10));
        } else if (std::strcmp(argv[i], "--arena-gib") == 0) {
            arena_gib = std::strtod(need("--arena-gib"), nullptr);
            arena_fixed = true;
        } else if (std::strcmp(argv[i], "--working-set-reserve-gib") == 0) {
            working_set_reserve_gib = std::strtod(need("--working-set-reserve-gib"), nullptr);
        } else {
            std::fprintf(stderr, "unknown option: %s\n", argv[i]);
            return 2;
        }
    }

    if (model_dir.empty() || input_ids_file.empty()) {
        std::fprintf(stderr, "--model-dir and --input-ids-file are required\n");
        return 2;
    }

    const std::vector<int32_t> prompt_ids = read_ids_file(input_ids_file);
    if (prompt_ids.empty()) {
        std::fprintf(stderr, "no prompt ids read from %s\n", input_ids_file.c_str());
        return 1;
    }

    shelf::execution::ScopedKernelModeOverride mode_guard(
        shelf::execution::KernelMode::Correctness);

    shelf::models::ModelRuntimeRequest requested;
    requested.model_dir = model_dir;
    requested.max_seq_len = max_seq_len;
    requested.tensor_parallel = tp;
    requested.mtp = false;

    auto resolved_res = shelf::models::resolve_model_options(requested);
    if (!resolved_res.ok()) {
        std::fprintf(stderr, "resolve_model_options failed: %s\n",
                     resolved_res.status().message().c_str());
        return 1;
    }

    shelf::engine::ComputeConfig config;
    config.model_dir = model_dir;
    config.requested = requested;
    config.resolved = resolved_res.release();
    config.resolved_ready = true;
    config.mtp = false;
    config.max_seq_len = max_seq_len;
    config.max_concurrent_requests = 1;
    config.prefix_cache = false;
    config.devices = parse_devices(devices_spec);
    config.tp = tp;
    config.kv_cache_dtype = shelf::kernel::KVCacheDType::BF16;
    config.sampled_ids_only = tp > 1u;
    config.working_set_reserve_bytes = static_cast<std::size_t>(
        working_set_reserve_gib * 1024.0 * 1024.0 * 1024.0);
    if (arena_fixed) {
        config.arena_mode = shelf::engine::ArenaBudgetMode::Fixed;
        config.arena_bytes = static_cast<std::size_t>(
            arena_gib * 1024.0 * 1024.0 * 1024.0);
    } else {
        config.arena_mode = shelf::engine::ArenaBudgetMode::Auto;
        config.arena_bytes = 0;
    }

    const std::size_t rows = prompt_ids.size() + 1u < 16u ? 16u : prompt_ids.size() + 1u;
    config.max_num_batched_tokens = static_cast<uint32_t>(rows);

    if (!hidden_taps.empty()) {
        std::size_t pos = 0;
        while (pos <= hidden_taps.size()) {
            const std::size_t comma = hidden_taps.find(',', pos);
            const std::string tok = hidden_taps.substr(
                pos, comma == std::string::npos ? std::string::npos : comma - pos);
            if (!tok.empty()) {
                if (config.target_hidden_tap_count >= shelf::runtime::kMaxTargetHiddenTaps) {
                    std::fprintf(stderr, "--hidden-taps exceeds limit\n");
                    return 2;
                }
                config.target_hidden_taps[config.target_hidden_tap_count++] =
                    static_cast<uint32_t>(std::strtoul(tok.c_str(), nullptr, 10));
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    }

    auto runtime_res = shelf::engine::ComputeSession::create(config);
    if (!runtime_res.ok()) {
        std::fprintf(stderr, "ComputeSession::create failed: %s\n",
                     runtime_res.status().message().c_str());
        return 1;
    }
    auto runtime = runtime_res.release();

    shelf::scheduling::SamplingConfig sampling;
    sampling.temperature = 0.0f;

    auto submit_res = runtime->submit(
        prompt_ids, max_new_tokens, sampling,
        shelf::runtime::ThinkingBudget{}, shelf::scheduling::PostThinkingSampling{});
    if (!submit_res.ok()) {
        std::fprintf(stderr, "submit failed: %s\n", submit_res.status().message().c_str());
        return 1;
    }
    const uint64_t request_id = submit_res.release();

    for (;;) {
        const shelf::engine::RequestView req = runtime->request(request_id);
        if (!req.found ||
            req.state == shelf::runtime::RequestState::Finished ||
            req.sequence_position >= req.input_tokens_size) {
            break;
        }
        auto step_res = runtime->step();
        if (!step_res.ok() || !step_res.value().executed) {
            std::fprintf(stderr, "prefill step failed\n");
            return 1;
        }
        const shelf::Status sync = runtime->synchronize();
        if (!sync.ok()) {
            std::fprintf(stderr, "prefill sync failed: %s\n", sync.message().c_str());
            return 1;
        }
    }

    if (!dump_taps(*runtime, dump_hidden_dir, "prefill", prompt_ids.size())) return 1;

    while (runtime->has_pending()) {
        auto step_res = runtime->step();
        if (!step_res.ok() || !step_res.value().executed) {
            std::fprintf(stderr, "decode step failed\n");
            return 1;
        }
    }
    const shelf::Status final_sync = runtime->synchronize();
    if (!final_sync.ok()) {
        std::fprintf(stderr, "final sync failed: %s\n", final_sync.message().c_str());
        return 1;
    }

    const shelf::engine::RequestView req = runtime->request(request_id);
    std::printf("GENERATED_IDS=");
    for (std::size_t i = 0; i < req.generated_size; ++i) {
        if (i > 0) std::printf(",");
        std::printf("%d", req.generated[i]);
    }
    std::printf("\n");
    return 0;
}
