#include "atomic_output.h"
#include "bench_runners.h"
#include "inkling2.h"
#include "suite_spec.h"

#include <shelf/core/memory/arena.h>
#include <shelf/models/loaded_model.h>
#include <shelf/runtime/executor.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>

namespace {

using shelf::bench::SuiteCaseKind;
using shelf::bench::SuiteCaseOutcome;
using shelf::bench::SuiteOptions;
using shelf::bench::SuiteReport;

bool read_spec_text(const std::string& path, std::string& out, std::string& error) {
    std::ifstream file;
    if (path != "-") {
        file.open(path, std::ios::binary);
        if (!file) {
            error = "cannot open spec file: " + path;
            return false;
        }
    }
    std::istream& input = path == "-" ? std::cin : file;
    char buffer[8192];
    out.clear();
    while (input.read(buffer, sizeof(buffer))) out.append(buffer, sizeof(buffer));
    out.append(buffer, static_cast<std::size_t>(input.gcount()));
    if (input.bad() || !input.eof()) {
        error = "failed to read spec: " + path;
        return false;
    }
    return true;
}

bool write_json_output(const std::string& path, const std::string& content, std::string& error) {
    if (path.empty() || path == "-") {
        const std::size_t written = std::fwrite(content.data(), 1, content.size(), stdout);
        if (written != content.size() || std::fflush(stdout) != 0) {
            error = "failed to write JSON report to stdout";
            return false;
        }
        return true;
    }
    shelf::bench::AtomicOutput output;
    FILE* file = output.open(path);
    if (!file || std::fwrite(content.data(), 1, content.size(), file) != content.size() ||
        !output.commit()) {
        error = "failed to write --json-out file: " + path;
        return false;
    }
    return true;
}

}

int run_suite(int argc, char** argv) {
    const auto total_start = std::chrono::steady_clock::now();

    SuiteOptions opts;
    bool help_requested = false;
    std::string error;
    if (!shelf::bench::parse_suite_cli(argc, argv, opts, help_requested, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        shelf::bench::print_suite_usage(stderr);
        return 2;
    }
    if (help_requested) {
        shelf::bench::print_suite_usage(stdout);
        return 0;
    }

    if (!opts.spec_path.empty()) {
        std::string spec_text;
        if (!read_spec_text(opts.spec_path, spec_text, error)) {
            std::fprintf(stderr, "%s\n", error.c_str());
            return 2;
        }
        if (!shelf::bench::load_suite_spec_json(spec_text, opts, error)) {
            std::fprintf(stderr, "%s\n", error.c_str());
            return 2;
        }
    }
    if (!shelf::bench::parse_suite_cli_cases(opts, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 2;
    }
    if (!shelf::bench::finalize_suite_options(opts, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 2;
    }

    const auto inkling = shelf::inkling2::probe_config(opts.model_dir);
    if (!inkling.ok()) {
        std::fprintf(stderr, "%s\n", inkling.status().message().c_str());
        return 1;
    }
    if (inkling.value()) {
        std::fprintf(stderr, "suite does not support inkling2 checkpoints\n");
        return 2;
    }

    for (const auto& kv : opts.env_overrides) {
        if (setenv(kv.first.c_str(), kv.second.c_str(), 1) != 0) {
            std::perror(kv.first.c_str());
            return 1;
        }
    }

    const int device = opts.devices[0];
    hipError_t hip_err = hipSetDevice(device);
    if (hip_err != hipSuccess) {
        std::fprintf(stderr, "hipSetDevice failed: %s\n", hipGetErrorString(hip_err));
        return 1;
    }
    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count == 0) {
        std::fprintf(stderr, "no GPU available\n");
        return 1;
    }
    if (device >= dev_count) {
        std::fprintf(stderr, "device %d out of range (visible devices: %d)\n", device, dev_count);
        return 1;
    }

    std::size_t arena_bytes = 0;
    const std::size_t margin = 820ull * 1024ull * 1024ull;
    if (opts.arena_auto) {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        hip_err = hipMemGetInfo(&free_bytes, &total_bytes);
        if (hip_err != hipSuccess) {
            std::fprintf(stderr, "hipMemGetInfo failed: %s\n", hipGetErrorString(hip_err));
            return 1;
        }
        arena_bytes = free_bytes > margin ? free_bytes - margin : free_bytes / 2u;
        if (arena_bytes == 0) {
            std::fprintf(stderr, "no VRAM available for the arena\n");
            return 1;
        }
        std::fprintf(stderr, "suite arena auto: free=%zu capacity=%zu\n",
                     free_bytes, arena_bytes);
    } else {
        arena_bytes = static_cast<std::size_t>(opts.arena_gib * 1024.0 * 1024.0 * 1024.0);
    }

    hipStream_t stream = nullptr;
    hip_err = hipStreamCreate(&stream);
    if (hip_err != hipSuccess) {
        std::fprintf(stderr, "hipStreamCreate failed: %s\n", hipGetErrorString(hip_err));
        return 1;
    }

    auto arena_result = shelf::gpu::GpuArena::create(device, arena_bytes);
    if (!arena_result.ok()) {
        std::fprintf(stderr, "GpuArena::create failed: %s\n",
                     arena_result.status().message().c_str());
        (void)hipStreamDestroy(stream);
        return 1;
    }
    auto arena = std::make_unique<shelf::gpu::GpuArena>(arena_result.release());

    const auto load_start = std::chrono::steady_clock::now();
    auto model_result = shelf::models::LoadedModel::load(opts.model_dir, *arena, stream);
    if (!model_result.ok()) {
        std::fprintf(stderr, "model load failed: %s\n", model_result.status().message().c_str());
        (void)arena->shutdown();
        (void)hipStreamDestroy(stream);
        return 1;
    }
    auto loaded_model = std::make_unique<shelf::models::LoadedModel>(model_result.release());

    if (!opts.loop_adapter.empty()) {
        int max_loop_depth = opts.loop_depth;
        for (const auto& c : opts.cases) {
            if (c.kind == SuiteCaseKind::Tg && c.tg.loop_depth > max_loop_depth) {
                max_loop_depth = c.tg.loop_depth;
            }
        }
        const shelf::Status loop_st = loaded_model->load_looped_adapter(
            opts.loop_adapter, opts.model_dir, static_cast<uint32_t>(max_loop_depth),
            *arena, stream);
        if (!loop_st.ok()) {
            std::fprintf(stderr, "load_looped_adapter failed: %s\n", loop_st.message().c_str());
            loaded_model.reset();
            (void)arena->shutdown();
            (void)hipStreamDestroy(stream);
            return 1;
        }
    }

    hip_err = hipStreamSynchronize(stream);
    if (hip_err != hipSuccess) {
        std::fprintf(stderr, "weight sync failed: %s\n", hipGetErrorString(hip_err));
        loaded_model.reset();
        (void)arena->shutdown();
        (void)hipStreamDestroy(stream);
        return 1;
    }
    const auto load_end = std::chrono::steady_clock::now();

    const std::size_t weight_mark = arena->used();
    const std::size_t case_headroom =
        arena->capacity() > weight_mark ? arena->capacity() - weight_mark : 0u;

    SuiteReport report;
    report.model_dir = opts.model_dir;
    report.devices = opts.devices;
    report.tp = opts.tp;
    report.ep = opts.ep;
    report.model_load_ms =
        std::chrono::duration<double, std::milli>(load_end - load_start).count();
    report.weight_arena_used_bytes = weight_mark;
    report.weight_arena_committed_bytes = arena->committed();

    std::fprintf(stderr,
                 "[suite] model loaded in %.1f ms (weight_used=%zu arena_capacity=%zu headroom=%zu cases=%zu)\n",
                 report.model_load_ms, weight_mark, arena->capacity(),
                 case_headroom, opts.cases.size());

    const bool json_to_stdout = opts.json_out.empty() || opts.json_out == "-";
    FILE* case_log_out = json_to_stdout ? stderr : stdout;

    int final_rc = 0;
    for (std::size_t i = 0; i < opts.cases.size(); ++i) {
        const auto& spec = opts.cases[i];

        std::fprintf(stderr, "[suite] case %zu/%zu name=%s kind=%s headroom=%zu\n",
                     i + 1u, opts.cases.size(), spec.name.c_str(),
                     shelf::bench::suite_case_kind_name(spec.kind), case_headroom);

        ::shelf::runtime::perf_stats_reset();
        const auto case_start = std::chrono::steady_clock::now();

        SuiteCaseOutcome outcome;
        outcome.index = i;
        outcome.name = spec.name;
        outcome.kind = spec.kind;
        outcome.case_arena_capacity_bytes = case_headroom;

        int case_rc = 0;
        switch (spec.kind) {
            case SuiteCaseKind::Pp:
                case_rc = shelf::bench::run_pp_loaded(
                    spec.pp, *loaded_model, *arena, stream, case_log_out, &outcome.pp);
                break;
            case SuiteCaseKind::Tg:
                case_rc = shelf::bench::run_tg_loaded(
                    spec.tg, *loaded_model, *arena, stream, case_log_out, &outcome.tg);
                break;
            case SuiteCaseKind::Batch:
                case_rc = shelf::bench::run_batch_loaded(
                    spec.batch, *loaded_model, *arena, stream, case_log_out, &outcome.batch);
                break;
            case SuiteCaseKind::Quality:
                case_rc = shelf::bench::run_quality_loaded(
                    spec.quality, *loaded_model, *arena, stream, case_log_out, &outcome.quality);
                break;
        }

        if (case_rc != 0) {
            std::fprintf(stderr, "[suite] case %zu (%s) failed with exit code %d\n",
                         i + 1u, spec.name.c_str(), case_rc);
            final_rc = case_rc;
            break;
        }
        const shelf::Status rewind_st = arena->rewind(weight_mark, stream);
        ::shelf::runtime::perf_stats_reset();

        const auto case_end = std::chrono::steady_clock::now();
        outcome.case_wall_ms =
            std::chrono::duration<double, std::milli>(case_end - case_start).count();
        outcome.ok = rewind_st.ok();
        report.cases.push_back(std::move(outcome));

        if (!rewind_st.ok()) {
            std::fprintf(stderr, "[suite] case %zu (%s) arena rewind failed: %s\n",
                         i + 1u, spec.name.c_str(), rewind_st.message().c_str());
            final_rc = 1;
            break;
        }
    }

    if (final_rc != 0) {
        const hipError_t sync_err = hipDeviceSynchronize();
        if (sync_err != hipSuccess) {
            std::fprintf(stderr, "final sync failed: %s\n", hipGetErrorString(sync_err));
        }
    }
    loaded_model.reset();
    const shelf::Status arena_shut = arena->shutdown();
    arena.reset();
    const hipError_t destroy_err = hipStreamDestroy(stream);

    if (final_rc != 0) return final_rc;
    if (!arena_shut.ok()) {
        std::fprintf(stderr, "arena shutdown failed: %s\n", arena_shut.message().c_str());
        return 1;
    }
    if (destroy_err != hipSuccess) {
        std::fprintf(stderr, "hipStreamDestroy failed: %s\n", hipGetErrorString(destroy_err));
        return 1;
    }

    const auto total_end = std::chrono::steady_clock::now();
    report.total_wall_ms =
        std::chrono::duration<double, std::milli>(total_end - total_start).count();

    const std::string json_out_text = shelf::bench::serialize_suite_report_json(report);
    if (!write_json_output(opts.json_out, json_out_text, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    return 0;
}
