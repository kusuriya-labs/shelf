#include "inkling2.h"
#include "quality_core.h"

#include <shelf/core/memory/auto_arena_budget.h>
#include <shelf/io/token_ids.h>
#include <shelf/models/inkling2/dspark.h>
#include <shelf/models/loaded_model.h>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <memory>

namespace shelf::bench {
namespace {

using Clock = std::chrono::steady_clock;
using inkling2::Executor;

Status invalid(const char* message) {
    return Status::invalid_argument(message, __FILE__, __LINE__);
}

Status hip_status(hipError_t error, const char* operation) {
    return error == hipSuccess ? Status::make_ok()
        : Status::hip_error(operation, hipGetErrorString(error), __FILE__, __LINE__);
}

bool finite(std::span<const float> row) {
    return std::ranges::all_of(row, [](float x) { return std::isfinite(x); });
}

Status score(Executor& exec, const InklingOptions& opts, std::span<const std::uint32_t> tokens,
             std::uint32_t vocab, std::size_t start) {
    quality::DumpWriter writer;
    quality::DumpReader reader;
    quality::Metrics metrics;
    const auto positions = tokens.size() - start;
    std::string error;
    if (!opts.compare.empty()) {
        if (!reader.open(opts.compare, error)) return invalid(error.c_str());
        const auto& header = reader.header();
        if (header.positions != positions || header.vocab != vocab || header.reserved != start ||
            header.kv_dtype != static_cast<std::uint32_t>(quality::KvDtype::Bf16))
            return invalid("inkling2: incompatible baseline header");
    }
    std::error_code ec;
    if (!opts.dump.empty() && (opts.dump == opts.compare ||
        (!opts.compare.empty() && std::filesystem::equivalent(opts.dump, opts.compare, ec)) ||
        !writer.open(opts.dump, vocab, quality::KvDtype::Bf16, start)))
        return invalid("inkling2: cannot open quality output");
    const auto prefill = exec.forward(tokens.first(start - 1), Executor::Output::Last);
    if (!prefill.ok()) return prefill.status();
    if (!finite(prefill.value())) return invalid("inkling2: non-finite prefill logits");
    std::vector<float> baseline;
    double nll = 0;
    for (auto i = start; i < tokens.size(); ++i) {
        auto out = exec.forward(tokens.subspan(i - 1, 1), Executor::Output::Last);
        if (!out.ok()) return out.status();
        if (!finite(out.value())) return invalid("inkling2: non-finite quality logits");
        const auto* row = out.value().data();
        if (!opts.dump.empty() && !writer.write(tokens[i], i, row))
            return invalid("inkling2: cannot write quality logits");
        if (!opts.compare.empty()) {
            std::int32_t target;
            std::uint32_t position;
            if (!reader.read(baseline, target, position, error) || position != i ||
                target != static_cast<std::int32_t>(tokens[i]) || !finite(baseline))
                return invalid("inkling2: invalid baseline row");
            quality::accumulate_row(baseline.data(), row, vocab, target, metrics);
        }
        nll += quality::row_nll(row, vocab, tokens[i]);
    }
    const bool wrote = writer.close();
    const bool read = reader.close();
    if (!wrote || !read) return invalid("inkling2: cannot close quality file");
    std::printf("QUALITY_POSITIONS=%zu\nQUALITY_VOCAB=%u\nQUALITY_SCORE_START=%zu\n"
                "QUALITY_PPL_CANDIDATE=%.9g\n", positions, vocab, start, quality::perplexity(nll, positions));
    if (!opts.dump.empty())
        std::printf("QUALITY_DUMP=%s\nQUALITY_DUMP_POSITIONS=%zu\n", opts.dump.c_str(), positions);
    if (metrics.positions)
        std::printf("QUALITY_PPL_BASELINE=%.9g\nQUALITY_KL_MEAN=%.9g\n"
                    "QUALITY_TOP1_AGREEMENT=%.9g\nQUALITY_LOGIT_MAX_ABS_DELTA=%.9g\n",
                    quality::perplexity(metrics.nll_base, metrics.positions),
                    quality::mean_kl(metrics), quality::top1_agreement(metrics), metrics.max_abs_delta);
    return Status::make_ok();
}

Status time(Executor& exec, const InklingOptions& opts, std::span<const std::uint32_t> tokens) {
    const bool prefill = opts.kind == InklingBench::Prefill;
    const auto prompt = tokens.first(opts.context);
    const auto report = [](const char* mode, std::size_t n, Clock::time_point begin) {
        const double elapsed = std::chrono::duration<double>(Clock::now() - begin).count();
        std::printf("%s_TOKENS=%zu\n%s_SECONDS=%.9f\n%s_TOKENS_PER_SEC=%.9f\n",
                    mode, n, mode, elapsed, mode, n / elapsed);
        if (std::string_view(mode) != "TG_PREFILL")
            std::printf("wall_tokens_per_sec=%.9f\n", n / elapsed);
    };
    if (prefill) {
        for (std::size_t i = 0; i < opts.warmup + opts.runs; ++i) {
            exec.reset();
            const auto begin = Clock::now();
            const auto out = exec.forward(prompt, Executor::Output::Last);
            if (!out.ok()) return out.status();
            if (i >= opts.warmup) report("PP", prompt.size(), begin);
            if (!finite(out.value())) return invalid("inkling2: non-finite prefill logits");
        }
    } else {
        const auto prefill_begin = Clock::now();
        auto out = exec.forward(prompt, Executor::Output::Last);
        if (!out.ok()) return out.status();
        report("TG_PREFILL", prompt.size(), prefill_begin);
        std::vector<std::uint32_t> sequence(prompt.begin(), prompt.end());
        if (opts.greedy && exec.mcu_decode() && !exec.tracing()) {
            if (!finite(out.value())) return invalid("inkling2: non-finite prefill logits");
            std::uint32_t cur = static_cast<std::uint32_t>(
                quality::argmax(out.value().data(), out.value().size()));
            const std::size_t burst_cap = inkling2::inkling2_mcu_burst_cap();
            std::size_t done = 0;
            while (done < opts.warmup) {
                const std::size_t step = std::min(burst_cap, opts.warmup - done);
                auto burst = exec.decode_greedy_burst(cur, step, false);
                if (!burst.ok()) return burst.status();
                for (auto id : burst.value()) {
                    sequence.push_back(cur);
                    cur = id;
                }
                done += burst.value().size();
            }
            const auto begin = Clock::now();
            done = 0;
            while (done < opts.tokens) {
                const std::size_t step = std::min(burst_cap, opts.tokens - done);
                auto burst = exec.decode_greedy_burst(cur, step, false);
                if (!burst.ok()) return burst.status();
                for (auto id : burst.value()) {
                    sequence.push_back(cur);
                    cur = id;
                }
                done += burst.value().size();
            }
            report("TG", opts.tokens, begin);
            return Status::make_ok();
        }
        Clock::time_point begin;
        for (std::size_t i = 0; i < opts.warmup + opts.tokens; ++i) {
            if (!finite(out.value())) return invalid("inkling2: non-finite decode logits");
            if (i == opts.warmup) begin = Clock::now();
            const auto id = opts.greedy ? quality::argmax(out.value().data(), out.value().size())
                                        : tokens[opts.context + i];
            sequence.push_back(id);
            out = exec.forward(std::span(&id, 1), Executor::Output::Last);
            if (!out.ok()) return out.status();
        }
        report("TG", opts.tokens, begin);
        if (!finite(out.value())) return invalid("inkling2: non-finite decode logits");
    }
    return Status::make_ok();
}

Status run(const InklingOptions& opts, const inkling2::Config& cfg,
           std::span<const std::uint32_t> tokens, std::size_t start, gpu::GpuArena& arena,
           std::size_t free_before) {
    const auto load_begin = Clock::now();
    auto loaded = inkling2::ModelWeights::load(opts.model_dir, arena, nullptr);
    if (!loaded.ok()) return loaded.status();
    auto model = std::make_shared<inkling2::ModelWeights>(loaded.release());
    const double load_sec = std::chrono::duration<double>(Clock::now() - load_begin).count();
    const auto weights = arena.used();
    const auto limit = tokens.size() - (opts.kind == InklingBench::Quality);
    auto exec = inkling2::Executor::create(
        model, arena, limit, nullptr,
        opts.rotg4_kv ? inkling2::Executor::KvCacheDtype::RotG4 : inkling2::Executor::KvCacheDtype::Bf16);
    if (!exec.ok()) return exec.status();
    std::size_t free_after, total;
    auto status = hip_status(hipMemGetInfo(&free_after, &total), "inkling2: measure VRAM");
    if (!status.ok()) return status;
    const auto kv = exec.value().kv_bytes();
    std::printf("INKLING_EXPERTS=%s\nINKLING_KV_DTYPE=%s\nINKLING_MCU=%d\nINKLING_MCU_GRID=%u\nINKLING_MCU_SHARED_WGP=%d\n"
                "INKLING_LOAD_SECONDS=%.9f\nINKLING_CONTEXT=%zu\n"
                "INKLING_WEIGHTS_BYTES=%zu\nINKLING_KV_BYTES=%zu\nINKLING_OTHER_STATE_BYTES=%zu\n"
                "INKLING_ARENA_COMMITTED_BYTES=%zu\nINKLING_VRAM_DELTA_BYTES=%zu\n",
                cfg.exl3 ? "exl3_mul24" : exec.value().fast_experts() ? "fast" : "reference",
                exec.value().kv_dtype() == inkling2::Executor::KvCacheDtype::RotG4 ? "rotg4:k4v4" : "bf16",
                exec.value().mcu_decode() ? 1 : 0,
                exec.value().mcu_active_grid(),
                exec.value().mcu_shared_wgp() ? 1 : 0,
                load_sec, opts.context, weights, kv,
                arena.used() - weights - kv, arena.committed(), free_before > free_after ? free_before - free_after : 0);
    const auto result = opts.kind == InklingBench::Quality ? score(exec.value(), opts, tokens, cfg.unpadded_vocab, start)
                                                           : time(exec.value(), opts, tokens);
    const auto closed = exec.value().shutdown();
    return result.ok() ? closed : result;
}

}

int run_inkling(const InklingOptions& opts, const inkling2::Config& cfg) {
    const auto fail = [](const Status& s) {
        std::fprintf(stderr, "%s\n", s.message().c_str());
        return 1;
    };
    auto count = opts.context;
    std::size_t start = 0;
    const auto corpus = opts.tokens_file.empty() ? std::vector<int32_t>{} : io::read_input_ids(opts.tokens_file);
    if (opts.kind == InklingBench::Quality) {
        start = opts.score_start ? opts.score_start : opts.context + 1;
        if (start <= opts.context || start >= corpus.size())
            return fail(invalid("inkling2: invalid score start or short corpus"));
        const auto available = corpus.size() - start;
        count = start + std::min({opts.tokens ? opts.tokens : available, available, std::size_t{2048}});
    } else if (opts.kind == InklingBench::Decode) {
        count += opts.warmup + opts.tokens;
    }
    if (!opts.context || count - (opts.kind == InklingBench::Quality) > cfg.max_length ||
        (!opts.tokens_file.empty() &&
         (opts.offset > corpus.size() || count > corpus.size() - opts.offset)))
        return fail(invalid("inkling2: invalid context length or short token corpus"));
    std::vector<std::uint32_t> tokens(count);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const auto id = corpus.empty() ? static_cast<std::int32_t>((i * 1664525ull + 1013904223) % cfg.unpadded_vocab)
                                       : corpus[opts.offset + i];
        if (id < 0 || static_cast<std::size_t>(id) >= cfg.unpadded_vocab)
            return fail(invalid("inkling2: token outside unpadded vocabulary"));
        tokens[i] = id;
    }
    auto device = gpu::ScopedDevice::create(opts.device);
    if (!device.ok()) return fail(device.status());
    std::size_t free, total;
    auto s = hip_status(hipMemGetInfo(&free, &total), "inkling2: query available VRAM");
    if (!s.ok()) return fail(s);
    const double requested = opts.arena_gib * (1ull << 30);
    if (!std::isfinite(requested) || requested < 0 || requested > free)
        return fail(invalid("inkling2: arena exceeds available VRAM"));
    std::size_t bytes = 0u;
    if (requested) {
        bytes = static_cast<std::size_t>(requested);
    } else {
        auto cap = shelf::gpu::compute_auto_arena_capacity(free);
        if (!cap.ok()) return fail(cap.status());
        bytes = cap.value();
    }
    auto arena = gpu::GpuArena::create(opts.device, bytes);
    if (!arena.ok()) return fail(arena.status());
    s = run(opts, cfg, tokens, start, arena.value(), free);
    const auto cleanup = arena.value().shutdown();
    if (!s.ok()) return fail(cleanup.ok() ? s : cleanup.with_context(s.message()));
    return cleanup.ok() ? 0 : fail(cleanup);
}

}
