#include "inkling2.h"
#include "quality_core.h"

#include <shelf/io/token_ids.h>
#include <shelf/models/loaded_model.h>

#include <chrono>
#include <cstdio>
#include <filesystem>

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
        const char* trace = std::getenv("SHELF_INKLING2_TRACE_FILE");
        if (exec.tracing() && trace) {
            sequence.push_back(quality::argmax(out.value().data(), out.value().size()));
            const auto& features = exec.features();
            FILE* file = std::fopen(trace, "wb");
            if (!file) return invalid("inkling2: cannot open trace file");
            const std::uint32_t header[4] = {2304, static_cast<std::uint32_t>(sequence.size()),
                                            static_cast<std::uint32_t>(prompt.size()), 0};
            const bool wrote = std::fwrite("PSFEAT01", 1, 8, file) == 8 && std::fwrite(header, sizeof(header), 1, file) == 1 &&
                               std::fwrite(sequence.data(), sizeof(std::uint32_t), sequence.size(), file) == sequence.size() &&
                               std::fwrite(features.data(), sizeof(std::uint16_t), features.size(), file) == features.size();
            if (std::fclose(file) != 0 || !wrote) return invalid("inkling2: cannot write trace file");
            std::printf("TRACE_TOKENS=%zu\nTRACE_FEATURE_ROWS=%zu\n", sequence.size(), features.size() / (4 * 2304));
            // Exactness of a batched verify pass: 8 rows at a time through the multi-row path against the
            // argmax of the single-token decode path that produced the sequence.
            exec.reset();
            auto first = exec.forward(prompt, Executor::Output::Last);
            if (!first.ok()) return first.status();
            std::size_t rows = 0, mismatch = 0;
            auto compare = [&](std::span<const float> logits, std::size_t target) {
                ++rows;
                mismatch += quality::argmax(logits.data(), logits.size()) != sequence[target];
            };
            compare(first.value(), prompt.size());
            for (std::size_t i = prompt.size(); i + 8 < sequence.size(); i += 8) {
                const auto verify = exec.forward(std::span<const std::uint32_t>(sequence).subspan(i, 8), Executor::Output::All);
                if (!verify.ok()) return verify.status();
                const auto vocab = verify.value().size() / 8;
                for (std::size_t r = 0; r < 8; ++r)
                    compare(std::span(verify.value()).subspan(r * vocab, vocab), i + r + 1);
            }
            std::printf("VERIFY_ROWS=%zu\nVERIFY_ARGMAX_MISMATCH=%zu\n", rows, mismatch);
        }
    }
    return Status::make_ok();
}

Status run(const InklingOptions& opts, const inkling2::Config& cfg,
           std::span<const std::uint32_t> tokens, std::size_t start, gpu::GpuArena& arena,
           std::size_t free_before) {
    const auto load_begin = Clock::now();
    auto model = models::LoadedModel::load(opts.model_dir, arena, nullptr);
    if (!model.ok()) return model.status();
    const double load_sec = std::chrono::duration<double>(Clock::now() - load_begin).count();
    const auto weights = arena.used();
    const auto limit = tokens.size() - (opts.kind == InklingBench::Quality);
    auto exec = model.value().create_inkling2_executor(arena, limit, nullptr);
    if (!exec.ok()) return exec.status();
    std::size_t free_after, total;
    auto status = hip_status(hipMemGetInfo(&free_after, &total), "inkling2: measure VRAM");
    if (!status.ok()) return status;
    const auto kv = exec.value().kv_bytes();
    std::printf("INKLING_EXPERTS=%s\nINKLING_LOAD_SECONDS=%.9f\nINKLING_CONTEXT=%zu\n"
                "INKLING_WEIGHTS_BYTES=%zu\nINKLING_KV_BYTES=%zu\nINKLING_OTHER_STATE_BYTES=%zu\n"
                "INKLING_ARENA_COMMITTED_BYTES=%zu\nINKLING_VRAM_DELTA_BYTES=%zu\n",
                cfg.exl3 ? "exl3_mul24" : exec.value().fast_experts() ? "fast" : "reference",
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
    constexpr std::size_t margin = 820 * 1024 * 1024;
    const double requested = opts.arena_gib * (1ull << 30);
    if (!std::isfinite(requested) || requested < 0 || requested > free)
        return fail(invalid("inkling2: arena exceeds available VRAM"));
    const auto bytes = requested ? static_cast<std::size_t>(requested) : (free > margin ? free - margin : free / 2);
    auto arena = gpu::GpuArena::create(opts.device, bytes);
    if (!arena.ok()) return fail(arena.status());
    s = run(opts, cfg, tokens, start, arena.value(), free);
    const auto cleanup = arena.value().shutdown();
    if (!s.ok()) return fail(cleanup.ok() ? s : cleanup.with_context(s.message()));
    return cleanup.ok() ? 0 : fail(cleanup);
}

}
