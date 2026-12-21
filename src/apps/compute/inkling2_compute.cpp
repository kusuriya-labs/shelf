#include <shelf/io/token_ids.h>
#include <shelf/models/backend_factory.h>

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace shelf::app {
namespace {

bool parse_positive(std::string_view arg, std::size_t& n) {
    const auto parsed = std::from_chars(arg.data(), arg.data() + arg.size(), n);
    return parsed.ec == std::errc{} && parsed.ptr == arg.data() + arg.size() && n > 0;
}

Result<std::vector<std::uint32_t>> generate_inkling2(
    const std::string& dir, std::span<const std::int32_t> ids, std::size_t count,
    std::size_t arena_bytes) {
    if (!count || ids.empty() ||
        std::any_of(ids.begin(), ids.end(), [](std::int32_t x) { return x < 0; })) {
        return Status::invalid_argument(
            "inkling2: invalid prompt or context length", __FILE__, __LINE__);
    }
    auto backend_res = models::create_inkling2_backend(dir, ids.size() + count - 1u, arena_bytes);
    if (!backend_res.ok()) return backend_res.status();
    auto backend = backend_res.release();
    runtime::GenerationRequest req;
    req.prompt_tokens.assign(ids.begin(), ids.end());
    req.max_new_tokens = static_cast<std::uint32_t>(count);
    auto admit_res = backend->admit(std::move(req));
    if (!admit_res.ok()) {
        (void)backend->shutdown();
        return admit_res.status();
    }
    std::vector<std::uint32_t> generated;
    generated.reserve(count);
    while (true) {
        auto step_res = backend->step();
        if (!step_res.ok()) {
            const Status sd = backend->shutdown();
            return sd.ok() ? step_res.status() : sd.with_context(step_res.status().message());
        }
        for (const auto& ev : step_res.value().events) {
            if (ev.token >= 0) generated.push_back(static_cast<std::uint32_t>(ev.token));
        }
        if (step_res.value().idle) break;
    }
    const Status closed = backend->shutdown();
    if (!closed.ok()) return closed;
    return generated;
}

}

int run_inkling2_compute(int argc, char** argv) {
    const bool help_all = argc == 2 && std::string_view(argv[1]) == "--help-all";
    const bool help = argc == 2 && (std::string_view(argv[1]) == "--help" || help_all);
    if (help || argc != 5) {
        std::fprintf(help ? stdout : stderr,
            "usage: shelf-compute inkling2 MODEL_DIR INPUT_IDS_FILE NEW_TOKENS ARENA_MIB\n");
        if (help_all) {
            std::fprintf(stdout, "Positional arguments are identical in all help tiers.\n");
        }
        return help ? 0 : 2;
    }
    constexpr std::size_t mib = 1024 * 1024;
    std::size_t count = 0, capacity_mib = 0;
    if (!parse_positive(argv[3], count) || !parse_positive(argv[4], capacity_mib) || capacity_mib > SIZE_MAX / mib) {
        std::fprintf(stderr, "inkling2: invalid generation length or arena size\n");
        return 2;
    }
    const auto ids = io::read_input_ids(argv[2]);
    auto result = generate_inkling2(argv[1], ids, count, capacity_mib * mib);
    if (!result.ok()) {
        std::fprintf(stderr, "%s\n", result.status().message().c_str());
        return 1;
    }
    const auto& tokens = result.value();
    std::printf("GENERATED_IDS=");
    for (std::size_t i = 0; i < tokens.size(); ++i)
        std::printf("%s%u", i ? "," : "", tokens[i]);
    std::printf("\nGENERATED_TOKENS=%zu\n", tokens.size());
    return 0;
}

}
