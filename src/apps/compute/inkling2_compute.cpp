#include <shelf/engine/inkling2_generation.h>
#include <shelf/io/token_ids.h>

#include <charconv>
#include <cstdio>
#include <string_view>

namespace shelf::app {
namespace {

bool parse_positive(std::string_view arg, std::size_t& n) {
    const auto parsed = std::from_chars(arg.data(), arg.data() + arg.size(), n);
    return parsed.ec == std::errc{} && parsed.ptr == arg.data() + arg.size() && n > 0;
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
    auto result = engine::generate_inkling2(argv[1], ids, count, capacity_mib * mib);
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
