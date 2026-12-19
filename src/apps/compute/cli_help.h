#pragma once

#include <cstddef>
#include <cstdio>

namespace shelf::app {

enum class CliHelpTier {
    Basic,
    Advanced,
    Debug,
};

struct CliHelpEntry {
    const char* spec;
    const char* description;
    CliHelpTier tier;
};

inline const char* cli_help_tier_name(CliHelpTier tier) {
    switch (tier) {
        case CliHelpTier::Basic: return "Basic";
        case CliHelpTier::Advanced: return "Advanced";
        case CliHelpTier::Debug: return "Debug / experimental";
    }
    return "Advanced";
}

inline void print_cli_help_tier(FILE* out, const CliHelpEntry* entries,
                                std::size_t count, CliHelpTier tier) {
    std::fprintf(out, "%s options:\n", cli_help_tier_name(tier));
    for (std::size_t i = 0; i < count; ++i) {
        if (entries[i].tier == tier) {
            std::fprintf(out, "  %s  %s\n", entries[i].spec, entries[i].description);
        }
    }
    std::fprintf(out, "\n");
}

inline void print_cli_help_entries(FILE* out, const CliHelpEntry* entries,
                                   std::size_t count, bool all) {
    if (!all) {
        print_cli_help_tier(out, entries, count, CliHelpTier::Basic);
        std::fprintf(out, "Use --help-all to show Basic, Advanced, and Debug / experimental options.\n");
        return;
    }
    print_cli_help_tier(out, entries, count, CliHelpTier::Basic);
    print_cli_help_tier(out, entries, count, CliHelpTier::Advanced);
    print_cli_help_tier(out, entries, count, CliHelpTier::Debug);
}

}
