#pragma once

#include "bench_runners.h"

#include <cstddef>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace shelf::bench {

enum class SuiteCaseKind {
    Pp,
    Tg,
    Batch,
    Quality,
};

const char* suite_case_kind_name(SuiteCaseKind kind) noexcept;

struct SuiteCaseSpec {
    std::string name;
    SuiteCaseKind kind = SuiteCaseKind::Pp;
    PpOptions pp;
    TgOptions tg;
    BatchOptions batch;
    QualityOptions quality;
};

struct SuiteCliFlags {
    bool model_dir = false;
    bool devices = false;
    bool tp = false;
    bool ep = false;
    bool backbone_tp = false;
    bool arena_gib = false;
    bool page_tokens = false;
    bool kv_cache_dtype = false;
    bool rope_factor = false;
    bool tokens_file = false;
    bool tokens_offset = false;
    bool decode_backend = false;
    bool loop_adapter = false;
    bool loop_depth = false;
    bool loop_gate = false;
    bool loop_cd_alpha = false;
};

struct SuiteOptions {
    std::string model_dir;
    std::vector<int> devices = {0};
    int tp = 1;
    int ep = 1;
    int backbone_tp = 0;
    double arena_gib = 0.0;
    bool arena_auto = true;
    int page_tokens = 16;
    std::string kv_cache_dtype = "bf16";
    shelf::kernel::RotG4KVCacheFormat rotg4_format{};
    std::string rope_factor = "auto";
    std::string tokens_file;
    int tokens_offset = 0;
    shelf::runtime::DecodeBackend decode_backend =
        shelf::runtime::DecodeBackend::Hip;
    std::string loop_adapter;
    int loop_depth = 0;
    std::string loop_gate = "think";
    double loop_cd_alpha = -1.0;
    std::string spec_path;
    std::string json_out;
    std::vector<std::string> cli_cases;
    std::vector<std::pair<std::string, std::string>> env_overrides;
    SuiteCliFlags cli_set{};
    std::vector<SuiteCaseSpec> cases;
};

struct SuiteCaseOutcome {
    std::size_t index = 0;
    std::string name;
    SuiteCaseKind kind = SuiteCaseKind::Pp;
    bool ok = false;
    int exit_code = 0;
    double case_wall_ms = 0.0;
    std::size_t case_arena_capacity_bytes = 0;
    PpResult pp;
    TgResult tg;
    BatchResult batch;
    QualityResult quality;
};

struct SuiteReport {
    std::string model_dir;
    std::vector<int> devices;
    int tp = 1;
    int ep = 1;
    double model_load_ms = 0.0;
    double total_wall_ms = 0.0;
    std::size_t weight_arena_used_bytes = 0;
    std::size_t weight_arena_committed_bytes = 0;
    std::vector<SuiteCaseOutcome> cases;
};

void print_suite_usage(FILE* out);

bool parse_suite_cli(int argc, char** argv, SuiteOptions& opts,
                     bool& help_requested, std::string& error);

bool load_suite_spec_json(const std::string& json_text, SuiteOptions& opts,
                          std::string& error);

bool parse_suite_cli_cases(SuiteOptions& opts, std::string& error);

bool finalize_suite_options(SuiteOptions& opts, std::string& error);

std::string serialize_suite_report_json(const SuiteReport& report);

}
