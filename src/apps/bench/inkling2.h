#pragma once

#include <cstddef>
#include <string>

namespace shelf::inkling2 {
struct Config;
}

namespace shelf::bench {

enum class InklingBench { Prefill, Decode, Quality };

struct InklingOptions {
    InklingBench kind;
    std::string model_dir;
    std::string tokens_file;
    int device;
    double arena_gib;
    std::size_t context;
    std::size_t tokens = 0;
    std::size_t warmup = 0;
    std::size_t runs = 1;
    std::size_t offset = 0;
    std::size_t score_start = 0;
    bool greedy = false;
    bool rotg4_kv = false;
    std::string dump;
    std::string compare;
};

int run_inkling(const InklingOptions& options, const inkling2::Config& config);

}
