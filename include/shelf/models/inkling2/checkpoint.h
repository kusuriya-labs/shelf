#pragma once

#include <shelf/io/safetensors_reader.h>
#include <shelf/core/memory/types.h>

#include <array>
#include <optional>
#include <span>

namespace shelf::inkling2 {

struct Heads {
    std::size_t query, kv, dim;
};

struct Config {
    static constexpr std::size_t layers = 24, core_start = 6, core_end = 18, passes = 3;
    static constexpr std::size_t block_layers = 6, gate_rank = 64;
    std::size_t hidden, vocab, intermediate, experts, top_k, kernel, d_rel, extent, window;
    std::size_t unpadded_vocab, max_length, log_scaling_floor;
    std::optional<std::uint32_t> eos_token;
    Heads full, swa;
    std::array<bool, layers> local{};
    float norm_eps, log_scaling_alpha, qk_clip, rel_clip, logit_softcap;
    float gate_softcap, up_softcap, route_scale;
    bool normalize_values;
    bool exl3 = false;
};

struct Visit {
    std::size_t physical, pass, cache_slot;
    bool sliding, starts_block, restart;
};

Result<std::optional<Config>> probe_config(const std::string& dir);
std::array<Visit, 48> visits(const Config& config);

enum class Scheme { Bf16, F32, Nvfp4, Mxfp8, Exl3, Int8W32 };

struct TensorPlan {
    io::SType dtype;
    std::vector<std::size_t> shape;
    Scheme scheme;
};

using TextPlan = std::map<std::string, TensorPlan>;
Result<TextPlan> read_text_plan(const std::string& dir, const Config& config);

class HostCheckpoint {
public:
    static Result<HostCheckpoint> open(const std::string& dir);
    const Config& config() const { return config_; }
    const TextPlan& plan() const { return plan_; }
    Result<std::span<const std::byte>> bytes(const std::string& tensor) const;
    Result<std::vector<bf16_t>> expert_row(const std::string& tensor, std::size_t expert,
                                           std::size_t row) const;

private:
    Config config_;
    TextPlan plan_;
    std::vector<io::SafetensorsReader> shards_;
    std::map<std::string, std::size_t> locations_;
};

}
