#pragma once
#include <shelf/core/status.h>
#include <shelf/runtime/rope_profile.h>
#include <cstdint>
#include <string>

namespace shelf {
namespace qwen_backbone {

using ::shelf::runtime::EffectiveRopeProfile;

struct QwenRopeParameters {
    std::string rope_type = "default";
    double theta = 10000000.0;
    double partial_rotary_factor = 0.25;
    bool has_factor = false;
    double factor = 1.0;
    std::uint32_t original_max_position_embeddings = 0;
    std::uint32_t max_position_embeddings = 0;
    std::uint32_t head_dim = 0;
    double beta_fast = 32.0;
    double beta_slow = 1.0;
    bool truncate = true;
    bool has_attention_factor = false;
    double attention_factor = 1.0;
};

enum class RopeFactorSelection : std::uint8_t { Auto, One, Two, Four };

Result<QwenRopeParameters> read_qwen_rope_parameters(const std::string& model_dir);

Result<RopeFactorSelection> parse_rope_factor_selection(const std::string& text);

Result<EffectiveRopeProfile> resolve_effective_rope_profile(
    const QwenRopeParameters& params, RopeFactorSelection selection);

std::uint32_t rope_max_seq_len_cap(const EffectiveRopeProfile& profile);

}
}
