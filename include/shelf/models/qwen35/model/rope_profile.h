#pragma once

#include <shelf/models/common/qwen_backbone/rope/profile.h>

namespace shelf {
namespace qwen35 {

// RoPE profile resolution is shared by every Qwen family: it reads the generic
// `text_config.rope_parameters` block. The Qwen35 names stay as aliases for the existing
// call sites.
using Qwen35RopeParameters = ::shelf::qwen_backbone::QwenRopeParameters;
using EffectiveRopeProfile = ::shelf::runtime::EffectiveRopeProfile;
using ::shelf::qwen_backbone::RopeFactorSelection;
using ::shelf::qwen_backbone::parse_rope_factor_selection;
using ::shelf::qwen_backbone::read_qwen_rope_parameters;
using ::shelf::qwen_backbone::resolve_effective_rope_profile;
using ::shelf::qwen_backbone::rope_max_seq_len_cap;

inline Result<Qwen35RopeParameters> read_qwen35_rope_parameters(const std::string& model_dir) {
    return read_qwen_rope_parameters(model_dir);
}

}  // namespace qwen35
}  // namespace shelf
