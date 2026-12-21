#pragma once

#include <shelf/models/common/rope_profile.h>

namespace shelf {
namespace qwen35 {

using Qwen35RopeParameters = ::shelf::models::RopeParameters;
using EffectiveRopeProfile = ::shelf::runtime::EffectiveRopeProfile;
using ::shelf::models::RopeFactorSelection;
using ::shelf::models::parse_rope_factor_selection;
using ::shelf::models::read_rope_parameters;
using ::shelf::models::resolve_effective_rope_profile;
using ::shelf::models::rope_max_seq_len_cap;

inline Result<Qwen35RopeParameters> read_qwen35_rope_parameters(const std::string& model_dir) {
    return read_rope_parameters(model_dir);
}

}
}
