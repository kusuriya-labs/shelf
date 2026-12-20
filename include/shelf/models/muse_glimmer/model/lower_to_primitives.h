#pragma once

#include <shelf/core/status.h>
#include <shelf/models/muse_glimmer/model/config.h>
#include <shelf/models/muse_glimmer/weights/model_weights.h>
#include <shelf/runtime/graph/lowered_primitives.h>
#include <shelf/runtime/rope_profile.h>

#include <cstdint>
#include <span>
#include <vector>

namespace shelf::muse_glimmer {

struct LowerOptions {
    std::span<const std::uint32_t> hidden_taps;
    std::vector<shelf::runtime::EffectiveRopeProfile>* rope_profiles_out = nullptr;
};

Result<shelf::runtime::LoweredPrimitives> lower_to_primitives(
    const Config& config, const ModelWeights& weights,
    const LowerOptions& options = {});

}
