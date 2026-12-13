#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/models/qwen4/clef/clef_head_config.h>
#include <shelf/models/qwen4/clef/clef_head_weights.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace shelf::qwen4::clef {

Result<std::vector<std::vector<float>>> clef_head_forward_cpu(
    const ClefHeadHostWeights& weights,
    const bf16_t* hidden_states,
    std::uint32_t seq_len,
    const bf16_t* lm_head_weight,
    std::size_t vocab_size,
    const ClefDecideRequest& request,
    bool hidden_already_normalized = false);

}
