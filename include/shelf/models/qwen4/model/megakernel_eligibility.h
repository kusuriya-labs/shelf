#pragma once

#include <shelf/models/qwen4/moe/weights.h>
#include <shelf/models/qwen4/model/config.h>

namespace shelf {
namespace qwen4 {

bool qwen4_35b_megakernel_capable(const Qwen4TextConfig& config,
                                  const moe::Qwen4MoeRankWeights& weights) noexcept;

bool qwen4_flashnext_megakernel_capable(const Qwen4TextConfig& config,
                                        const moe::Qwen4MoeRankWeights& weights) noexcept;

}  // namespace qwen4
}  // namespace shelf
