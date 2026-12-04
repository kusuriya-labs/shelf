#pragma once

#include <shelf/core/status.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/common/qwen_backbone/ple/geometry.h>

#include <cstddef>

namespace shelf {
namespace qwen4 {

Result<qwen_backbone::PleGeometry> make_qwen4_ple_geometry(
    const Qwen4TextConfig& config, std::size_t ple_layer_index = 0);

}  // namespace qwen4
}  // namespace shelf
