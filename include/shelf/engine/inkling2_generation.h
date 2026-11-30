#pragma once

#include <shelf/core/status.h>

#include <span>
#include <vector>

namespace shelf::engine {

Result<std::vector<std::uint32_t>> generate_inkling2(
    const std::string& dir, std::span<const std::int32_t> input, std::size_t count,
    std::size_t arena_bytes);

}
