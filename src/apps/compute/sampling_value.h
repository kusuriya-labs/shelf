#pragma once

#include <limits>

namespace shelf::app {

inline bool narrow_sampling_value(double value, double upper_bound, float& out) {
    if (!(value >= 0.0 && value <= upper_bound)) return false;
    out = static_cast<float>(value);
    return value == 0.0 || out > 0.0f;
}

inline constexpr double max_sampling_temperature = std::numeric_limits<float>::max();

}
