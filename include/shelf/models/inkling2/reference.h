#pragma once

#include <shelf/core/status.h>

#include <array>
#include <span>
#include <vector>

namespace shelf::inkling2::reference {

using Row = std::vector<float>;
using Stack = std::vector<Row>;

Result<Row> attn_res(const Stack& sources, std::span<const float> raw_query,
                     bool normalize_values, float eps = 1e-6f);

struct Controller {
    std::span<const float> down, gain, forget, norm;
};

using Streams = std::array<Row, 4>;
Result<Streams> cross_pass_messages(const Stack& bank, const std::array<Row, 2>& attn_mlp,
                                    const std::array<Row, 2>& kv);
Result<Streams> blend(const Streams& dest, const Streams& message,
                      const std::array<Controller, 4>& weights, float norm_eps);

Result<Stack> restart_core(Stack& current, const Stack& prelude);

}
