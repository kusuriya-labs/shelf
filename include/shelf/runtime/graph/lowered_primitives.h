#pragma once

#include <shelf/runtime/graph/primitive_graph.h>
#include <shelf/runtime/program/program.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace shelf {
namespace runtime {

struct LoweredPrimitives {
    ::shelf::runtime::PrimitiveGraph graph;
    std::vector<::shelf::runtime::WeightSlot> weights;
    std::vector<::shelf::runtime::StaticParameterSlot> parameters;
    std::vector<std::pair<std::uint32_t, ::shelf::runtime::ValueId>> layer_input_values;
    std::vector<std::pair<std::uint32_t, ::shelf::runtime::ValueId>> layer_output_values;
    std::vector<std::pair<std::string, ::shelf::runtime::ValueId>> trace_values;
};

}  // namespace runtime
}  // namespace shelf
