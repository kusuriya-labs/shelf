#pragma once

#include <shelf/runtime/graph/primitive_graph.h>
#include <shelf/runtime/graph/primitive_node.h>
#include <shelf/runtime/program/program.h>
#include <shelf/weights/matrix_weight.h>

#include <string>
#include <vector>

namespace shelf {
namespace models {

namespace RT = ::shelf::runtime;

struct LoraLoweringBinding {
    uint32_t lora_a_weight = RT::kNoWeight;
    uint32_t lora_b_weight = RT::kNoWeight;
    uint32_t gate_parameter = RT::kNoParameter;
    float scale = 1.0f;
    uint32_t rank = 0;
    bool bf16_intermediates = false;

    bool active() const noexcept {
        return lora_a_weight != RT::kNoWeight && lora_b_weight != RT::kNoWeight && rank != 0u;
    }
};

struct Emitter {
    RT::PrimitiveGraph& pg;

    RT::ValueId value(uint32_t features,
                      RT::ValueDType dtype = RT::ValueDType::BF16,
                      RT::ValueRowDomain rows = RT::ValueRowDomain::TOKEN_ROWS) {
        return pg.alloc_value(features, dtype, rows);
    }

    void emit(const RT::PrimitiveNode& node, std::vector<RT::ValueId> ins,
              std::vector<RT::ValueId> outs,
              std::vector<RT::StateId> state_ins = {},
              std::vector<RT::StateId> state_outs = {},
              std::vector<RT::ValueId> keep_alive = {}) {
        auto& gn = pg.add_node(node);
        gn.inputs = std::move(ins);
        gn.outputs = std::move(outs);
        gn.state_inputs = std::move(state_ins);
        gn.state_outputs = std::move(state_outs);
        gn.keep_alive = std::move(keep_alive);
    }

    RT::ValueId linear(const ::shelf::weights::MatrixWeight& w,
                       uint32_t weight_index, RT::ValueId x,
                       RT::ValueDType out_dtype = RT::ValueDType::BF16) {
        RT::LinearNode n;
        n.shape = RT::MatrixwiseShapeKey{w.rows, w.cols};
        n.weight_index = weight_index;
        n.out_dtype = out_dtype;
        RT::ValueId y = value(w.rows, out_dtype, pg.value_row_domain(x));
        emit(RT::PrimitiveNode{n}, {x}, {y});
        return y;
    }

    RT::ValueId linear_with_lora(const ::shelf::weights::MatrixWeight& w,
                                 uint32_t weight_index,
                                 RT::ValueId x,
                                 const LoraLoweringBinding& lora,
                                 const std::string& debug_name,
                                 RT::ValueDType out_dtype = RT::ValueDType::BF16,
                                 bool tp_combine = false) {
        const RT::ValueId base_out = linear(w, weight_index, x, out_dtype);
        pg.nodes.back().debug_name = debug_name;
        if (!lora.active()) {
            if (tp_combine) pg.nodes.back().tp_combine = 1;
            return base_out;
        }
        RT::LoopedLoraAddNode ln;
        ln.output_shape = RT::RowwiseShapeKey{w.rows};
        ln.input_shape = RT::RowwiseShapeKey{w.cols};
        ln.lora_a_weight_index = lora.lora_a_weight;
        ln.lora_b_weight_index = lora.lora_b_weight;
        ln.gate_parameter_index = lora.gate_parameter;
        ln.scale = lora.scale;
        ln.rank = lora.rank;
        ln.bf16_intermediates = lora.bf16_intermediates;
        const RT::ValueId final_out = value(w.rows, out_dtype, pg.value_row_domain(x));
        emit(RT::PrimitiveNode{ln}, {base_out, x}, {final_out});
        pg.nodes.back().debug_name = debug_name + "_lora";
        if (tp_combine) pg.nodes.back().tp_combine = 1;
        return final_out;
    }

    RT::ValueId unary(const RT::PrimitiveNode& node, RT::ValueId x,
                      uint32_t out_features,
                      RT::ValueDType dtype = RT::ValueDType::BF16) {
        RT::ValueId y = value(out_features, dtype);
        emit(node, {x}, {y});
        return y;
    }
};

}  // namespace models
}  // namespace shelf
