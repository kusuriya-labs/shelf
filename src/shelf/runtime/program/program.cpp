#include <shelf/runtime/program/program.h>
#include <shelf/runtime/program/program_pass.h>
#include <shelf/runtime/program/activation_workspace_layout.h>
#include <shelf/runtime/program/int8_activation_workspace.h>
#include <shelf/runtime/program/moe_plan_scratch.h>
#include <shelf/runtime/program/linear_quant_contract.h>
#include <shelf/runtime/program/qsa_mask_policy.h>
#include <shelf/core/memory/alignment.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <limits>
#include <unordered_map>

namespace shelf::runtime {

namespace {

Status validate_workspace_layout(const WorkspaceLayout& layout) {
    for (const auto& range : layout.ranges) {
        if (range.first_command > range.last_command) {
            return Status::invalid_argument(
                "workspace range lifetime is inverted", __FILE__, __LINE__);
        }
        if (range.offset > std::numeric_limits<std::size_t>::max() - range.bytes) {
            return Status::overflow("workspace range overflows", __FILE__, __LINE__);
        }
        if (range.offset + range.bytes > layout.total_bytes) {
            return Status::insufficient_memory("workspace range exceeds workspace", __FILE__, __LINE__);
        }
    }
    for (std::size_t i = 0; i < layout.ranges.size(); ++i) {
        const auto left_end = layout.ranges[i].offset + layout.ranges[i].bytes;
        for (std::size_t j = i + 1; j < layout.ranges.size(); ++j) {
            const auto right_end = layout.ranges[j].offset + layout.ranges[j].bytes;
            const bool memory_overlap =
                layout.ranges[i].offset < right_end && layout.ranges[j].offset < left_end;
            if (!memory_overlap) continue;
            const uint32_t live_first =
                std::max(layout.ranges[i].first_command, layout.ranges[j].first_command);
            const uint32_t live_last =
                std::min(layout.ranges[i].last_command, layout.ranges[j].last_command);
            if (live_first <= live_last) {
                return Status::invalid_argument(
                    "workspace ranges overlap with overlapping lifetime", __FILE__, __LINE__);
            }
        }
    }
    return Status::make_ok();
}

}

Status WorkspaceLayout::validate() const {
    return validate_workspace_layout(*this);
}

namespace {

constexpr uint64_t kWorkspaceAlignment = 256;

Status fail(const char* msg) {
    return Status::invalid_argument(msg, __FILE__, __LINE__);
}

struct ValueLifetime {
    uint32_t first_command = 0;
    uint32_t last_command = 0;
    bool defined = false;
};

struct ActivationWorkspace {
    uint32_t input_value = 0;
    uint32_t k = 0;
    uint32_t k_padded = 0;
    uint32_t max_rows = 0;
    uint64_t total_bytes = 0;
    uint32_t first_command = 0;
    uint32_t last_command = 0;
    uint32_t range_slot = kNoWorkspace;
    quantization::ActivationQuantSpec activation{};
    KernelId activation_kernel = KernelId::ACTIVATION_QUANTIZE_FP8_FINEGRAINED;
    std::vector<uint32_t> binding_refs;
};

struct Ctx {
    const PrimitiveGraph* graph = nullptr;
    WeightTableView weights;
    Program* plan = nullptr;
    ProgramBuildOptions options;
    uint32_t current_source_node = 0;
    struct MoeScratchUse {
        bool present = false;
        uint32_t tokens = 0;
        uint32_t experts = 0;
        uint32_t top_k = 0;
        uint64_t bytes = 0;
        std::vector<uint32_t> binding_refs;
    };

    std::unordered_map<uint32_t, uint32_t> external_indices;
    std::map<uint32_t, ValueLifetime> lifetimes;
    std::map<uint64_t, uint32_t> activation_ws_by_input;
    std::vector<ActivationWorkspace> activation_workspaces;
    MoeScratchUse moe_scratch;

    const ValueBinding* find(ValueId v) const {
        for (const auto& b : plan->values) {
            if (b.logical_value.id == v.id) return &b;
        }
        return nullptr;
    }

    uint32_t token_rows() const {
        const uint32_t limit = row_bucket_limit(plan->row_bucket);
        if (options.max_token_rows != 0) return std::min(limit, options.max_token_rows);
        return limit;
    }

    uint32_t rows_for(ValueRowDomain domain) const {
        if (domain == ValueRowDomain::OUTPUT_ROWS) {
            const uint32_t limit = row_bucket_limit(plan->row_bucket);
            return options.max_output_rows != 0 ? options.max_output_rows : limit;
        }
        if (domain == ValueRowDomain::GROUPED_ROWS) {
            return grouped_row_capacity(token_rows(), graph->grouped_row_shape);
        }
        return token_rows();
    }

    bool open_moe_scratch() {
        if (moe_scratch.present) return true;
        const uint32_t tokens = token_rows();
        const GroupedRowShape shape = graph->grouped_row_shape;
        const MoePlanScratch plan = MoePlanScratch::make(tokens, shape.experts, shape.top_k);
        if (!plan.valid()) return false;
        moe_scratch.present = true;
        moe_scratch.tokens = tokens;
        moe_scratch.experts = shape.experts;
        moe_scratch.top_k = shape.top_k;
        moe_scratch.bytes = plan.bytes();
        return true;
    }

    void attach_moe_scratch(DispatchBinding& b, uint32_t index) {
        b.scratch_tokens = moe_scratch.tokens;
        b.scratch_experts = moe_scratch.experts;
        b.scratch_top_k = moe_scratch.top_k;
        moe_scratch.binding_refs.push_back(index);
    }

    // Marks the binding that is about to be pushed as a user of the plan scratch. The scratch
    // keeps its workspace offset for the whole program, so no use span is tracked here.
    void use_moe_scratch(DispatchBinding& b) {
        attach_moe_scratch(b, static_cast<uint32_t>(plan->dispatches.size()));
    }

    // A dispatch that touches group-row values is sized by the plan even when it reads none
    // of the plan arrays, so it carries the plan geometry too.
    void note_grouped_row_dispatches(size_t first_new_dispatch) {
        if (!moe_scratch.present) return;
        for (size_t i = first_new_dispatch; i < plan->dispatches.size(); ++i) {
            auto& b = plan->dispatches[i];
            if (b.scratch_slot != kNoWorkspace) continue;
            bool grouped = false;
            for (uint32_t s = 0; s < b.input_count; ++s) {
                if (graph->value_row_domain(ValueId{b.input_slots[s]}) ==
                    ValueRowDomain::GROUPED_ROWS)
                    grouped = true;
            }
            for (uint32_t s = 0; s < b.output_count; ++s) {
                if (graph->value_row_domain(ValueId{b.output_slots[s]}) ==
                    ValueRowDomain::GROUPED_ROWS)
                    grouped = true;
            }
            if (grouped) attach_moe_scratch(b, static_cast<uint32_t>(i));
        }
    }

    void note_use(ValueId v, uint32_t dispatch_index) {
        auto& lt = lifetimes[v.id];
        if (!lt.defined) {
            lt.defined = true;
            lt.first_command = dispatch_index;
            lt.last_command = dispatch_index;
        } else if (dispatch_index > lt.last_command) {
            lt.last_command = dispatch_index;
        }
    }

    void note_def(ValueId v, uint32_t dispatch_index) {
        auto& lt = lifetimes[v.id];
        lt.defined = true;
        lt.first_command = dispatch_index;
        if (dispatch_index > lt.last_command) lt.last_command = dispatch_index;
    }

    ValueBinding make_binding(ValueId v, ValueStorage storage,
                                       uint32_t slot, uint32_t row_stride) const {
        const auto* spec = graph->value_spec(v);
        PrimitiveValueSpec fallback{};
        const PrimitiveValueSpec& sp = spec != nullptr ? *spec : fallback;
        const uint32_t rows = rows_for(sp.row_domain);
        ValueBinding b{};
        b.logical_value = v;
        b.storage = storage;
        b.dtype = sp.dtype;
        b.row_domain = sp.row_domain;
        b.slot = slot;
        b.feature_count = sp.features;
        if (row_stride != 0) {
            b.row_stride = row_stride;
        } else if (storage == ValueStorage::WORKSPACE) {
            b.row_stride = ::shelf::gpu::aligned_row_stride(sp.features, value_dtype_bytes(sp.dtype));
        } else {
            b.row_stride = sp.features;
        }
        b.offset = 0;
        b.bytes = static_cast<uint64_t>(rows) * b.row_stride * value_dtype_bytes(sp.dtype);
        return b;
    }

    Status require_input(ValueId v) {
        if (find(v) != nullptr) return Status::make_ok();
        bool external = false;
        uint32_t ext_slot = 0;
        for (uint32_t i = 0; i < graph->external_inputs.size(); ++i) {
            if (graph->external_inputs[i].id == v.id) {
                external = true;
                ext_slot = i;
            }
        }
        if (!external) {
            ValueId base_source{v.id};
            for (const auto& vw : graph->views) {
                if (vw.value.id == v.id) {
                    base_source = vw.base;
                    break;
                }
            }
            if (find(base_source) != nullptr) return Status::make_ok();
            return fail("input value has no producer or external source");
        }
        external_indices[v.id] = ext_slot;
        plan->values.push_back(make_binding(v, ValueStorage::EXTERNAL_INPUT, ext_slot, 0));
        return Status::make_ok();
    }

    Status produce(ValueId v) {
        if (find(v) != nullptr) return fail("value physically bound twice");
        plan->values.push_back(make_binding(v, ValueStorage::WORKSPACE, 0, 0));
        note_def(v, static_cast<uint32_t>(plan->dispatches.size()));
        return Status::make_ok();
    }

    void push(const DispatchBinding& base) {
        plan->dispatches.push_back(base);
        plan->dispatch_source_node.push_back(current_source_node);
    }
};

DispatchBinding base_binding(KernelId id) {
    DispatchBinding b{};
    b.kernel_id = id;
    return b;
}

bool qsa_mask_can_cap_for_bucket(const PrimitiveGraph& graph,
                                 const QsaSelectNode& select,
                                 ValueId mask,
                                 uint32_t token_rows) {
    if (token_rows <= kQsaFullBitmaskMaxRows) return false;
    if (select.n_heads != kQsaSelectTiledHeads ||
        select.head_dim != kQsaSelectHeadDim ||
        select.compress_ratio != kQsaSparseBlockTokens ||
        select.top_k == 0u || select.top_k > kQsaSelectMaxTopK) {
        return false;
    }
    if (!qsa_dense_workspace_fits(token_rows, select.top_k)) return false;
    for (const auto& ext : graph.external_inputs) {
        if (ext.id == mask.id) return false;
    }
    for (const auto& ext : graph.external_outputs) {
        if (ext.id == mask.id) return false;
    }
    for (const auto& vw : graph.views) {
        if (vw.value.id == mask.id || vw.base.id == mask.id) return false;
    }
    bool has_consumer = false;
    bool current_select = false;
    for (const auto& node : graph.nodes) {
        if (std::holds_alternative<QsaSelectNode>(node.node)) {
            current_select = node.outputs.size() == 1u && node.outputs[0].id == mask.id;
        }
        bool uses_mask = false;
        for (const auto& in : node.inputs) {
            if (in.id == mask.id) {
                uses_mask = true;
                break;
            }
        }
        if (!uses_mask) continue;
        if (!current_select) return false;
        has_consumer = true;
        if (!std::holds_alternative<PagedAttentionNode>(node.node)) return false;
        const auto& pa = std::get<PagedAttentionNode>(node.node);
        if (!pa.has_block_mask || pa.block_size != kQsaSparseBlockTokens ||
            pa.attention.head_dim != kQsaSparseHeadDim ||
            !qsa_sparse_q_per_kv_supported(pa.attention.query_heads, pa.attention.kv_heads)) {
            return false;
        }
        if (node.inputs.size() != 2u || node.inputs[1].id != mask.id ||
            node.outputs.size() != 1u ||
            graph.value_dtype(node.outputs[0]) != ValueDType::F32) {
            return false;
        }
    }
    return has_consumer;
}

uint32_t register_state(Ctx& c, StateId sid, PrimitiveStateKind kind, uint32_t state_index) {
    for (const auto& s : c.plan->states) {
        if (s.state.id == sid.id) return s.slot;
    }
    StateBinding sb;
    sb.state = sid;
    sb.kind = kind;
    sb.state_index = state_index;
    sb.slot = static_cast<uint32_t>(c.plan->states.size());
    c.plan->states.push_back(sb);
    return sb.slot;
}

template <typename T>
const T& node_as(const PrimitiveGraphNode& n) {
    return std::get<T>(n.node);
}

Status emit_node(Ctx& c, const PrimitiveGraphNode& node) {
    using namespace shelf::runtime;
    auto kind = primitive_kind_of(node.node);
    for (auto in : node.inputs) {
        auto st = c.require_input(in);
        if (!st.ok()) return st;
    }
    switch (kind) {
        case PrimitiveKind::EMBEDDING_LOOKUP: {
            const auto& n = node_as<EmbeddingLookupNode>(node);
            if (n.weight_index >= c.weights.count) return fail("embedding weight index exceeds view");
            DispatchBinding b = base_binding(KernelId::EMBEDDING_LOOKUP);
            b.weight_index = n.weight_index;
            b.input_slots[0] = node.inputs[0].id;
            b.input_count = 1;
            auto po = c.produce(node.outputs[0]);
            if (!po.ok()) return po;
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::LINEAR: {
            const auto& n = node_as<LinearNode>(node);
            if (n.weight_index >= c.weights.count) return fail("linear weight index exceeds view");
            auto w = c.weights.at(n.weight_index);
            if (node.outputs.empty()) return fail("linear node has no output value");
            {
                const auto* out_spec = c.graph->value_spec(node.outputs[0]);
                const uint64_t declared_out_features =
                    out_spec != nullptr ? static_cast<uint64_t>(out_spec->features) : 0u;
                const uint64_t expected_out_features =
                    w.output_col_total != 0u ? static_cast<uint64_t>(w.output_col_total)
                                            : static_cast<uint64_t>(w.rows);
                if (declared_out_features != expected_out_features) {
                    return fail(
                        "linear output features do not match the weight column width");
                }
                if (w.output_col_total != 0u &&
                    static_cast<uint64_t>(w.output_col_offset) + w.rows >
                        static_cast<uint64_t>(w.output_col_total)) {
                    return fail("linear column offset exceeds the weight column width");
                }
            }
            const Result<ResolvedLinearQuantContract> resolved =
                resolve_linear_quant_contract(w.format, w.compute);
            if (!resolved.ok()) return resolved.status();
            const ResolvedLinearQuantContract& contract = resolved.value();
            if (w.format == quantization::WeightFormat::Bf16) {
                uint64_t expected_bf16_bytes =
                    static_cast<uint64_t>(w.rows) * static_cast<uint64_t>(w.cols) * value_dtype_bytes(ValueDType::BF16);
                if (w.payload.bf16.bytes != 0 && w.payload.bf16.bytes != expected_bf16_bytes) {
                    return Status::unsupported(
                        "non bf16 linear weights are outside baseline physical coverage",
                        __FILE__, __LINE__);
                }
            }
            const KernelId variant = contract.linear_kernel;
            const bool need_act_ws = contract.requires_activation_quant;
            const uint64_t act_ws_key = static_cast<uint64_t>(node.inputs[0].id);
            const uint32_t cmd_idx = static_cast<uint32_t>(c.plan->dispatches.size());
            DispatchBinding b = base_binding(variant);
            b.weight_index = n.weight_index;
            b.compute_spec = static_cast<uint32_t>(
                quantization::resolve_compute_policy(w.format, w.compute));
            b.flags = c.graph->value_dtype(node.outputs[0]) == ValueDType::F32 ? 1u : 0u;
            if (need_act_ws) {
                const uint32_t kdim = w.cols;
                const uint32_t kp =
                    activation_k_padded_for(contract.activation_k_alignment, kdim);
                auto it = c.activation_ws_by_input.find(act_ws_key);
                if (it == c.activation_ws_by_input.end()) {
                    const uint32_t ws_idx =
                        static_cast<uint32_t>(c.activation_workspaces.size());
                    ActivationWorkspace aw{};
                    aw.input_value = node.inputs[0].id;
                    aw.k = kdim;
                    aw.k_padded = kp;
                    const auto* in_spec = c.graph->value_spec(node.inputs[0]);
                    aw.max_rows = c.rows_for(
                        in_spec != nullptr ? in_spec->row_domain : ValueRowDomain::TOKEN_ROWS);
                    if (aw.max_rows == 0) return fail("activation workspace has no rows");
                    Int8ActivationWorkspaceLayout a8l;
                    const Status layout_status =
                        contract.activation_kernel ==
                                KernelId::ACTIVATION_QUANTIZE_FP8_PERTOKEN
                            ? (aw.max_rows == 0
                                   ? Status::invalid_argument(
                                         "activation workspace has no rows", __FILE__,
                                         __LINE__)
                                   : Status::make_ok())
                            : make_activation_workspace_layout(
                                  contract.activation, kp, aw.max_rows, a8l);
                    if (!layout_status.ok()) return layout_status;
                    if (contract.activation_kernel ==
                        KernelId::ACTIVATION_QUANTIZE_FP8_PERTOKEN)
                        a8l = Int8ActivationWorkspaceLayout::make(kp, aw.max_rows);
                    aw.activation = contract.activation;
                    aw.activation_kernel = contract.activation_kernel;
                    aw.total_bytes = a8l.total_bytes;
                    uint32_t first_command = cmd_idx;
                    if (cmd_idx >= 1u) {
                        const auto& prev = c.plan->dispatches[cmd_idx - 1u];
                        if (prev.kernel_id == KernelId::RMS_NORM &&
                            prev.output_count == 1u && prev.input_count >= 1u &&
                            prev.output_slots[0] == node.inputs[0].id) {
                            first_command = cmd_idx - 1u;
                            if (cmd_idx >= 2u) {
                                const auto& prev2 = c.plan->dispatches[cmd_idx - 2u];
                                if (prev2.kernel_id == KernelId::RESIDUAL_ADD &&
                                    prev2.output_count == 1u &&
                                    prev2.output_slots[0] == prev.input_slots[0])
                                    first_command = cmd_idx - 2u;
                            }
                        } else if ((prev.kernel_id == KernelId::SWIGLU ||
                                    (prev.kernel_id == KernelId::SILU &&
                                     contract.activation_kernel == KernelId::ACTIVATION_QUANTIZE_FP8_FINEGRAINED)) &&
                                   prev.output_count == 1u &&
                                   prev.output_slots[0] == node.inputs[0].id) {
                            first_command = cmd_idx - 1u;
                        }
                    }
                    aw.first_command = first_command;
                    aw.last_command = cmd_idx;
                    c.activation_workspaces.push_back(aw);
                    c.activation_ws_by_input[act_ws_key] = ws_idx;
                    DispatchBinding qb = base_binding(contract.activation_kernel);
                    qb.group_size = 32;
                    qb.activation_kp = kp;
                    qb.activation_max_rows = aw.max_rows;
                    qb.activation_code_stride = a8l.code_row_stride_bytes;
                    qb.activation_scale_stride = a8l.scale_row_stride_bytes;
                    qb.input_slots[0] = node.inputs[0].id;
                    qb.input_count = 1;
                    c.push(qb);
                    c.activation_workspaces[ws_idx].binding_refs.push_back(
                        static_cast<uint32_t>(c.plan->dispatches.size()) - 1u);
                    c.activation_workspaces[ws_idx].last_command =
                        static_cast<uint32_t>(c.plan->dispatches.size()) - 1u;
                } else {
                    auto& aw = c.activation_workspaces[it->second];
                    if (aw.k != kdim || aw.k_padded != kp)
                        return fail("activation workspace K mismatch for shared input");
                    if (!activation_quant_matches(aw.activation, contract.activation))
                        return fail(
                            "activation workspace quant spec mismatch for shared input");
                    if (aw.activation_kernel != contract.activation_kernel)
                        return fail(
                            "activation workspace plane form mismatch for shared input");
                    aw.last_command = static_cast<uint32_t>(c.plan->dispatches.size());
                }
                auto& aw = c.activation_workspaces[c.activation_ws_by_input[act_ws_key]];
                b.activation_kp = aw.k_padded;
                b.activation_max_rows = aw.max_rows;
                {
                    Int8ActivationWorkspaceLayout a8l;
                    const Status layout_status =
                        aw.activation_kernel ==
                                KernelId::ACTIVATION_QUANTIZE_FP8_PERTOKEN
                            ? Status::make_ok()
                            : make_activation_workspace_layout(
                                  aw.activation, aw.k_padded, aw.max_rows, a8l);
                    if (!layout_status.ok()) return layout_status;
                    if (aw.activation_kernel ==
                        KernelId::ACTIVATION_QUANTIZE_FP8_PERTOKEN)
                        a8l = Int8ActivationWorkspaceLayout::make(aw.k_padded,
                                                                  aw.max_rows);
                    b.activation_code_stride = a8l.code_row_stride_bytes;
                    b.activation_scale_stride = a8l.scale_row_stride_bytes;
                }
                b.input_count = 0;
            } else {
                b.input_slots[0] = node.inputs[0].id;
                b.input_count = 1;
            }
            auto po = c.produce(node.outputs[0]);
            if (!po.ok()) return po;
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            const uint32_t binding_idx = static_cast<uint32_t>(c.plan->dispatches.size());
            c.push(b);
            if (need_act_ws) {
                auto& aw = c.activation_workspaces[c.activation_ws_by_input[act_ws_key]];
                aw.binding_refs.push_back(binding_idx);
                aw.last_command = static_cast<uint32_t>(c.plan->dispatches.size()) - 1u;
            }
            return Status::make_ok();
        }
        case PrimitiveKind::RMS_NORM: {
            const auto& n = node_as<RmsNormNode>(node);
            DispatchBinding b = base_binding(KernelId::RMS_NORM);
            b.scalar_a = n.eps;
            b.scalar_b = n.weight_offset;
            b.group_size = n.group_size;
            b.parameter_index0 = n.parameter_index;
            b.flags = static_cast<uint32_t>(n.weight_mode);
            b.input_slots[0] = node.inputs[0].id;
            b.input_count = 1;
            auto po = c.produce(node.outputs[0]);
            if (!po.ok()) return po;
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::RESIDUAL_ADD: {
            DispatchBinding b = base_binding(KernelId::RESIDUAL_ADD);
            for (uint32_t i = 0; i < node.inputs.size() && i < kMaxIoSlots; ++i)
                b.input_slots[i] = node.inputs[i].id;
            b.input_count = static_cast<uint32_t>(node.inputs.size());
            auto po = c.produce(node.outputs[0]);
            if (!po.ok()) return po;
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::SPLIT: {
            const auto& sn = node_as<SplitNode>(node);
            DispatchBinding b = base_binding(KernelId::SPLIT);
            b.flags = static_cast<uint32_t>(sn.layout);
            b.group_size = sn.head_dim;
            b.input_slots[0] = node.inputs[0].id;
            b.input_count = 1;
            auto p0 = c.produce(node.outputs[0]);
            if (!p0.ok()) return p0;
            auto p1 = c.produce(node.outputs[1]);
            if (!p1.ok()) return p1;
            b.output_slots[0] = node.outputs[0].id;
            b.output_slots[1] = node.outputs[1].id;
            b.output_count = 2;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::SILU:
        case PrimitiveKind::SIGMOID:
        case PrimitiveKind::L2_NORMALIZE:
        case PrimitiveKind::ROPE:
        case PrimitiveKind::SCALE: {
            KernelId kid = KernelId::SILU;
            float sa = 1.0f;
            float sb = 0.0f;
            uint32_t rot = 0;
            uint32_t group = 0;
            if (kind == PrimitiveKind::SIGMOID) kid = KernelId::SIGMOID;
            else if (kind == PrimitiveKind::SILU) {
                sa = node_as<SiLUNode>(node).scale;
            } else if (kind == PrimitiveKind::L2_NORMALIZE) {
                kid = KernelId::L2_NORMALIZE;
                sa = node_as<L2NormalizeNode>(node).eps;
                group = node_as<L2NormalizeNode>(node).group_size;
            } else if (kind == PrimitiveKind::ROPE) {
                kid = KernelId::ROPE;
                rot = node_as<RoPENode>(node).rotary_dim;
                sb = node_as<RoPENode>(node).theta;
                group = node_as<RoPENode>(node).head_dim;
                sa = node_as<RoPENode>(node).attention_factor;
            } else if (kind == PrimitiveKind::SCALE) {
                kid = KernelId::SCALE;
                sa = node_as<ScaleNode>(node).scale;
            }
            DispatchBinding b = base_binding(kid);
            b.scalar_a = sa;
            b.scalar_b = sb;
            b.rotary_dim = rot;
            b.group_size = group;
            if (kind == PrimitiveKind::ROPE) {
                b.rope_table_index = node_as<RoPENode>(node).frequency_table_index;
                b.flags = node_as<RoPENode>(node).bf16_intermediates ? 1u : 0u;
            }
            b.input_slots[0] = node.inputs[0].id;
            b.input_count = 1;
            auto po = c.produce(node.outputs[0]);
            if (!po.ok()) return po;
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::MUL:
        case PrimitiveKind::SWIGLU: {
            DispatchBinding b = base_binding(kind == PrimitiveKind::MUL ? KernelId::MUL
                                                                          : KernelId::SWIGLU);
            if (kind == PrimitiveKind::SWIGLU)
                b.flags = node_as<SwiGluNode>(node).bf16_intermediate ? 1u : 0u;
            b.input_slots[0] = node.inputs[0].id;
            b.input_slots[1] = node.inputs[1].id;
            b.input_count = 2;
            auto po = c.produce(node.outputs[0]);
            if (!po.ok()) return po;
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::CONCAT: {
            const auto& cn = node_as<ConcatNode>(node);
            DispatchBinding b = base_binding(KernelId::CONCAT);
            b.group_size = static_cast<uint32_t>(cn.input_shape_a.features);
            b.input_slots[0] = node.inputs[0].id;
            b.input_slots[1] = node.inputs[1].id;
            b.input_count = 2;
            auto po = c.produce(node.outputs[0]);
            if (!po.ok()) return po;
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::HYPER_MIX: {
            const auto& hn = node_as<HyperMixNode>(node);
            DispatchBinding b = base_binding(KernelId::HYPER_MIX);
            b.group_size = hn.hc;
            b.flags = hn.hidden;
            b.compute_spec = hn.sigmoid_gate ? 1u : 0u;
            b.input_slots[0] = node.inputs[0].id;
            b.input_slots[1] = node.inputs[1].id;
            b.input_count = 2;
            auto po = c.produce(node.outputs[0]);
            if (!po.ok()) return po;
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::HYPER_INJECT: {
            const auto& n = node_as<HyperInjectNode>(node);
            DispatchBinding b = base_binding(KernelId::HYPER_INJECT);
            b.group_size = static_cast<uint32_t>(n.shape.features);
            b.scalar_a = n.scale;
            b.input_slots[0] = node.inputs[0].id;
            b.input_count = 1;
            auto po = c.produce(node.outputs[0]);
            if (!po.ok()) return po;
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::MEAN_STREAMS: {
            const auto& n = node_as<MeanStreamsNode>(node);
            DispatchBinding b = base_binding(KernelId::MEAN_STREAMS);
            b.group_size = n.hc;
            b.flags = n.hidden;
            b.input_slots[0] = node.inputs[0].id;
            b.input_count = 1;
            auto po = c.produce(node.outputs[0]);
            if (!po.ok()) return po;
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::LOOPED_WORKSPACE_ENTRY: {
            const auto& n = node_as<LoopedWorkspaceEntryNode>(node);
            if (n.entry_a_weight_index >= c.weights.count ||
                n.entry_b_weight_index >= c.weights.count) {
                return fail("looped workspace entry weight index exceeds view");
            }
            DispatchBinding b = base_binding(KernelId::LOOPED_WORKSPACE_ENTRY);
            b.weight_index = n.entry_a_weight_index;
            b.host_weight_index = n.entry_b_weight_index;
            b.parameter_index0 = n.norm_pair_parameter_index;
            b.parameter_index1 = n.gate_pair_parameter_index;
            b.group_size = n.rank;
            b.rotary_dim = n.hc_count;
            b.flags = n.s_hat_mode;
            b.scalar_a = n.eps;
            b.input_slots[0] = node.inputs[0].id;
            b.input_slots[1] = node.inputs[1].id;
            b.input_count = 2;
            auto po = c.produce(node.outputs[0]);
            if (!po.ok()) return po;
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::LOOPED_CROSS_PASS_MIXER: {
            const auto& n = node_as<LoopedCrossPassMixerNode>(node);
            if (n.mix_a_weight_index >= c.weights.count ||
                n.mix_b_weight_index >= c.weights.count) {
                return fail("looped cross pass mixer weight index exceeds view");
            }
            DispatchBinding b = base_binding(KernelId::LOOPED_CROSS_PASS_MIXER);
            b.weight_index = n.mix_a_weight_index;
            b.host_weight_index = n.mix_b_weight_index;
            b.parameter_index0 = n.norm_parameter_index;
            b.parameter_index1 = n.gate_pair_parameter_index;
            b.group_size = n.rank;
            b.rotary_dim = n.hc_count;
            b.scalar_a = n.eps;
            b.input_slots[0] = node.inputs[0].id;
            b.input_slots[1] = node.inputs[1].id;
            b.input_count = 2;
            auto po = c.produce(node.outputs[0]);
            if (!po.ok()) return po;
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::LOOPED_LORA_ADD: {
            const auto& n = node_as<LoopedLoraAddNode>(node);
            if (n.lora_a_weight_index >= c.weights.count ||
                n.lora_b_weight_index >= c.weights.count) {
                return fail("looped lora weight index exceeds view");
            }
            DispatchBinding b = base_binding(KernelId::LOOPED_LORA_ADD);
            b.weight_index = n.lora_a_weight_index;
            b.host_weight_index = n.lora_b_weight_index;
            b.parameter_index0 = n.gate_parameter_index;
            b.scalar_a = n.scale;
            b.flags = n.bf16_intermediates;
            b.group_size = n.rank;
            b.input_slots[0] = node.inputs[0].id;
            b.input_slots[1] = node.inputs[1].id;
            b.input_count = 2;
            auto po = c.produce(node.outputs[0]);
            if (!po.ok()) return po;
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::LOOPED_CD_HIDDEN: {
            const auto& n = node_as<LoopedCdHiddenNode>(node);
            DispatchBinding b = base_binding(KernelId::LOOPED_CD_HIDDEN);
            b.scalar_a = n.alpha;
            b.scalar_b = n.epsilon_inside_rms ? 1.0e-6f : 0.0f;
            b.flags = n.gate_mode;
            b.group_size = static_cast<uint32_t>(n.think_start_id);
            b.rotary_dim = static_cast<uint32_t>(n.think_end_id);
            b.input_slots[0] = node.inputs[0].id;
            b.input_slots[1] = node.inputs[1].id;
            b.input_count = 2;
            auto po = c.produce(node.outputs[0]);
            if (!po.ok()) return po;
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::HYPER_APPLY: {
            const auto& hn = node_as<HyperApplyNode>(node);
            DispatchBinding b = base_binding(KernelId::HYPER_APPLY);
            b.group_size = hn.hc;
            b.flags = hn.hidden;
            b.cvec_layer = hn.cvec_layer;
            for (uint32_t i = 0; i < 3; ++i) b.input_slots[i] = node.inputs[i].id;
            b.input_count = 3;
            auto po = c.produce(node.outputs[0]);
            if (!po.ok()) return po;
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::REPEAT_STREAMS: {
            const auto& n = node_as<RepeatStreamsNode>(node);
            DispatchBinding b = base_binding(KernelId::REPEAT_STREAMS);
            b.group_size = n.hc;
            b.flags = n.hidden;
            b.input_slots[0] = node.inputs[0].id;
            b.input_count = 1;
            auto po = c.produce(node.outputs[0]);
            if (!po.ok()) return po;
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::PLE_STREAM_DOT: {
            const auto& n = node_as<PleStreamDotNode>(node);
            DispatchBinding b = base_binding(KernelId::PLE_STREAM_DOT);
            b.group_size = n.hc;
            b.flags = n.hidden;
            b.input_slots[0] = node.inputs[0].id;
            b.input_slots[1] = node.inputs[1].id;
            b.input_count = 2;
            auto po = c.produce(node.outputs[0]);
            if (!po.ok()) return po;
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::PLE_GATE: {
            DispatchBinding b = base_binding(KernelId::PLE_GATE);
            b.input_slots[0] = node.inputs[0].id;
            b.input_count = 1;
            auto po = c.produce(node.outputs[0]);
            if (!po.ok()) return po;
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::PLE_BROADCAST_MUL: {
            const auto& n = node_as<PleBroadcastMulNode>(node);
            DispatchBinding b = base_binding(KernelId::PLE_BROADCAST_MUL);
            b.group_size = n.hc;
            b.flags = n.hidden;
            b.input_slots[0] = node.inputs[0].id;
            b.input_slots[1] = node.inputs[1].id;
            b.input_count = 2;
            auto po = c.produce(node.outputs[0]);
            if (!po.ok()) return po;
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::PLE_CONV: {
            const auto& n = node_as<PleConvNode>(node);
            DispatchBinding b = base_binding(KernelId::PLE_CONV);
            b.descriptor_slot =
                register_state(c, node.state_inputs.front(),
                               PrimitiveStateKind::PLE_CONV_STATE, n.state_index) +
                1;
            b.parameter_index0 = n.parameter_index;
            b.flags = static_cast<uint32_t>(n.shape.features);
            b.input_slots[0] = node.inputs[0].id;
            b.input_count = 1;
            auto po = c.produce(node.outputs[0]);
            if (!po.ok()) return po;
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::QSA_KEY_CACHE: {
            const auto& n = node_as<QsaKeyCacheNode>(node);
            DispatchBinding b = base_binding(KernelId::QSA_KEY_CACHE);
            b.descriptor_slot =
                register_state(c, node.state_outputs.front(),
                               PrimitiveStateKind::QSA_KEY_STATE, n.state_index) +
                1;
            b.parameter_index0 = n.parameter_index;
            b.group_size = n.compress_ratio;
            b.rotary_dim = n.rotary_dim;
            b.flags = n.max_blocks;
            b.scalar_a = n.theta;
            b.scalar_b = n.position_scale;
            b.input_slots[0] = node.inputs[0].id;
            b.input_count = 1;
            b.output_count = 0;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::QSA_SELECT: {
            const auto& n = node_as<QsaSelectNode>(node);
            DispatchBinding b = base_binding(KernelId::QSA_SELECT);
            b.descriptor_slot =
                register_state(c, node.state_inputs.front(),
                               PrimitiveStateKind::QSA_KEY_STATE, n.state_index) +
                1;
            b.group_size = n.n_heads;
            b.rotary_dim = n.head_dim;
            b.flags = n.blocks;
            b.compute_spec = n.top_k;
            b.scalar_a = n.scale;
            b.scalar_b = static_cast<float>(n.compress_ratio);
            b.input_slots[0] = node.inputs[0].id;
            b.input_count = 1;
            auto first = c.produce(node.outputs[0]);
            if (!first.ok()) return first;
            if (qsa_mask_can_cap_for_bucket(*c.graph, n, node.outputs[0], c.token_rows())) {
                const uint32_t capped = qsa_workspace_mask_bytes(
                    n.blocks, n.compress_ratio, n.top_k, c.token_rows());
                auto& vb = c.plan->values.back();
                if (capped != 0u && capped < vb.feature_count) {
                    const uint32_t rows = c.rows_for(vb.row_domain);
                    const uint32_t elem_bytes = value_dtype_bytes(vb.dtype);
                    vb.feature_count = capped;
                    vb.row_stride = ::shelf::gpu::aligned_row_stride(capped, elem_bytes);
                    vb.bytes = static_cast<uint64_t>(rows) * vb.row_stride * elem_bytes;
                }
            }
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::QSA_ROPE: {
            const auto& n = node_as<QsaRopeNode>(node);
            DispatchBinding b = base_binding(KernelId::QSA_ROPE);
            b.group_size = n.heads;
            b.rotary_dim = n.rotary_dim;
            b.flags = n.head_dim;
            b.scalar_a = n.theta;
            b.scalar_b = n.position_scale;
            b.input_slots[0] = node.inputs[0].id;
            b.input_count = 1;
            auto po = c.produce(node.outputs[0]);
            if (!po.ok()) return po;
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::KV_APPEND: {
            const auto& n = node_as<KvAppendNode>(node);
            DispatchBinding b = base_binding(KernelId::KV_APPEND);
            b.descriptor_slot =
                register_state(c, node.state_outputs.front(),
                               PrimitiveStateKind::KV_CACHE, n.state_index) +
                1;
            b.group_size = n.attention.head_dim;
            b.input_slots[0] = node.inputs[0].id;
            b.input_slots[1] = node.inputs[1].id;
            b.input_count = 2;
            b.output_count = 0;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::PAGED_ATTENTION: {
            const auto& n = node_as<PagedAttentionNode>(node);
            DispatchBinding b = base_binding(KernelId::PAGED_ATTENTION);
            b.scalar_a = n.scale;
            b.descriptor_slot =
                register_state(c, node.state_inputs.front(), PrimitiveStateKind::KV_CACHE,
                               n.state_index) +
                1;
            b.group_size = n.attention.head_dim;
            b.rotary_dim = n.has_block_mask ? n.block_size : 0u;
            for (uint32_t i = 0; i < node.inputs.size() && i < kMaxIoSlots; ++i)
                b.input_slots[i] = node.inputs[i].id;
            b.input_count = static_cast<uint32_t>(node.inputs.size());
            auto po = c.produce(node.outputs[0]);
            if (!po.ok()) return po;
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::STATEFUL_CAUSAL_CONV1D: {
            const auto& n = node_as<StatefulCausalConv1DNode>(node);
            DispatchBinding b = base_binding(KernelId::STATEFUL_CAUSAL_CONV1D);
            b.descriptor_slot =
                register_state(c, node.state_inputs.front(), PrimitiveStateKind::GDN_CONV_STATE,
                               n.state_index) +
                1;
            b.parameter_index0 = n.parameter_index;
            b.input_slots[0] = node.inputs[0].id;
            b.input_count = 1;
            auto po = c.produce(node.outputs[0]);
            if (!po.ok()) return po;
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::GDN_RECURRENCE: {
            const auto& n = node_as<GdnRecurrenceNode>(node);
            DispatchBinding b = base_binding(KernelId::GDN_RECURRENCE);
            b.descriptor_slot =
                register_state(c, node.state_inputs.front(), PrimitiveStateKind::GDN_RECURRENCE_STATE,
                               n.state_index) +
                1;
            b.parameter_index0 = n.dt_bias_parameter_index;
            b.parameter_index1 = n.a_log_parameter_index;
            for (uint32_t i = 0; i < node.inputs.size() && i < kMaxIoSlots; ++i)
                b.input_slots[i] = node.inputs[i].id;
            b.input_count = static_cast<uint32_t>(node.inputs.size());
            auto po = c.produce(node.outputs[0]);
            if (!po.ok()) return po;
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::OUTPUT_GATHER: {
            DispatchBinding b = base_binding(KernelId::OUTPUT_GATHER);
            b.input_slots[0] = node.inputs[0].id;
            b.input_count = 1;
            auto po = c.produce(node.outputs[0]);
            if (!po.ok()) return po;
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::SAMPLING: {
            const auto& n = node_as<SamplingNode>(node);
            DispatchBinding b = base_binding(KernelId::SAMPLING);
            b.rotary_dim = n.vocab_size;
            b.input_slots[0] = node.inputs[0].id;
            b.input_count = 1;
            auto po = c.produce(node.outputs[0]);
            if (!po.ok()) return po;
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            c.push(b);
            return Status::make_ok();
        }
        case PrimitiveKind::MOE_ROUTER: {
            if (!c.open_moe_scratch()) return fail("moe plan scratch has no capacity");
            const auto& n = node_as<MoeRouterNode>(node);
            DispatchBinding rb = base_binding(KernelId::MOE_ROUTER);
            rb.input_slots[0] = node.inputs[0].id;
            rb.input_count = 1;
            rb.scratch_logit_experts = n.experts;
            rb.scratch_expert_begin = n.expert_begin;
            rb.parameter_index1 = n.route_freq_parameter_index;
            c.use_moe_scratch(rb);
            c.push(rb);
            DispatchBinding sb = base_binding(KernelId::MOE_PLAN_SCAN);
            sb.parameter_index0 = n.slot_map_parameter_index;
            c.use_moe_scratch(sb);
            c.push(sb);
            DispatchBinding tb = base_binding(KernelId::MOE_PLAN_SCATTER);
            c.use_moe_scratch(tb);
            c.push(tb);
            return Status::make_ok();
        }
        case PrimitiveKind::MOE_GROUPED_LINEAR: {
            const auto& n = node_as<MoeGroupedLinearNode>(node);
            if (n.weight_index >= c.weights.count)
                return fail("moe grouped linear weight index exceeds view");
            if (node.outputs.empty()) return fail("moe grouped linear node has no output value");
            const auto w = c.weights.at(n.weight_index);
            if (w.experts < 2u)
                return fail("moe grouped linear weight is not a rank-3 expert plane");
            if (w.rows != n.shape.output_features || w.cols != n.shape.input_features)
                return fail("moe grouped linear weight shape mismatch");
            if (n.host_weight_index != ::shelf::runtime::kNoWeight) {
                if (n.host_weight_index >= c.weights.count)
                    return fail("moe grouped host weight index exceeds view");
                const auto wh = c.weights.at(n.host_weight_index);
                if (wh.experts < 2u || wh.rows != w.rows || wh.cols != w.cols ||
                    wh.format != w.format)
                    return fail("moe grouped host weight plane mismatch");
            }
            const Result<ResolvedLinearQuantContract> resolved =
                resolve_linear_quant_contract(w.format, w.compute);
            if (!resolved.ok()) return resolved.status();
            const ResolvedLinearQuantContract& contract = resolved.value();
            const uint32_t resolved_compute_u32 = static_cast<uint32_t>(
                quantization::resolve_compute_policy(w.format, w.compute));
            if (w.format == quantization::WeightFormat::Bf16 && w.experts > 1u) {
                if (!c.open_moe_scratch()) return fail("BF16 grouped linear needs routing scratch");
                if (c.graph->value_dtype(node.outputs[0]) != ValueDType::BF16)
                    return fail("BF16 grouped linear requires BF16 output");
                DispatchBinding b = base_binding(KernelId::LINEAR_BF16_GROUPED);
                b.weight_index = n.weight_index;
                b.input_slots[0] = node.inputs[0].id;
                b.input_count = 1;
                c.use_moe_scratch(b);
                auto po = c.produce(node.outputs[0]);
                if (!po.ok()) return po;
                b.output_slots[0] = node.outputs[0].id;
                b.output_count = 1;
                c.push(b);
                return Status::make_ok();
            }
            if (w.format == quantization::WeightFormat::Exl3Mul24) {
                if (contract.requires_activation_quant)
                    return fail("exl3 grouped linear must not quantize its activation");
                if (w.k_padded != w.cols || (w.cols & 127u) != 0u ||
                    (w.rows & 127u) != 0u)
                    return fail("exl3 grouped linear shape is not 128-aligned");
                if (!c.open_moe_scratch()) return fail("moe plan scratch has no capacity");
                const uint32_t rows_cap = c.rows_for(ValueRowDomain::GROUPED_ROWS);
                if (rows_cap == 0) return fail("grouped row capacity is empty");
                // One INT8 code plane per grouped input row, plus one scale per 128-wide
                // chunk, written once per projection and consumed without per-N-tile
                // rotation. The high bit keeps it apart from token-row activation planes.
                const uint64_t pre_key = static_cast<uint64_t>(node.inputs[0].id) |
                                         (std::uint64_t{1} << 62);
                const uint32_t kdim = w.cols;
                const uint32_t chunks = kdim / 128u;
                const uint64_t code_bytes = static_cast<uint64_t>(rows_cap) * kdim;
                const uint64_t plane_bytes =
                    ((code_bytes + 255ull) & ~std::uint64_t{255ull}) +
                    static_cast<uint64_t>(rows_cap) * chunks * sizeof(float);
                const uint32_t cmd_idx = static_cast<uint32_t>(c.plan->dispatches.size());
                auto pre_it = c.activation_ws_by_input.find(pre_key);
                if (pre_it == c.activation_ws_by_input.end()) {
                    const uint32_t ws_idx =
                        static_cast<uint32_t>(c.activation_workspaces.size());
                    ActivationWorkspace aw{};
                    aw.input_value = node.inputs[0].id;
                    aw.k = kdim;
                    aw.k_padded = kdim;
                    aw.max_rows = rows_cap;
                    aw.total_bytes = plane_bytes;
                    aw.first_command = cmd_idx;
                    aw.last_command = cmd_idx;
                    c.activation_workspaces.push_back(aw);
                    c.activation_ws_by_input[pre_key] = ws_idx;
                } else {
                    auto& aw = c.activation_workspaces[pre_it->second];
                    if (aw.k != kdim || aw.max_rows != rows_cap)
                        return fail("grouped pre-rotation workspace shape mismatch");
                    aw.last_command = cmd_idx;
                }
                DispatchBinding b = base_binding(KernelId::LINEAR_EXL3_INT8_GROUPED);
                b.weight_index = n.weight_index;
                b.host_weight_index = n.host_weight_index;
                b.compute_spec = resolved_compute_u32;
                b.flags = c.graph->value_dtype(node.outputs[0]) == ValueDType::F32 ? 1u : 0u;
                b.input_slots[0] = node.inputs[0].id;
                b.input_count = 1;
                b.activation_kp = kdim;
                b.activation_max_rows = rows_cap;
                b.activation_code_stride = kdim;
                b.activation_scale_stride = chunks * static_cast<uint32_t>(sizeof(float));
                c.use_moe_scratch(b);
                auto po = c.produce(node.outputs[0]);
                if (!po.ok()) return po;
                b.output_slots[0] = node.outputs[0].id;
                b.output_count = 1;
                const uint32_t binding_idx = static_cast<uint32_t>(c.plan->dispatches.size());
                c.push(b);
                auto& aw = c.activation_workspaces[c.activation_ws_by_input[pre_key]];
                aw.binding_refs.push_back(binding_idx);
                aw.last_command = binding_idx;
                return Status::make_ok();
            }
            if (w.format == quantization::WeightFormat::Fp8Block128) {
                if (!contract.requires_activation_quant ||
                    contract.activation_kernel != KernelId::ACTIVATION_QUANTIZE_FP8_FINEGRAINED) {
                    return fail("fp8 grouped linear needs the fp8 finegrained activation form");
                }
                if (!w.payload.block.preshuffled || w.payload.block.weight_scale_group != 128u)
                    return fail("fp8 grouped linear weight is not a preshuffled block128 plane");
                if (w.k_padded != w.cols || (w.cols & 127u) != 0u ||
                    (w.rows & 127u) != 0u)
                    return fail("fp8 grouped linear shape is not 128-aligned");
                if (!c.open_moe_scratch()) return fail("moe plan scratch has no capacity");
                const uint32_t rows_cap = c.rows_for(ValueRowDomain::GROUPED_ROWS);
                if (rows_cap == 0) return fail("grouped row capacity is empty");

                // Group rows are a different activation plane from token rows of the same
                // value; bit 61 keeps the fp8 group plane apart from the other families.
                const uint64_t act_ws_key = static_cast<uint64_t>(node.inputs[0].id) |
                                            (std::uint64_t{1} << 61);
                const uint32_t cmd_idx = static_cast<uint32_t>(c.plan->dispatches.size());

                auto it = c.activation_ws_by_input.find(act_ws_key);
                if (it == c.activation_ws_by_input.end()) {
                    const uint32_t ws_idx =
                        static_cast<uint32_t>(c.activation_workspaces.size());
                    ActivationWorkspace aw{};
                    aw.input_value = node.inputs[0].id;
                    aw.k = w.cols;
                    aw.k_padded = w.k_padded;
                    aw.max_rows = rows_cap;
                    aw.activation = contract.activation;
                    aw.activation_kernel = contract.activation_kernel;
                    Int8ActivationWorkspaceLayout a8l;
                    const Status layout_status = make_activation_workspace_layout(
                        contract.activation, w.k_padded, rows_cap, a8l);
                    if (!layout_status.ok()) return layout_status;
                    aw.total_bytes = a8l.total_bytes;
                    aw.first_command = cmd_idx;
                    aw.last_command = cmd_idx;
                    c.activation_workspaces.push_back(aw);
                    c.activation_ws_by_input[act_ws_key] = ws_idx;

                    DispatchBinding qb = base_binding(contract.activation_kernel);
                    qb.group_size = 32u;
                    qb.activation_kp = w.k_padded;
                    qb.activation_max_rows = rows_cap;
                    qb.activation_code_stride = a8l.code_row_stride_bytes;
                    qb.activation_scale_stride = a8l.scale_row_stride_bytes;
                    qb.input_slots[0] = node.inputs[0].id;
                    qb.input_count = 1;
                    c.use_moe_scratch(qb);
                    c.push(qb);
                    c.activation_workspaces[ws_idx].binding_refs.push_back(
                        static_cast<uint32_t>(c.plan->dispatches.size()) - 1u);
                    c.activation_workspaces[ws_idx].last_command =
                        static_cast<uint32_t>(c.plan->dispatches.size()) - 1u;
                } else {
                    auto& aw = c.activation_workspaces[it->second];
                    if (aw.k != w.cols || aw.k_padded != w.k_padded ||
                        aw.max_rows != rows_cap ||
                        !activation_quant_matches(aw.activation, contract.activation) ||
                        aw.activation_kernel != contract.activation_kernel) {
                        return fail("fp8 grouped activation workspace mismatch");
                    }
                    aw.last_command = cmd_idx;
                }

                DispatchBinding b = base_binding(KernelId::LINEAR_FP8_FINEGRAINED_GROUPED);
                b.weight_index = n.weight_index;
                b.host_weight_index = n.host_weight_index;
                b.compute_spec = resolved_compute_u32;
                b.flags = c.graph->value_dtype(node.outputs[0]) == ValueDType::F32 ? 1u : 0u;
                auto& aw = c.activation_workspaces[c.activation_ws_by_input[act_ws_key]];
                b.activation_kp = aw.k_padded;
                b.activation_max_rows = aw.max_rows;
                {
                    Int8ActivationWorkspaceLayout a8l;
                    const Status layout_status = make_activation_workspace_layout(
                        aw.activation, aw.k_padded, aw.max_rows, a8l);
                    if (!layout_status.ok()) return layout_status;
                    b.activation_code_stride = a8l.code_row_stride_bytes;
                    b.activation_scale_stride = a8l.scale_row_stride_bytes;
                }
                b.input_count = 0;
                c.use_moe_scratch(b);
                auto po = c.produce(node.outputs[0]);
                if (!po.ok()) return po;
                b.output_slots[0] = node.outputs[0].id;
                b.output_count = 1;
                const uint32_t binding_idx = static_cast<uint32_t>(c.plan->dispatches.size());
                c.push(b);
                auto& persisted = c.activation_workspaces[c.activation_ws_by_input[act_ws_key]];
                persisted.binding_refs.push_back(binding_idx);
                persisted.last_command = binding_idx;
                return Status::make_ok();
            }
            if (contract.activation_kernel != KernelId::ACTIVATION_QUANTIZE_MXFP4_ROWREF)
                return fail("moe grouped linear needs the mxfp4 rowref activation form");
            const uint32_t kdim = w.cols;
            const uint32_t kp = w.k_padded;
            if (kp != activation_k_padded_for(contract.activation_k_alignment, kdim))
                return fail("moe expert plane k_padded does not match the activation plane");
            if (!c.open_moe_scratch()) return fail("moe plan scratch has no capacity");
            const uint32_t rows_cap = c.rows_for(ValueRowDomain::GROUPED_ROWS);
            if (rows_cap == 0) return fail("grouped row capacity is empty");

            // Group rows are a different activation plane from the token rows of the
            // same input value; sharing one workspace would make a dense consumer read
            // group rows. The high bit separates the two forms.
            const uint64_t act_ws_key = static_cast<uint64_t>(node.inputs[0].id) |
                                        (std::uint64_t{1} << 63);
            const uint32_t cmd_idx = static_cast<uint32_t>(c.plan->dispatches.size());

            auto it = c.activation_ws_by_input.find(act_ws_key);
            if (it == c.activation_ws_by_input.end()) {
                const uint32_t ws_idx = static_cast<uint32_t>(c.activation_workspaces.size());
                ActivationWorkspace aw{};
                aw.input_value = node.inputs[0].id;
                aw.k = kdim;
                aw.k_padded = kp;
                aw.max_rows = rows_cap;
                aw.activation = contract.activation;
                aw.activation_kernel = contract.activation_kernel;
                Int8ActivationWorkspaceLayout a8l;
                const Status layout_status =
                    make_activation_workspace_layout(contract.activation, kp, rows_cap, a8l);
                if (!layout_status.ok()) return layout_status;
                aw.total_bytes = a8l.total_bytes;
                aw.first_command = cmd_idx;
                aw.last_command = cmd_idx;
                c.activation_workspaces.push_back(aw);
                c.activation_ws_by_input[act_ws_key] = ws_idx;

                DispatchBinding qb = base_binding(contract.activation_kernel);
                qb.group_size = 32;
                qb.activation_kp = kp;
                qb.activation_max_rows = rows_cap;
                qb.activation_code_stride = a8l.code_row_stride_bytes;
                qb.activation_scale_stride = a8l.scale_row_stride_bytes;
                qb.input_slots[0] = node.inputs[0].id;
                qb.input_count = 1;
                // The plane is addressed in group rows, so the plan geometry sizes it even
                // when the rows are already in group order and no gather is needed.
                c.use_moe_scratch(qb);
                c.push(qb);
                c.activation_workspaces[ws_idx].binding_refs.push_back(
                    static_cast<uint32_t>(c.plan->dispatches.size()) - 1u);
                c.activation_workspaces[ws_idx].last_command =
                    static_cast<uint32_t>(c.plan->dispatches.size()) - 1u;
            } else {
                auto& aw = c.activation_workspaces[it->second];
                if (aw.k != kdim || aw.k_padded != kp)
                    return fail("activation workspace K mismatch for shared input");
                if (!activation_quant_matches(aw.activation, contract.activation))
                    return fail("activation workspace quant spec mismatch for shared input");
                if (aw.activation_kernel != contract.activation_kernel)
                    return fail("activation workspace plane form mismatch for shared input");
                if (aw.max_rows != rows_cap)
                    return fail("activation workspace row space mismatch for shared input");
                aw.last_command = cmd_idx;
            }

            DispatchBinding b = base_binding(KernelId::LINEAR_MXFP4_W4A8_GROUPED);
            b.weight_index = n.weight_index;
            b.host_weight_index = n.host_weight_index;
            b.compute_spec = resolved_compute_u32;
            b.flags = c.graph->value_dtype(node.outputs[0]) == ValueDType::F32 ? 1u : 0u;
            auto& aw = c.activation_workspaces[c.activation_ws_by_input[act_ws_key]];
            b.activation_kp = aw.k_padded;
            b.activation_max_rows = aw.max_rows;
            {
                Int8ActivationWorkspaceLayout a8l;
                const Status layout_status =
                    make_activation_workspace_layout(aw.activation, aw.k_padded, aw.max_rows, a8l);
                if (!layout_status.ok()) return layout_status;
                b.activation_code_stride = a8l.code_row_stride_bytes;
                b.activation_scale_stride = a8l.scale_row_stride_bytes;
            }
            b.input_count = 0;
            c.use_moe_scratch(b);
            auto po = c.produce(node.outputs[0]);
            if (!po.ok()) return po;
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            const uint32_t binding_idx = static_cast<uint32_t>(c.plan->dispatches.size());
            c.push(b);
            aw.binding_refs.push_back(binding_idx);
            aw.last_command = static_cast<uint32_t>(c.plan->dispatches.size()) - 1u;
            return Status::make_ok();
        }
        case PrimitiveKind::MOE_COMBINE: {
            if (!c.moe_scratch.present) return fail("moe combine before any routing round");
            if (node.inputs.size() != 3) return fail("moe combine needs three input values");
            if (c.graph->value_dtype(node.inputs[2]) != ValueDType::F32)
                return fail("moe combine shared expert gate must be f32");
            const auto& moe_combine = node_as<MoeCombineNode>(node);
            DispatchBinding b = base_binding(KernelId::MOE_COMBINE);
            for (uint32_t i = 0; i < 3; ++i) b.input_slots[i] = node.inputs[i].id;
            b.input_count = 3;
            b.flags = (moe_combine.include_experts ? 1u : 0u) |
                      (moe_combine.include_shared ? 2u : 0u);
            c.use_moe_scratch(b);
            auto po = c.produce(node.outputs[0]);
            if (!po.ok()) return po;
            b.output_slots[0] = node.outputs[0].id;
            b.output_count = 1;
            c.push(b);
            return Status::make_ok();
        }
    }
    return fail("unknown primitive kind");
}

Status finalize_layout(Ctx& c) {
    const auto& options = c.options;
    auto extend_lifetime = [&](uint32_t slot, uint32_t end_cmd) {
        auto it = c.lifetimes.find(slot);
        if (it != c.lifetimes.end() && it->second.last_command < end_cmd) {
            it->second.last_command = end_cmd;
        }
    };
    for (size_t i = 0; i + 1 < c.plan->dispatches.size(); ++i) {
        const auto& b0 = c.plan->dispatches[i];
        const auto& b1 = c.plan->dispatches[i + 1];
        if (b0.kernel_id == KernelId::SIGMOID && b1.kernel_id == KernelId::MOE_COMBINE &&
            b0.input_count == 1u && b0.output_count == 1u && b1.input_count == 3u &&
            b1.input_slots[2] == b0.output_slots[0]) {
            extend_lifetime(b0.input_slots[0], static_cast<uint32_t>(i + 1u));
        }
        if ((b0.kernel_id == KernelId::LINEAR_BF16 || b0.kernel_id == KernelId::LINEAR_INT8_W32) &&
            b1.kernel_id == KernelId::HYPER_MIX &&
            b0.input_count == 1u && b0.output_count == 1u &&
            b1.input_count == 2u && b1.output_count == 1u &&
            b1.input_slots[0] == b0.output_slots[0]) {
            extend_lifetime(b0.input_slots[0], static_cast<uint32_t>(i + 1u));
        }
        if (b0.kernel_id == KernelId::HYPER_APPLY && b1.kernel_id == KernelId::RMS_NORM &&
            b0.input_count == 3u && b0.output_count == 1u &&
            b1.input_count == 1u && b1.output_count == 1u &&
            b1.input_slots[0] == b0.output_slots[0] &&
            b1.flags == static_cast<uint32_t>(RmsNormWeightMode::ONE_PLUS)) {
            const uint32_t next_cmd = static_cast<uint32_t>(i + 1u);
            for (uint32_t s = 0; s < 3u; ++s) {
                extend_lifetime(b0.input_slots[s], next_cmd);
            }
        }
        if (b0.kernel_id == KernelId::MOE_COMBINE && b1.kernel_id == KernelId::HYPER_APPLY &&
            b0.input_count == 3u && b0.output_count == 1u &&
            b1.input_count == 3u && b1.output_count == 1u &&
            b1.input_slots[1] == b0.output_slots[0]) {
            uint32_t end_cmd = static_cast<uint32_t>(i + 1u);
            if (i + 2u < c.plan->dispatches.size()) {
                const auto& b2 = c.plan->dispatches[i + 2u];
                if (b2.kernel_id == KernelId::RMS_NORM &&
                    b2.input_count == 1u && b2.output_count == 1u &&
                    b2.input_slots[0] == b1.output_slots[0] &&
                    b2.flags == static_cast<uint32_t>(RmsNormWeightMode::ONE_PLUS)) {
                    end_cmd = static_cast<uint32_t>(i + 2u);
                }
            }
            for (uint32_t s = 0; s < 3u; ++s) {
                extend_lifetime(b0.input_slots[s], end_cmd);
            }
            if (i > 0u) {
                const auto& bp = c.plan->dispatches[i - 1u];
                if (bp.kernel_id == KernelId::SIGMOID &&
                    bp.input_count == 1u && bp.output_count == 1u &&
                    bp.output_slots[0] == b0.input_slots[2]) {
                    extend_lifetime(bp.input_slots[0], end_cmd);
                }
            }
        }
    }
    for (auto it = c.graph->views.rbegin(); it != c.graph->views.rend(); ++it) {
        const auto& view = *it;
        auto vit = c.lifetimes.find(view.value.id);
        if (vit == c.lifetimes.end()) continue;
        auto bit = c.lifetimes.find(view.base.id);
        if (bit == c.lifetimes.end()) continue;
        bit->second.first_command =
            std::min(bit->second.first_command, vit->second.first_command);
        bit->second.last_command =
            std::max(bit->second.last_command, vit->second.last_command);
    }

    struct AllocItem {
        uint64_t bytes = 0;
        uint32_t first_command = 0;
        uint32_t last_command = 0;
        ValueBinding* value = nullptr;
        int32_t aw_index = -1;
        bool moe_scratch = false;
        const char* cat = "other";
        KernelId kernel = KernelId::COUNT;
    };
    const char* ws_dbg_env = std::getenv("SHELF_WS_DEBUG");
    const bool ws_debug = ws_dbg_env != nullptr && ws_dbg_env[0] != '\0';
    std::unordered_map<uint32_t, KernelId> value_producer;
    if (ws_debug) {
        for (const auto& d : c.plan->dispatches)
            for (uint32_t k = 0; k < d.output_count; ++k)
                value_producer.emplace(d.output_slots[k], d.kernel_id);
    }
    const auto category_of = [](ValueRowDomain domain, KernelId k) -> const char* {
        if (domain == ValueRowDomain::GROUPED_ROWS) return "moe_grouped";
        switch (k) {
            case KernelId::MOE_COMBINE: return "moe_combine";
            case KernelId::HYPER_MIX:
            case KernelId::HYPER_APPLY:
            case KernelId::HYPER_INJECT:
            case KernelId::REPEAT_STREAMS:
            case KernelId::MEAN_STREAMS:
            case KernelId::LOOPED_WORKSPACE_ENTRY:
            case KernelId::LOOPED_CROSS_PASS_MIXER:
            case KernelId::LOOPED_LORA_ADD:
            case KernelId::LOOPED_CD_HIDDEN: return "hyper";
            case KernelId::PAGED_ATTENTION:
            case KernelId::KV_APPEND:
            case KernelId::ROPE:
            case KernelId::QSA_KEY_CACHE:
            case KernelId::QSA_SELECT:
            case KernelId::QSA_ROPE:
            case KernelId::SPLIT: return "attention";
            case KernelId::GDN_RECURRENCE:
            case KernelId::STATEFUL_CAUSAL_CONV1D:
            case KernelId::L2_NORMALIZE:
            case KernelId::SCALE: return "gdn";
            case KernelId::PLE_GATE:
            case KernelId::PLE_BROADCAST_MUL:
            case KernelId::PLE_CONV:
            case KernelId::PLE_STREAM_DOT: return "ple";
            case KernelId::OUTPUT_GATHER:
            case KernelId::LINEAR_INT8_W32:
            case KernelId::SAMPLING:
            case KernelId::EMBEDDING_LOOKUP: return "head";
            case KernelId::LINEAR_MXFP4_W4A8:
            case KernelId::LINEAR_BF16:
            case KernelId::LINEAR_FP8_FINEGRAINED:
            case KernelId::LINEAR_FP8_PTPC:
            case KernelId::LINEAR_EXL3_INT8: return "dense_linear";
            default: return "elementwise";
        }
    };
    std::vector<AllocItem> items;
    for (auto& vb : c.plan->values) {
        if (vb.storage != ValueStorage::WORKSPACE) continue;
        const auto& lt = c.lifetimes[vb.logical_value.id];
        KernelId producer = KernelId::COUNT;
        if (ws_debug) {
            const auto it = value_producer.find(vb.logical_value.id);
            if (it != value_producer.end()) producer = it->second;
        }
        items.push_back(AllocItem{vb.bytes, lt.first_command, lt.last_command, &vb, -1, false,
                                  ws_debug ? category_of(vb.row_domain, producer) : "other",
                                  producer});
    }
    for (uint32_t i = 0; i < c.activation_workspaces.size(); ++i) {
        auto& aw = c.activation_workspaces[i];
        bool grouped = false;
        KernelId kernel = KernelId::COUNT;
        if (ws_debug) {
            for (uint32_t ref : aw.binding_refs) {
                if (ref >= c.plan->dispatches.size()) continue;
                kernel = c.plan->dispatches[ref].kernel_id;
                if (c.plan->dispatches[ref].scratch_slot != kNoWorkspace) grouped = true;
            }
        }
        items.push_back(AllocItem{aw.total_bytes, aw.first_command, aw.last_command,
                                  nullptr, static_cast<int32_t>(i), false,
                                  ws_debug ? (grouped ? "moe_act" : "dense_act") : "other",
                                  kernel});
    }
    if (c.moe_scratch.present) {
        // The router adds into the counters and a run zeroes the scratch once, at its start.
        // A block that dies before the first router would leave its own bytes in the counters,
        // so the scratch keeps its offset for the whole program instead of its dispatch span.
        items.push_back(AllocItem{c.moe_scratch.bytes, 0u,
                                  std::numeric_limits<uint32_t>::max(), nullptr, -1, true,
                                  ws_debug ? "moe_plan" : "other", KernelId::COUNT});
    }
    std::sort(items.begin(), items.end(), [](const AllocItem& a, const AllocItem& b) {
        if (a.first_command != b.first_command) return a.first_command < b.first_command;
        return a.bytes > b.bytes;
    });

    struct FreeBlock {
        uint64_t offset = 0;
        uint64_t bytes = 0;
        uint32_t free_after = 0;
    };
    struct LiveBlock {
        uint64_t offset = 0;
        uint64_t bytes = 0;
        uint32_t last_command = 0;
        const char* cat = "other";
    };
    struct Grow {
        uint64_t bytes;
        const char* cat;
        uint32_t cmd;
        std::size_t free_n;
        uint64_t free_bytes;
        uint64_t max_free;
    };
    std::vector<Grow> grows;
    std::map<uint64_t, FreeBlock> free_map;
    std::vector<LiveBlock> live;
    std::map<std::string, uint64_t> live_cat;
    std::map<std::string, uint64_t> peak_cat;
    uint64_t live_total = 0;
    uint64_t peak_live = 0;
    uint64_t cursor = 0;
    c.plan->workspace.ranges.clear();
    std::vector<const char*> range_cat;

    for (const auto& item : items) {
        for (auto it = live.begin(); it != live.end();) {
            if (it->last_command < item.first_command) {
                FreeBlock freed{it->offset, it->bytes, it->last_command};
                auto inserted = free_map.emplace(freed.offset, freed).first;
                auto next = std::next(inserted);
                if (next != free_map.end() &&
                    inserted->second.offset + inserted->second.bytes ==
                        next->second.offset) {
                    inserted->second.bytes += next->second.bytes;
                    inserted->second.free_after =
                        std::max(inserted->second.free_after, next->second.free_after);
                    free_map.erase(next);
                }
                if (inserted != free_map.begin()) {
                    auto prev = std::prev(inserted);
                    if (prev->second.offset + prev->second.bytes ==
                        inserted->second.offset) {
                        prev->second.bytes += inserted->second.bytes;
                        prev->second.free_after =
                            std::max(prev->second.free_after, inserted->second.free_after);
                        free_map.erase(inserted);
                    }
                }
                live_cat[it->cat] -= it->bytes;
                live_total -= it->bytes;
                it = live.erase(it);
            } else {
                ++it;
            }
        }
        const uint64_t alloc_bytes =
            (item.bytes + kWorkspaceAlignment - 1u) / kWorkspaceAlignment *
            kWorkspaceAlignment;
        uint64_t offset = 0;
        bool reused = false;
        if (!options.no_workspace_reuse) {
            auto best = free_map.end();
            for (auto it = free_map.begin(); it != free_map.end(); ++it) {
                if (it->second.free_after < item.first_command &&
                    it->second.bytes >= alloc_bytes &&
                    (best == free_map.end() || it->second.bytes < best->second.bytes)) {
                    best = it;
                }
            }
            if (best != free_map.end()) {
                offset = best->second.offset;
                const uint64_t remainder = best->second.bytes - alloc_bytes;
                const uint32_t free_after = best->second.free_after;
                free_map.erase(best);
                if (remainder >= kWorkspaceAlignment) {
                    FreeBlock rest{offset + alloc_bytes, remainder, free_after};
                    auto inserted = free_map.emplace(rest.offset, rest).first;
                    auto next = std::next(inserted);
                    if (next != free_map.end() &&
                        inserted->second.offset + inserted->second.bytes ==
                            next->second.offset) {
                        inserted->second.bytes += next->second.bytes;
                        inserted->second.free_after =
                            std::max(inserted->second.free_after, next->second.free_after);
                        free_map.erase(next);
                    }
                }
                reused = true;
            }
        }
        if (!reused) {
            offset = (cursor + kWorkspaceAlignment - 1) / kWorkspaceAlignment *
                     kWorkspaceAlignment;
            cursor = offset + alloc_bytes;
            if (ws_debug) {
                uint64_t free_bytes = 0;
                uint64_t max_free = 0;
                for (const auto& f : free_map) {
                    free_bytes += f.second.bytes;
                    max_free = std::max(max_free, f.second.bytes);
                }
                grows.push_back(Grow{item.bytes, item.cat, item.first_command, free_map.size(),
                                     free_bytes, max_free});
            }
        }
        const uint32_t slot = static_cast<uint32_t>(c.plan->workspace.ranges.size());
        WorkspaceRange r{};
        r.offset = offset;
        r.bytes = item.bytes;
        r.first_command = item.first_command;
        r.last_command = item.last_command;
        c.plan->workspace.ranges.push_back(r);
        range_cat.push_back(item.cat);
        if (item.value != nullptr) {
            item.value->offset = offset;
            item.value->slot = slot;
        } else if (item.moe_scratch) {
            c.plan->plan_scratch_slot = slot;
            for (uint32_t ref : c.moe_scratch.binding_refs)
                c.plan->dispatches[ref].scratch_slot = slot;
        } else {
            auto& aw = c.activation_workspaces[item.aw_index];
            aw.range_slot = slot;
            for (uint32_t ref : aw.binding_refs)
                c.plan->dispatches[ref].workspace_slot = slot;
        }
        live.push_back(LiveBlock{offset, alloc_bytes, item.last_command, item.cat});
        live_cat[item.cat] += alloc_bytes;
        live_total += alloc_bytes;
        if (live_total > peak_live) {
            peak_live = live_total;
            peak_cat = live_cat;
        }
    }
    c.plan->workspace.total_bytes = cursor;
    if (ws_debug) {
        {
            std::map<std::string, std::pair<uint64_t, uint32_t>> by_cat;
            uint64_t range_sum = 0;
            for (std::size_t i = 0; i < c.plan->workspace.ranges.size(); ++i) {
                const auto& r = c.plan->workspace.ranges[i];
                auto& e = by_cat[range_cat[i]];
                e.first += r.bytes;
                e.second += 1u;
                range_sum += r.bytes;
            }
            std::fprintf(stderr,
                         "WSDBG bucket=%u class=%u total=%.3fGB range_sum=%.3fGB ranges=%zu\n",
                         static_cast<unsigned>(c.plan->row_bucket),
                         static_cast<unsigned>(c.plan->execution_class),
                         cursor / 1e9, range_sum / 1e9,
                         c.plan->workspace.ranges.size());
            std::fprintf(stderr, "  WSDBG peak_live=%.3fGB final_live=%.3fGB grows=%zu\n",
                         peak_live / 1e9, live_total / 1e9, grows.size());
            {
                std::vector<Grow> top = grows;
                std::sort(top.begin(), top.end(),
                          [](const Grow& a, const Grow& b) { return a.bytes > b.bytes; });
                for (std::size_t i = 0; i < top.size() && i < 12u; ++i)
                    std::fprintf(stderr,
                                 "  WSDBG grow %8.2fMB cat=%-12s cmd=%u free=%zu blocks/%.1fMB max=%.1fMB\n",
                                 top[i].bytes / 1e6, top[i].cat, top[i].cmd, top[i].free_n,
                                 top[i].free_bytes / 1e6, top[i].max_free / 1e6);
            }
            std::vector<std::pair<std::string, uint64_t>> pcat(peak_cat.begin(),
                                                               peak_cat.end());
            std::sort(pcat.begin(), pcat.end(), [](const auto& a, const auto& b) {
                return a.second > b.second;
            });
            for (std::size_t i = 0; i < pcat.size(); ++i)
                std::fprintf(stderr, "  WSDBG live %-14s %9.2fMB\n", pcat[i].first.c_str(),
                             pcat[i].second / 1e6);
            std::vector<std::pair<std::string, std::pair<uint64_t, uint32_t>>> cats(
                by_cat.begin(), by_cat.end());
            std::sort(cats.begin(), cats.end(),
                      [](const auto& a, const auto& b) {
                          return a.second.first > b.second.first;
                      });
            for (std::size_t i = 0; i < cats.size() && i < 16u; ++i)
                std::fprintf(stderr, "  WSDBG demand %-14s %9.2fMB ranges=%u\n",
                             cats[i].first.c_str(), cats[i].second.first / 1e6,
                             cats[i].second.second);
            std::vector<std::pair<uint64_t, std::size_t>> tops;
            tops.reserve(c.plan->workspace.ranges.size());
            for (std::size_t i = 0; i < c.plan->workspace.ranges.size(); ++i)
                tops.emplace_back(c.plan->workspace.ranges[i].bytes, i);
            std::sort(tops.begin(), tops.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
            for (std::size_t i = 0; i < tops.size() && i < 15u; ++i) {
                const std::size_t ri = tops[i].second;
                const auto& r = c.plan->workspace.ranges[ri];
                KernelId k = KernelId::COUNT;
                if (r.first_command < c.plan->dispatches.size())
                    k = c.plan->dispatches[r.first_command].kernel_id;
                std::fprintf(stderr,
                             "  WSDBG top %8.2fMB cat=%-12s first=%u last=%u kernel=%s\n",
                             r.bytes / 1e6, range_cat[ri], r.first_command, r.last_command,
                             kernel_to_name(k));
            }
        }
    }
    if (!options.validate_workspace) return Status::make_ok();
    return c.plan->workspace.validate();
}

Status validate_views(Ctx& c) {
    for (const auto& view : c.graph->views) {
        auto* base = c.find(view.base);
        if (base == nullptr) return fail("view base lacks physical binding");
        const auto* spec = c.graph->value_spec(view.value);
        if (spec == nullptr) return fail("view value lacks spec");
        if (spec->features != view.feature_count)
            return fail("view feature count mismatch with spec");
        if (view.feature_offset > base->feature_count ||
            view.feature_count > base->feature_count - view.feature_offset)
            return fail("workspace view exceeds base row");
        const uint32_t elem = value_dtype_bytes(base->dtype);
        ValueBinding alias{};
        alias.logical_value = view.value;
        alias.storage = ValueStorage::WORKSPACE_VIEW;
        alias.dtype = base->dtype;
        alias.row_domain = base->row_domain;
        alias.slot = base->slot;
        alias.feature_count = view.feature_count;
        alias.row_stride = base->row_stride;
        alias.offset = base->offset + static_cast<uint64_t>(view.feature_offset) * elem;
        alias.bytes = static_cast<uint64_t>(view.feature_count) * elem;
        if ((alias.offset & 15ull) != 0ull) {
            return fail("production workspace view is not 16-byte aligned");
        }
        if ((static_cast<uint64_t>(alias.row_stride) * elem & 15ull) != 0ull) {
            return fail("production workspace view row is not 16-byte aligned");
        }
        c.plan->values.push_back(alias);
    }
    return Status::make_ok();
}


Status finalize_externals(Ctx& c) {
    for (auto eo : c.graph->external_outputs) {
        ValueBinding* found = nullptr;
        for (auto& vb : c.plan->values) {
            if (vb.logical_value.id == eo.id) {
                if (vb.storage != ValueStorage::WORKSPACE) {
                    return fail("external output bound twice");
                }
                found = &vb;
                break;
            }
        }
        if (found == nullptr) return fail("external output lacks producing node");
        *found = c.make_binding(eo, ValueStorage::EXTERNAL_OUTPUT, c.plan->external_output_count++, 0u);
    }
    return Status::make_ok();
}

}

bool Program::has_exclusive_workspace_input(size_t command, uint32_t input) const noexcept {
    if (command >= dispatches.size() || input >= dispatches[command].input_count) return false;
    const uint32_t id = dispatches[command].input_slots[input];
    const ValueBinding* value = find_value(ValueId{id});
    if (value == nullptr || value->storage != ValueStorage::WORKSPACE) return false;
    for (const auto& binding : values) {
        if (binding.storage == ValueStorage::WORKSPACE_VIEW && binding.slot == value->slot)
            return false;
    }
    for (size_t i = command; i < dispatches.size(); ++i) {
        for (uint32_t j = 0u; j < dispatches[i].input_count; ++j) {
            if (dispatches[i].input_slots[j] == id && (i != command || j != input))
                return false;
        }
    }
    return true;
}

Status Program::validate() const {
    if (!valid_row_bucket(row_bucket)) return fail("invalid RowBucket");
    if (!is_target_execution_class(execution_class)) {
        return Status::unsupported("program requires target execution class", __FILE__, __LINE__);
    }
    if (dispatches.empty()) return Status::invalid_state("program has no dispatches", __FILE__, __LINE__);
    if (!dispatch_source_node.empty() &&
        dispatch_source_node.size() != dispatches.size())
        return fail("dispatch source metadata size mismatch");
    auto ws = workspace.validate();
    if (!ws.ok()) return ws;

    std::vector<std::size_t> first_owner(workspace.ranges.size(), values.size());
    std::vector<std::size_t> next_owner(values.size(), values.size());
    std::unordered_map<uint32_t, std::size_t> value_index_by_id;
    value_index_by_id.reserve(values.size() * 2u + 8u);
    for (std::size_t vi = 0; vi < values.size(); ++vi) {
        const auto& vb = values[vi];
        if (!value_index_by_id.emplace(vb.logical_value.id, vi).second) {
            return fail("duplicate logical value binding");
        }
        if (vb.storage == ValueStorage::WORKSPACE || vb.storage == ValueStorage::WORKSPACE_VIEW) {
            if (vb.slot >= workspace.ranges.size()) {
                return fail("workspace value slot out of range");
            }
            if (vb.offset > std::numeric_limits<uint64_t>::max() - vb.bytes) {
                return Status::overflow("workspace value range overflows", __FILE__, __LINE__);
            }
            if (vb.storage == ValueStorage::WORKSPACE) {
                next_owner[vi] = first_owner[vb.slot];
                first_owner[vb.slot] = vi;
            }
            const uint64_t vb_end = vb.offset + vb.bytes;
            if (vb_end > workspace.total_bytes) {
                return Status::insufficient_memory("workspace value exceeds workspace", __FILE__, __LINE__);
            }
            const auto& r = workspace.ranges[vb.slot];
            const uint64_t r_end = static_cast<uint64_t>(r.offset) + static_cast<uint64_t>(r.bytes);
            if (vb.offset < r.offset || vb_end > r_end) {
                return fail("workspace value exceeds backing range");
            }
        }
    }

    struct ObservedSpan {
        uint32_t first = 0u;
        uint32_t last = 0u;
        bool used = false;
    };
    std::vector<ObservedSpan> value_spans(values.size());
    auto note_cmd = [&](std::size_t vi, uint32_t cmd) {
        auto& sp = value_spans[vi];
        if (!sp.used) {
            sp.first = cmd;
            sp.last = cmd;
            sp.used = true;
        } else {
            sp.first = std::min(sp.first, cmd);
            sp.last = std::max(sp.last, cmd);
        }
    };

    for (std::size_t ci = 0; ci < dispatches.size(); ++ci) {
        const auto& b = dispatches[ci];
        const uint32_t cmd = static_cast<uint32_t>(ci);
        if (static_cast<uint32_t>(b.kernel_id) >= kernel_id_count())
            return fail("binding kernel id invalid");
        if (b.input_count > kMaxIoSlots || b.output_count > kMaxIoSlots)
            return fail("binding io counts exceed capacity");
        for (uint32_t s = 0; s < b.input_count; ++s) {
            const auto it = value_index_by_id.find(b.input_slots[s]);
            if (it == value_index_by_id.end())
                return fail("dispatch input value unbound");
            const auto& vb = values[it->second];
            if (vb.storage == ValueStorage::WORKSPACE || vb.storage == ValueStorage::WORKSPACE_VIEW) {
                const auto& r = workspace.ranges[vb.slot];
                if (cmd < r.first_command || cmd > r.last_command)
                    return fail("dispatch input value lifetime does not cover command");
                note_cmd(it->second, cmd);
            }
        }
        for (uint32_t s = 0; s < b.output_count; ++s) {
            const auto it = value_index_by_id.find(b.output_slots[s]);
            if (it == value_index_by_id.end())
                return fail("dispatch output value unbound");
            const auto& vb = values[it->second];
            if (vb.storage == ValueStorage::WORKSPACE || vb.storage == ValueStorage::WORKSPACE_VIEW) {
                const auto& r = workspace.ranges[vb.slot];
                if (cmd < r.first_command || cmd > r.last_command)
                    return fail("dispatch output value lifetime does not cover command");
                note_cmd(it->second, cmd);
            }
        }
        if (b.weight_index != kNoWeight && b.weight_index >= weight_slot_count)
            return fail("binding weight index exceeds table");
        if (b.descriptor_slot != 0) {
            bool found_state = false;
            for (const auto& sb : states)
                found_state |= sb.slot + 1 == b.descriptor_slot;
            if (!found_state) return fail("descriptor slot unknown");
        }
        if (b.workspace_slot != kNoWorkspace) {
            if (b.workspace_slot >= workspace.ranges.size())
                return fail("binding workspace slot out of range");
            if (b.workspace_slot == plan_scratch_slot || first_owner[b.workspace_slot] != values.size())
                return fail("activation workspace aliases plan scratch or value storage");
            const auto& r = workspace.ranges[b.workspace_slot];
            if (cmd < r.first_command || cmd > r.last_command)
                return fail("binding workspace slot lifetime does not cover command");
        }
        if (b.scratch_slot != kNoWorkspace) {
            if (b.scratch_slot >= workspace.ranges.size())
                return fail("binding plan scratch slot out of range");
            const auto& r = workspace.ranges[b.scratch_slot];
            if (cmd < r.first_command || cmd > r.last_command)
                return fail("binding plan scratch lifetime does not cover command");
            if (b.scratch_tokens == 0u || b.scratch_experts == 0u || b.scratch_top_k == 0u)
                return fail("binding plan scratch geometry missing");
            const auto scratch = MoePlanScratch::make(
                b.scratch_tokens, b.scratch_experts, b.scratch_top_k);
            if (!scratch.valid() || scratch.bytes() > r.bytes)
                return fail("binding plan scratch geometry invalid or exceeds range");
            if (plan_scratch_slot == kNoWorkspace || plan_scratch_slot != b.scratch_slot)
                return fail("binding plan scratch is not the program plan range");
        }
        if (b.prematched_fusion == DispatchFusionKind::NONE) {
            if (b.prematched_fusion_span != 0u) return fail("fusion span without fusion");
        } else {
            using F = DispatchFusionKind;
            const auto kind = b.prematched_fusion;
            KernelId producer;
            switch (kind) {
                case F::RESIDUAL_RMS_NORM_FP8_QUANT:
                case F::RESIDUAL_RMS_NORM_MXFP4_QUANT: producer = KernelId::RESIDUAL_ADD; break;
                case F::RMS_NORM_FP8_QUANT:
                case F::RMS_NORM_MXFP4_QUANT: producer = KernelId::RMS_NORM; break;
                case F::SWIGLU_FP8_QUANT:
                case F::SWIGLU_MXFP4_QUANT: producer = KernelId::SWIGLU; break;
                case F::SILU_FP8_QUANT: producer = KernelId::SILU; break;
                default: return fail("unknown fusion kind");
            }
            const bool residual = producer == KernelId::RESIDUAL_ADD;
            const bool mx = kind == F::SWIGLU_MXFP4_QUANT || kind == F::RMS_NORM_MXFP4_QUANT ||
                            kind == F::RESIDUAL_RMS_NORM_MXFP4_QUANT;
            const std::size_t quant_offset = residual ? 2u : 1u;
            if (b.kernel_id != producer ||
                b.input_count != (residual || producer == KernelId::SWIGLU ? 2u : 1u) ||
                b.prematched_fusion_span != quant_offset + 1u ||
                b.prematched_fusion_span >= dispatches.size() - ci)
                return fail("prematched fusion producer or span invalid");
            const auto& prev = dispatches[ci + quant_offset - 1u];
            const auto& quant_b = dispatches[ci + quant_offset];
            const auto& linear = dispatches[ci + quant_offset + 1u];
            if ((residual && (prev.kernel_id != KernelId::RMS_NORM || prev.input_count != 1u ||
                              b.output_count != 1u || prev.input_slots[0] != b.output_slots[0])) ||
                prev.output_count != 1u || quant_b.input_count != 1u ||
                prev.output_slots[0] != quant_b.input_slots[0] ||
                quant_b.kernel_id != (mx ? KernelId::ACTIVATION_QUANTIZE_MXFP4_ROWREF
                                         : KernelId::ACTIVATION_QUANTIZE_FP8_FINEGRAINED) ||
                linear.kernel_id != (mx ? KernelId::LINEAR_MXFP4_W4A8 : KernelId::LINEAR_FP8_FINEGRAINED) ||
                linear.input_count != 0u || linear.output_count != 1u ||
                linear.workspace_slot != quant_b.workspace_slot ||
                quant_b.workspace_slot >= workspace.ranges.size())
                return fail("prematched fusion chain invalid");
            const auto& qr = workspace.ranges[quant_b.workspace_slot];
            const uint32_t span_end = cmd + static_cast<uint32_t>(b.prematched_fusion_span);
            if (qr.first_command > cmd || qr.last_command < span_end) {
                return fail("prematched fusion activation workspace lifetime does not cover fused span");
            }
        }
    }

    for (std::size_t vi = 0; vi < values.size(); ++vi) {
        const auto& view = values[vi];
        if (view.storage != ValueStorage::WORKSPACE_VIEW) continue;
        bool found = false;
        for (auto bi = first_owner[view.slot]; bi != values.size(); bi = next_owner[bi]) {
            const auto& base = values[bi];
            if (view.offset < base.offset || view.offset + view.bytes > base.offset + base.bytes)
                continue;
            const uint64_t elem = value_dtype_bytes(base.dtype);
            const uint64_t width = static_cast<uint64_t>(base.feature_count) * elem;
            const uint64_t start = view.offset - base.offset;
            if (view.dtype != base.dtype || view.row_domain != base.row_domain ||
                view.row_stride != base.row_stride || start > width ||
                static_cast<uint64_t>(view.feature_count) * elem > width - start ||
                view.bytes > width - start)
                return fail("workspace view exceeds base row or has incompatible layout");
            if (found) return fail("ambiguous workspace view owner");
            found = true;
            if (value_spans[vi].used) {
                note_cmd(bi, value_spans[vi].first);
                note_cmd(bi, value_spans[vi].last);
            }
        }
        if (!found) return fail("workspace view lacks backing value");
    }
    for (std::size_t ai = 0; ai < values.size(); ++ai) {
        const auto& a = values[ai];
        const auto& sa = value_spans[ai];
        if (!sa.used || a.bytes == 0u) continue;
        for (auto bi = next_owner[ai]; bi != values.size(); bi = next_owner[bi]) {
            const auto& b = values[bi];
            const auto& sb = value_spans[bi];
            if (sb.used && b.bytes != 0u && a.offset < b.offset + b.bytes &&
                b.offset < a.offset + a.bytes && sa.first <= sb.last && sb.first <= sa.last)
                return fail("workspace values overlap with overlapping observed lifetime");
        }
    }

    if (plan_scratch_slot != kNoWorkspace && plan_scratch_slot >= workspace.ranges.size())
        return fail("program plan scratch slot out of range");
    if (plan_scratch_slot != kNoWorkspace) {
        const auto& plan_range = workspace.ranges[plan_scratch_slot];
        const uint64_t plan_end = plan_range.offset + plan_range.bytes;
        for (std::size_t i = 0; i < workspace.ranges.size(); ++i) {
            if (i == plan_scratch_slot) continue;
            const auto& r = workspace.ranges[i];
            if (plan_range.offset < r.offset + r.bytes && r.offset < plan_end)
                return fail("plan scratch range shared with another workspace range");
        }
        for (const auto& vb : values) {
            if (vb.storage != ValueStorage::WORKSPACE &&
                vb.storage != ValueStorage::WORKSPACE_VIEW) continue;
            if (plan_range.offset < vb.offset + vb.bytes && vb.offset < plan_end)
                return fail("plan scratch range shared with a workspace value");
        }
    }
    return Status::make_ok();
}

Result<Program> build_program(
    const PrimitiveGraph& graph,
    const WeightTableView& weights,
    RowBucket bucket,
    ExecutionClass execution_class,
    const ProgramBuildOptions& options) {
    if (!valid_row_bucket(bucket)) return fail("invalid RowBucket");
    if (!is_target_execution_class(execution_class)) {
        return Status::unsupported(
            "program requires target execution class", __FILE__, __LINE__);
    }
    if (graph.nodes.empty()) return fail("empty primitive graph");
    if (graph.grouped_row_shape.experts == 0u) {
        for (const auto& spec : graph.value_specs) {
            if (spec.row_domain == ValueRowDomain::GROUPED_ROWS)
                return fail("grouped row values need a grouped row shape");
        }
    }

    Program plan;
    plan.row_bucket = bucket;
    plan.execution_class = execution_class;
    plan.weight_slot_count = static_cast<uint32_t>(weights.count);
    plan.external_input_count = static_cast<uint32_t>(graph.external_inputs.size());

    Ctx c;
    c.graph = &graph;
    c.weights = weights;
    c.plan = &plan;
    c.options = options;

    for (size_t ni = 0; ni < graph.nodes.size(); ++ni) {
        for (auto in : graph.nodes[ni].inputs) {
            c.note_use(in, static_cast<uint32_t>(c.plan->dispatches.size()));
        }
        for (auto keep : graph.nodes[ni].keep_alive) {
            c.note_use(keep, static_cast<uint32_t>(c.plan->dispatches.size()));
        }
        c.current_source_node = static_cast<uint32_t>(ni);
        const size_t first_new_dispatch = c.plan->dispatches.size();
        auto st = emit_node(c, graph.nodes[ni]);
        if (!st.ok()) return st;
        c.note_grouped_row_dispatches(first_new_dispatch);
    }
    auto st_ext = finalize_externals(c);
    if (!st_ext.ok()) return st_ext;
    auto st_ws = finalize_layout(c);
    if (!st_ws.ok()) return st_ws;
    auto st_views = validate_views(c);
    if (!st_views.ok()) return st_views;

    ProgramPassContext pass_ctx{};
    pass_ctx.graph = &graph;
    pass_ctx.weights = weights;
    pass_ctx.options = &options;
    ProgramPassMetrics pass_metrics{};
    auto pipeline = make_default_program_pass_pipeline(options.custom_passes);
    auto pass_st = pipeline.run(plan, pass_ctx, &pass_metrics);
    if (!pass_st.ok()) return pass_st;
    plan.layout_fingerprint = pass_metrics.layout_fingerprint;
    return plan;
}

Program* ProgramSet::resolve(RowBucket bucket) {
    for (auto& program : programs) {
        if (program.row_bucket == bucket) return &program;
    }
    return nullptr;
}

const Program* ProgramSet::resolve(RowBucket bucket) const {
    for (const auto& program : programs) {
        if (program.row_bucket == bucket) return &program;
    }
    return nullptr;
}

Result<ProgramSet> build_program_set(
    const PrimitiveGraph& graph,
    const WeightTableView& weights,
    const StaticParameterTableView& parameters,
    ExecutionClass execution_class,
    const ProgramBuildOptions& options) {
    const RowBucket buckets[] = {RowBucket::R16, RowBucket::R32, RowBucket::R64, RowBucket::R128,
                                  RowBucket::R256, RowBucket::R512, RowBucket::R1024, RowBucket::R2048,
                                  RowBucket::R4096, RowBucket::R8192};
    ProgramSet set;
    for (size_t i = 0; i < ProgramSet::kRowBucketCount; ++i) {
        auto program_res = build_program(graph, weights, buckets[i], execution_class, options);
        if (!program_res.ok()) return program_res.status();
        set.programs[i] = program_res.release();
        set.programs[i].parameter_slot_count = static_cast<uint32_t>(parameters.count);
    }
    return set;
}

}
