#include <shelf/runtime/tp/tp_execution.h>
#include <shelf/runtime/cvec.h>

#include <algorithm>

namespace shelf::runtime {

bool tp_bf16_views_disjoint(const void* a, uint64_t a_rows, uint64_t a_stride,
                            const void* b, uint64_t b_rows, uint64_t b_stride) noexcept {
    if (a == nullptr || b == nullptr || !a_stride || !b_stride || !a_rows || !b_rows) return true;
    const auto pa = reinterpret_cast<uintptr_t>(a);
    const auto pb = reinterpret_cast<uintptr_t>(b);
    return pa <= pb ? a_rows <= (pb - pa) / sizeof(uint16_t) / a_stride
                    : b_rows <= (pa - pb) / sizeof(uint16_t) / b_stride;
}

bool tp_norm_outputs_disjoint(const TpSumTarget& t) noexcept {
    auto separate = [&](const void* p, uint64_t rows, uint32_t stride) {
        return tp_bf16_views_disjoint(t.norm_output, t.rows, t.norm_output_row_stride,
                                      p, rows, stride);
    };
    return separate(t.ptr, t.rows, t.row_stride) &&
           separate(t.fusion_output, t.rows, t.output_row_stride) &&
           separate(t.residual, t.rows, t.residual_row_stride) &&
           separate(t.injection, t.rows, t.injection_row_stride) &&
           separate(t.norm_weight, t.hc, t.hidden) &&
           tp_bf16_views_disjoint(t.fusion_output, t.rows, t.output_row_stride,
                                  t.norm_weight, t.hc, t.hidden);
}

static bool tp_moe_inputs_disjoint(const TpSumTarget& t, const void* out,
                                   uint32_t out_stride) noexcept {
    const auto& m = t.moe_combine;
    const auto disjoint = [&](const void* input, uint32_t rows, uint64_t stride) {
        return tp_bf16_views_disjoint(out, t.rows, out_stride, input, rows, stride);
    };
    const uint32_t rows = static_cast<uint32_t>(t.rows);
    const uint64_t gate_stride = uint64_t{m.shared_gate_row_stride} * (m.gate_bf16 ? 1u : 2u);
    return disjoint(m.expert_output, m.expert_rows, m.expert_row_stride) &&
           disjoint(m.shared_output, rows, m.shared_row_stride) &&
           disjoint(m.shared_gate_weight, rows, gate_stride) &&
           disjoint(m.sel_weight, rows, 2u * m.top_k) &&
           disjoint(m.slot_row_of, rows, 2u * m.top_k);
}

static bool tp4_target_layout(const TpSumTarget& t) noexcept {
    if (t.dtype != ValueDType::BF16) return false;
    if (t.feature_count == 0u || (t.feature_count & 7u) != 0u) {
        return false;
    }
    const auto aligned16 = [](const void* p) noexcept {
        return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
    };
    if (t.moe_combine.active) {
        const auto& m = t.moe_combine;
        if (m.sel_weight == nullptr || m.slot_row_of == nullptr) return false;
        if (m.top_k == 0u || m.top_k > 16u) return false;
        if (m.include_experts) {
            if (!m.expert_rows || !aligned16(m.expert_output) || m.expert_row_stride < t.feature_count ||
                (m.expert_row_stride & 7u) != 0u) {
                return false;
            }
        }
        if ((m.shared_output == nullptr) != (m.shared_gate_weight == nullptr)) return false;
        if (m.shared_output != nullptr) {
            if (!aligned16(m.shared_output) || m.shared_row_stride < t.feature_count ||
                (m.shared_row_stride & 7u) != 0u || m.shared_gate_row_stride == 0u) {
                return false;
            }
        }
        if (t.rows > 1u) {
            const bool plain = t.fusion == TpCombineFusion::None;
            if (!tp_moe_inputs_disjoint(t, plain ? t.ptr : t.fusion_output,
                                       plain ? t.row_stride : t.output_row_stride) ||
                (t.fusion == TpCombineFusion::HyperApplyRmsNorm &&
                 !tp_moe_inputs_disjoint(t, t.norm_output, t.norm_output_row_stride)))
                return false;
        }
    } else {
        if (!aligned16(t.ptr) || t.row_stride < t.feature_count || (t.row_stride & 7u) != 0u) {
            return false;
        }
    }
    if (t.fusion == TpCombineFusion::None) {
        return aligned16(t.ptr) && t.row_stride >= t.feature_count && (t.row_stride & 7u) == 0u;
    }
    if (t.fusion == TpCombineFusion::ResidualAdd) {
        return aligned16(t.residual) && aligned16(t.fusion_output) &&
               t.residual_row_stride >= t.feature_count && (t.residual_row_stride & 7u) == 0u &&
               t.output_row_stride >= t.feature_count && (t.output_row_stride & 7u) == 0u;
    }
    if (t.fusion == TpCombineFusion::HyperApply ||
        t.fusion == TpCombineFusion::HyperApplyRmsNorm) {
        const uint64_t width = 4ull * t.hidden;
        if (t.hc != 4u || t.hidden != t.feature_count) return false;
        if (!aligned16(t.residual) || t.injection == nullptr || !aligned16(t.fusion_output)) {
            return false;
        }
        if (t.residual_row_stride < width || (t.residual_row_stride & 7u) != 0u ||
            t.injection_row_stride < 4u ||
            t.output_row_stride < width || (t.output_row_stride & 7u) != 0u) {
            return false;
        }
        if (t.fusion == TpCombineFusion::HyperApplyRmsNorm) {
            if (!aligned16(t.norm_weight) || !aligned16(t.norm_output) ||
                t.norm_output_row_stride < width || (t.norm_output_row_stride & 7u) != 0u) {
                return false;
            }
        }
        return true;
    }
    return false;
}

bool tp4_oneshot_target_eligible(const TpSumTarget& t) noexcept {
    return t.rows != 0u && t.rows <= 64u && t.feature_count <= 4096u && tp4_target_layout(t);
}

bool tp2_pair_moe_target_eligible(const TpSumTarget& t, std::size_t capacity) noexcept {
    return t.moe_combine.active &&
           (t.moe_combine.include_experts || t.moe_combine.shared_output != nullptr) &&
           tp4_twoshot_target_eligible(t, capacity) &&
           tp_moe_inputs_disjoint(t, t.ptr, t.row_stride);
}

bool tp4_twoshot_target_eligible(const TpSumTarget& t, std::size_t capacity) noexcept {
    if (t.rows <= 64u || t.rows > UINT32_MAX || !t.ptr ||
        (reinterpret_cast<uintptr_t>(t.ptr) & 15u) || (t.feature_count & 31u) ||
        t.row_stride < t.feature_count || (t.row_stride & 7u) ||
        !tp4_target_layout(t) || !tp_norm_outputs_disjoint(t)) return false;
    if (t.rows > capacity / sizeof(uint16_t) / t.row_stride ||
        (t.rows + 1u) / 2u > capacity / sizeof(float) / t.feature_count) return false;
    if (t.fusion == TpCombineFusion::None) return true;
    auto overlaps = [&](const void* p, uint64_t rows, uint32_t stride) {
        return !tp_bf16_views_disjoint(t.ptr, t.rows, t.row_stride, p, rows, stride);
    };
    return !overlaps(t.residual, t.rows, t.residual_row_stride) &&
           !overlaps(t.fusion_output, t.rows, t.output_row_stride) &&
           !overlaps(t.injection, t.rows, t.injection_row_stride) &&
           !overlaps(t.norm_weight, t.hc, t.hidden);
}

namespace {

bool value_used_elsewhere(const PrimitiveGraph& graph, ValueId value, uint32_t node_index) {
    for (uint32_t n = 0; n < graph.nodes.size(); ++n) {
        if (n == node_index) continue;
        for (const ValueId input : graph.nodes[n].inputs) {
            if (input.id == value.id) return true;
        }
    }
    for (const ValueId output : graph.external_outputs) {
        if (output.id == value.id) return true;
    }
    for (const PrimitiveValueView& view : graph.views) {
        if (view.base.id == value.id) return true;
    }
    return false;
}

void try_fuse_combine_consumer(const PrimitiveGraph& graph, const Program& program,
                               std::size_t consumer_dispatch, ValueId combine,
                               TpProgramSegment& segment) {
    if (consumer_dispatch >= program.dispatches.size()) return;
    const uint32_t consumer_index = program.dispatch_source_node[consumer_dispatch];
    if (consumer_index >= graph.nodes.size()) return;
    if (consumer_dispatch + 1 < program.dispatches.size() &&
        program.dispatch_source_node[consumer_dispatch + 1] == consumer_index) {
        return;
    }
    const ValueBinding* binding = program.find_value(combine);
    if (binding == nullptr || binding->dtype != ValueDType::BF16) return;
    if (value_used_elsewhere(graph, combine, consumer_index)) return;

    const PrimitiveGraphNode& consumer = graph.nodes[consumer_index];
    if (consumer.outputs.size() != 1u) return;
    const PrimitiveKind kind = primitive_kind_of(consumer.node);
    if (kind == PrimitiveKind::RESIDUAL_ADD && consumer.inputs.size() == 2u) {
        ValueId residual{};
        bool found = false;
        for (const ValueId input : consumer.inputs) {
            if (input.id != combine.id) {
                residual = input;
                found = true;
            }
        }
        if (!found) return;
        segment.fusion = TpCombineFusion::ResidualAdd;
        segment.fusion_residual = residual;
        segment.fusion_output = consumer.outputs[0];
    } else if (kind == PrimitiveKind::HYPER_APPLY && consumer.inputs.size() == 3u &&
               consumer.inputs[1].id == combine.id) {
        const auto& hn = std::get<HyperApplyNode>(consumer.node);
        if (hn.cvec_layer != UINT32_MAX && ::shelf::cvec::covers_host(hn.cvec_layer, hn.hidden)) {
            return;
        }
        segment.fusion = TpCombineFusion::HyperApply;
        segment.fusion_residual = consumer.inputs[0];
        segment.fusion_injection = consumer.inputs[2];
        segment.fusion_output = consumer.outputs[0];
        segment.dispatch_end = static_cast<uint32_t>(consumer_dispatch + 1u);
        const std::size_t norm_dispatch = consumer_dispatch + 1u;
        if (norm_dispatch < program.dispatches.size()) {
            const uint32_t norm_index = program.dispatch_source_node[norm_dispatch];
            const bool single_dispatch =
                norm_dispatch + 1u >= program.dispatches.size() ||
                program.dispatch_source_node[norm_dispatch + 1u] != norm_index;
            if (single_dispatch && norm_index < graph.nodes.size()) {
                const PrimitiveGraphNode& norm_node = graph.nodes[norm_index];
                const auto& d_norm = program.dispatches[norm_dispatch];
                if (norm_node.tp_combine == 0u &&
                    primitive_kind_of(norm_node.node) == PrimitiveKind::RMS_NORM &&
                    norm_node.inputs.size() == 1u && norm_node.outputs.size() == 1u &&
                    norm_node.inputs[0].id == consumer.outputs[0].id &&
                    norm_node.outputs[0].id != consumer.outputs[0].id &&
                    d_norm.kernel_id == KernelId::RMS_NORM &&
                    d_norm.input_count == 1u && d_norm.output_count == 1u &&
                    d_norm.input_slots[0] == consumer.outputs[0].id &&
                    d_norm.output_slots[0] == norm_node.outputs[0].id) {
                    const auto& rn = std::get<RmsNormNode>(norm_node.node);
                    const ValueBinding* norm_out = program.find_value(norm_node.outputs[0]);
                    if (rn.weight_mode == RmsNormWeightMode::ONE_PLUS &&
                        rn.group_size == binding->feature_count &&
                        rn.parameter_index != UINT32_MAX &&
                        norm_out != nullptr && norm_out->dtype == ValueDType::BF16 &&
                        norm_out->row_domain == ValueRowDomain::TOKEN_ROWS) {
                        segment.fusion = TpCombineFusion::HyperApplyRmsNorm;
                        segment.fusion_norm_dispatch = static_cast<uint32_t>(norm_dispatch);
                        segment.dispatch_end = static_cast<uint32_t>(norm_dispatch + 1u);
                    }
                }
            }
        }
        return;
    } else {
        return;
    }
    segment.dispatch_end = static_cast<uint32_t>(consumer_dispatch + 1u);
}

void try_bind_argmax_consumer(const Program& program,
                              uint32_t group_end, ValueId combine, TpProgramSegment& segment) {
    if (segment.combine_local_cols == 0u || group_end + 1u != program.dispatches.size()) return;
    const auto& binding = program.dispatches[group_end];
    if (binding.kernel_id != KernelId::SAMPLING || binding.input_count != 1u ||
        binding.output_count != 1u || binding.input_slots[0] != combine.id) return;
    const ValueId output{binding.output_slots[0]};
    if (program.find_value(output) == nullptr) return;
    segment.argmax_output = output;
    segment.argmax_dispatch = group_end;
}

bool is_sp_prefix_kernel(KernelId k) noexcept {
    switch (k) {
        case KernelId::LINEAR_BF16:
        case KernelId::LINEAR_INT8_W32:
        case KernelId::SILU:
        case KernelId::HYPER_MIX:
        case KernelId::HYPER_INJECT:
        case KernelId::RMS_NORM:
            return true;
        default:
            return false;
    }
}

bool is_external_output_id(const PrimitiveGraph& graph, uint32_t vid) noexcept {
    for (const ValueId out : graph.external_outputs) {
        if (out.id == vid) return true;
    }
    return false;
}

bool is_view_base_id(const PrimitiveGraph& graph, uint32_t vid) noexcept {
    for (const PrimitiveValueView& view : graph.views) {
        if (view.base.id == vid) return true;
    }
    return false;
}

bool is_aligned_bf16_token_binding(const ValueBinding* b, bool allow_external_out) noexcept {
    if (b == nullptr) return false;
    if (b->dtype != ValueDType::BF16 || b->row_domain != ValueRowDomain::TOKEN_ROWS) return false;
    if (b->storage != ValueStorage::WORKSPACE &&
        (!allow_external_out || b->storage != ValueStorage::EXTERNAL_OUTPUT)) {
        return false;
    }
    return b->feature_count != 0u && (b->feature_count & 7u) == 0u &&
           b->row_stride >= b->feature_count && (b->row_stride & 7u) == 0u;
}

bool try_plan_sp_window(const PrimitiveGraph& graph, const Program& program,
                        const TpProgramSegment& prev_seg, const TpProgramSegment& seg,
                        uint32_t& sp_prefix_end, ValueId& gather_value,
                        bool& carries_sharded_residual) {
    sp_prefix_end = 0u;
    gather_value = ValueId{};
    carries_sharded_residual = false;

    if (prev_seg.barrier_after != TpBarrierKind::SumHidden ||
        prev_seg.combine_local_cols != 0u ||
        prev_seg.fusion != TpCombineFusion::HyperApplyRmsNorm ||
        prev_seg.fusion_norm_dispatch >= program.dispatches.size()) {
        return false;
    }
    const auto* prev_comb = program.find_value(prev_seg.combine_value);
    const auto* hyper_b = program.find_value(prev_seg.fusion_output);
    const auto& norm_d = program.dispatches[prev_seg.fusion_norm_dispatch];
    if (norm_d.output_count != 1u) return false;
    const ValueId normed_id{norm_d.output_slots[0]};
    const auto* normed_b = program.find_value(normed_id);
    if (!is_aligned_bf16_token_binding(prev_comb, false) ||
        !is_aligned_bf16_token_binding(hyper_b, false) ||
        !is_aligned_bf16_token_binding(normed_b, false)) {
        return false;
    }
    if (is_external_output_id(graph, prev_seg.fusion_output.id) ||
        is_view_base_id(graph, prev_seg.fusion_output.id) ||
        is_external_output_id(graph, normed_id.id) ||
        is_view_base_id(graph, normed_id.id)) {
        return false;
    }

    const uint32_t seg_limit = seg.barrier_after != TpBarrierKind::None ? seg.producer_end : seg.dispatch_end;
    if (seg.dispatch_begin >= seg_limit || seg_limit > program.dispatches.size()) return false;

    uint32_t mix_d = UINT32_MAX;
    const uint32_t scan_limit = std::min(seg_limit, seg.dispatch_begin + 8u);
    for (uint32_t d = seg.dispatch_begin; d < scan_limit; ++d) {
        const auto& b = program.dispatches[d];
        if (!is_sp_prefix_kernel(b.kernel_id)) return false;
        if (b.kernel_id == KernelId::HYPER_MIX) {
            mix_d = d;
            break;
        }
    }
    if (mix_d == UINT32_MAX) return false;
    const auto& mix_b = program.dispatches[mix_d];
    if (mix_b.output_count != 1u) return false;
    const ValueId mixed_id{mix_b.output_slots[0]};
    const auto* mixed_b = program.find_value(mixed_id);
    if (!is_aligned_bf16_token_binding(mixed_b, true)) return false;

    uint32_t end_d = mix_d + 1u;
    ValueId inject_id{};
    if (end_d < seg_limit && program.dispatches[end_d].kernel_id == KernelId::HYPER_INJECT) {
        const auto& inj_b = program.dispatches[end_d];
        if (inj_b.output_count != 1u) return false;
        inject_id = ValueId{inj_b.output_slots[0]};
        ++end_d;
    }

    std::vector<uint32_t> sharded_ids;
    sharded_ids.reserve(12u);
    auto add_sharded = [&](uint32_t vid) {
        if (std::find(sharded_ids.begin(), sharded_ids.end(), vid) == sharded_ids.end()) {
            sharded_ids.push_back(vid);
        }
    };
    add_sharded(prev_seg.fusion_output.id);
    add_sharded(normed_id.id);

    for (uint32_t d = seg.dispatch_begin; d < end_d; ++d) {
        const auto& b = program.dispatches[d];
        if (!is_sp_prefix_kernel(b.kernel_id)) return false;
        for (uint32_t i = 0u; i < b.input_count; ++i) {
            const uint32_t in_id = b.input_slots[i];
            const auto* ib = program.find_value(ValueId{in_id});
            if (ib == nullptr || ib->row_domain != ValueRowDomain::TOKEN_ROWS ||
                ib->storage != ValueStorage::WORKSPACE) {
                return false;
            }
            if (std::find(sharded_ids.begin(), sharded_ids.end(), in_id) == sharded_ids.end()) {
                return false;
            }
        }
        for (uint32_t o = 0u; o < b.output_count; ++o) {
            const uint32_t out_id = b.output_slots[o];
            const auto* ob = program.find_value(ValueId{out_id});
            const bool is_mixed = out_id == mixed_id.id;
            if (ob == nullptr || ob->row_domain != ValueRowDomain::TOKEN_ROWS) return false;
            if (ob->storage != ValueStorage::WORKSPACE &&
                (!is_mixed || ob->storage != ValueStorage::EXTERNAL_OUTPUT)) {
                return false;
            }
            if (!is_mixed) add_sharded(out_id);
        }
    }

    const bool seg_can_consume_sharded =
        seg.barrier_after == TpBarrierKind::SumHidden &&
        seg.combine_local_cols == 0u &&
        (seg.fusion == TpCombineFusion::HyperApply ||
         seg.fusion == TpCombineFusion::HyperApplyRmsNorm) &&
        seg.producer_end < program.dispatches.size() &&
        is_aligned_bf16_token_binding(program.find_value(seg.combine_value), false) &&
        is_aligned_bf16_token_binding(program.find_value(seg.fusion_output), true);

    bool residual_consumed_by_seg = false;
    for (const uint32_t vid : sharded_ids) {
        if (is_external_output_id(graph, vid) || is_view_base_id(graph, vid)) {
            return false;
        }
    }

    for (uint32_t d = 0u; d < program.dispatches.size(); ++d) {
        if (d == prev_seg.fusion_norm_dispatch) continue;
        if (d >= seg.dispatch_begin && d < end_d) continue;
        const auto& b = program.dispatches[d];
        for (uint32_t i = 0u; i < b.input_count; ++i) {
            const uint32_t in_id = b.input_slots[i];
            if (std::find(sharded_ids.begin(), sharded_ids.end(), in_id) == sharded_ids.end()) {
                continue;
            }
            const bool is_seg_apply =
                seg_can_consume_sharded && d == seg.producer_end &&
                ((in_id == prev_seg.fusion_output.id && seg.fusion_residual.id == in_id) ||
                 (inject_id.id != 0u && in_id == inject_id.id && seg.fusion_injection.id == in_id));
            if (!is_seg_apply) return false;
            if (in_id == prev_seg.fusion_output.id) residual_consumed_by_seg = true;
        }
    }

    if (inject_id.id != 0u && !residual_consumed_by_seg) return false;
    sp_prefix_end = end_d;
    gather_value = mixed_id;
    carries_sharded_residual = residual_consumed_by_seg;
    return true;
}

void plan_tp2_sequence_parallel(const PrimitiveGraph& graph, const Program& program,
                                TpExecutionSchedule& schedule) {
    const std::size_t n = schedule.segments.size();
    bool currently_in_sp = false;
    for (std::size_t s = 0u; s < n; ++s) {
        auto& seg = schedule.segments[s];
        uint32_t sp_end = 0u;
        ValueId gather_val{};
        bool carries = false;
        const bool can_enter =
            (s + 1u < n) &&
            try_plan_sp_window(graph, program, seg, schedule.segments[s + 1u],
                               sp_end, gather_val, carries);
        if (can_enter) {
            seg.sp_reduce_scatter = true;
            seg.sp_exit_allgather = false;
            auto& next = schedule.segments[s + 1u];
            next.sp_in = true;
            next.sp_prefix_end = sp_end;
            next.sp_gather_value = gather_val;
            schedule.sp_enabled = true;
            currently_in_sp = carries;
        } else if (currently_in_sp) {
            seg.sp_reduce_scatter = true;
            seg.sp_exit_allgather = true;
            currently_in_sp = false;
        }
    }
}

}  // namespace

Result<TpExecutionSchedule> build_tp_execution_schedule(
    const PrimitiveGraph& graph,
    const Program& program,
    std::uint32_t tp_size) {
    if (program.dispatch_source_node.size() != program.dispatches.size()) {
        return Status::invalid_argument(
            "dispatch source node map does not match dispatches", __FILE__, __LINE__);
    }

    TpExecutionSchedule schedule;
    TpProgramSegment current;
    current.dispatch_begin = 0;

    std::size_t i = 0;
    while (i < program.dispatches.size()) {
        const uint32_t node_index = program.dispatch_source_node[i];
        std::size_t group_end = i + 1;
        while (group_end < program.dispatches.size() &&
               program.dispatch_source_node[group_end] == node_index) {
            ++group_end;
        }
        if (node_index >= graph.nodes.size()) {
            return Status::invalid_argument(
                "dispatch source node index out of range", __FILE__, __LINE__);
        }
        const PrimitiveGraphNode& node = graph.nodes[node_index];
        if (node.tp_combine != 0) {
            if (node.outputs.empty()) {
                return Status::invalid_argument(
                    "tp_combine node has no output value", __FILE__, __LINE__);
            }
            const ValueId combine = node.outputs[0];
            const auto* value = program.find_value(combine);
            if (value == nullptr) {
                return Status::invalid_argument(
                    "tp_combine output value is not bound in the program",
                    __FILE__, __LINE__);
            }
            current.dispatch_end = static_cast<uint32_t>(group_end);
            current.producer_end = static_cast<uint32_t>(group_end);
            current.barrier_after = TpBarrierKind::SumHidden;
            current.combine_value = combine;
            current.combine_local_cols = node.tp_combine_local_cols;
            try_fuse_combine_consumer(graph, program, group_end, combine, current);
            if (node.tp_combine_local_cols == 0u &&
                group_end == i + 1u &&
                primitive_kind_of(node.node) == PrimitiveKind::MOE_COMBINE &&
                program.dispatches[i].kernel_id == KernelId::MOE_COMBINE &&
                value->dtype == ValueDType::BF16) {
                current.producer_moe_combine_dispatch = static_cast<uint32_t>(i);
                if (i > current.dispatch_begin) {
                    const std::size_t prev_d = i - 1u;
                    const uint32_t prev_node_idx = program.dispatch_source_node[prev_d];
                    const bool prev_single =
                        prev_d == 0u || program.dispatch_source_node[prev_d - 1u] != prev_node_idx;
                    if (prev_single && prev_node_idx < graph.nodes.size() &&
                        program.dispatches[prev_d].kernel_id == KernelId::SIGMOID) {
                        const PrimitiveGraphNode& sig_node = graph.nodes[prev_node_idx];
                        if (sig_node.tp_combine == 0u &&
                            primitive_kind_of(sig_node.node) == PrimitiveKind::SIGMOID &&
                            sig_node.inputs.size() == 1u && sig_node.outputs.size() == 1u &&
                            node.inputs.size() == 3u &&
                            sig_node.outputs[0].id == node.inputs[2].id &&
                            !value_used_elsewhere(graph, sig_node.outputs[0], node_index)) {
                            current.producer_moe_sigmoid_dispatch = static_cast<uint32_t>(prev_d);
                        }
                    }
                }
            }
            const uint32_t next_begin = current.dispatch_end;
            const bool tp_reduce = node.tp_combine != 0u && tp_size != 1u;
            if (tp_reduce && tp_size > 1u && current.combine_local_cols != 0u &&
                static_cast<uint64_t>(current.combine_local_cols) * tp_size == value->feature_count) {
                try_bind_argmax_consumer(program, group_end, combine, current);
            }
            if (tp_reduce) {
                schedule.segments.push_back(current);
                current = TpProgramSegment{};
                current.dispatch_begin = next_begin;
                i = next_begin;
                continue;
            } else {
                current.barrier_after = TpBarrierKind::None;
                current.combine_value = ValueId{};
                current.combine_local_cols = 0;
                current.fusion = TpCombineFusion::None;
                current.fusion_norm_dispatch = UINT32_MAX;
                current.producer_moe_combine_dispatch = UINT32_MAX;
                current.producer_moe_sigmoid_dispatch = UINT32_MAX;
            }
        }
        i = group_end;
    }

    if (current.dispatch_begin < program.dispatches.size()) {
        current.dispatch_end = static_cast<uint32_t>(program.dispatches.size());
        schedule.segments.push_back(current);
    }
    if (tp_size == 2u) {
        plan_tp2_sequence_parallel(graph, program, schedule);
    }
    return schedule;
}

}  // namespace shelf::runtime
