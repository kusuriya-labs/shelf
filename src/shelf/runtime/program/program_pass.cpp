#include <shelf/runtime/program/program_pass.h>
#include <shelf/quantization/weight_format.h>
#include <algorithm>
#include <cstdint>
#include <unordered_map>

namespace shelf::runtime {

namespace {

bool is_linear_kernel(KernelId k) noexcept {
    switch (k) {
        case KernelId::LINEAR_BF16:
        case KernelId::LINEAR_BF16_GROUPED:
        case KernelId::LINEAR_FP8_FINEGRAINED:
        case KernelId::LINEAR_FP8_FINEGRAINED_GROUPED:
        case KernelId::LINEAR_FP8_PTPC:
        case KernelId::LINEAR_MXFP4_W4A8:
        case KernelId::LINEAR_MXFP4_W4A8_GROUPED:
        case KernelId::LINEAR_EXL3_INT8:
        case KernelId::LINEAR_EXL3_INT8_GROUPED:
        case KernelId::LINEAR_INT8_W32:
            return true;
        default:
            return false;
    }
}

bool is_workspace_binding(const Program& program, uint32_t value_id) noexcept {
    const ValueBinding* b = program.find_value(ValueId{value_id});
    if (b == nullptr) return false;
    return b->storage == ValueStorage::WORKSPACE || b->storage == ValueStorage::WORKSPACE_VIEW;
}

bool quant_linear_pair_matches(const DispatchBinding& quant,
                               const DispatchBinding& linear,
                               KernelId expected_quant,
                               KernelId expected_linear) noexcept {
    if (quant.kernel_id != expected_quant || linear.kernel_id != expected_linear) {
        return false;
    }
    if (quant.input_count != 1u || linear.input_count != 0u || linear.output_count != 1u) {
        return false;
    }
    if (quant.workspace_slot == kNoWorkspace || quant.workspace_slot != linear.workspace_slot) {
        return false;
    }
    return true;
}

uint64_t fnv1a_mix(uint64_t h, uint64_t v) noexcept {
    h ^= v;
    h *= 1099511628211ull;
    return h;
}

}

Status QuantLoweringPass::run(Program& program, const ProgramPassContext& ctx,
                              ProgramPassMetrics& metrics) const {
    for (const auto& d : program.dispatches) {
        if (!is_linear_kernel(d.kernel_id)) continue;
        if (d.weight_index == kNoWeight) continue;
        if (d.weight_index >= ctx.weights.count) {
            return Status::invalid_argument(
                "quant_lowering: weight_index out of range", __FILE__, __LINE__);
        }
        const WeightSlot& w = ctx.weights.slots[d.weight_index];
        const auto& traits = quantization::format_traits(w.format);
        (void)traits;
        ++metrics.quant_dispatches_checked;
    }
    return Status::make_ok();
}

Status GenericFusionPass::run(Program& program, const ProgramPassContext&,
                              ProgramPassMetrics& metrics) const {
    auto& dispatches = program.dispatches;
    const size_t n = dispatches.size();

    std::unordered_map<uint32_t, size_t> last_use;
    last_use.reserve(program.values.size() * 2u + 16u);
    for (size_t i = 0; i < n; ++i) {
        const auto& d = dispatches[i];
        for (uint32_t k = 0; k < d.input_count && k < kMaxIoSlots; ++k) {
            last_use[d.input_slots[k]] = i;
        }
    }

    auto value_dead_after = [&](uint32_t slot, size_t consumer_idx) noexcept -> bool {
        const auto it = last_use.find(slot);
        return it == last_use.end() || it->second <= consumer_idx;
    };

    for (size_t i = 0; i < n; ++i) {
        auto& cur = dispatches[i];
        cur.prematched_fusion = DispatchFusionKind::NONE;
        cur.prematched_fusion_span = 0u;
        cur.prematched_fusion_validated = true;

        if (i + 3u < n &&
            cur.kernel_id == KernelId::RESIDUAL_ADD &&
            cur.input_count == 2u && cur.output_count == 1u) {
            const auto& norm = dispatches[i + 1u];
            const auto& quant = dispatches[i + 2u];
            const auto& linear = dispatches[i + 3u];
            if (norm.kernel_id == KernelId::RMS_NORM &&
                norm.input_count == 1u && norm.output_count == 1u &&
                cur.output_slots[0] == norm.input_slots[0] &&
                norm.output_slots[0] == quant.input_slots[0] &&
                is_workspace_binding(program, norm.output_slots[0]) &&
                value_dead_after(norm.output_slots[0], i + 2u)) {
                if (quant_linear_pair_matches(
                        quant, linear,
                        KernelId::ACTIVATION_QUANTIZE_FP8_FINEGRAINED,
                        KernelId::LINEAR_FP8_FINEGRAINED)) {
                    cur.prematched_fusion = DispatchFusionKind::RESIDUAL_RMS_NORM_FP8_QUANT;
                    cur.prematched_fusion_span = 3u;
                    ++metrics.fusion_candidates_found;
                    continue;
                }
                if (quant_linear_pair_matches(
                        quant, linear,
                        KernelId::ACTIVATION_QUANTIZE_MXFP4_ROWREF,
                        KernelId::LINEAR_MXFP4_W4A8)) {
                    cur.prematched_fusion = DispatchFusionKind::RESIDUAL_RMS_NORM_MXFP4_QUANT;
                    cur.prematched_fusion_span = 3u;
                    ++metrics.fusion_candidates_found;
                    continue;
                }
            }
        }

        if (i + 2u < n &&
            cur.kernel_id == KernelId::RMS_NORM &&
            cur.input_count == 1u && cur.output_count == 1u) {
            const auto& quant = dispatches[i + 1u];
            const auto& linear = dispatches[i + 2u];
            if (cur.output_slots[0] == quant.input_slots[0] &&
                is_workspace_binding(program, cur.output_slots[0]) &&
                value_dead_after(cur.output_slots[0], i + 1u)) {
                if (quant_linear_pair_matches(
                        quant, linear,
                        KernelId::ACTIVATION_QUANTIZE_FP8_FINEGRAINED,
                        KernelId::LINEAR_FP8_FINEGRAINED)) {
                    cur.prematched_fusion = DispatchFusionKind::RMS_NORM_FP8_QUANT;
                    cur.prematched_fusion_span = 2u;
                    ++metrics.fusion_candidates_found;
                    continue;
                }
                if (quant_linear_pair_matches(
                        quant, linear,
                        KernelId::ACTIVATION_QUANTIZE_MXFP4_ROWREF,
                        KernelId::LINEAR_MXFP4_W4A8)) {
                    cur.prematched_fusion = DispatchFusionKind::RMS_NORM_MXFP4_QUANT;
                    cur.prematched_fusion_span = 2u;
                    ++metrics.fusion_candidates_found;
                    continue;
                }
            }
        }

        if (i + 2u < n &&
            cur.kernel_id == KernelId::SWIGLU &&
            cur.input_count == 2u && cur.output_count == 1u) {
            const auto& quant = dispatches[i + 1u];
            const auto& linear = dispatches[i + 2u];
            if (cur.output_slots[0] == quant.input_slots[0] &&
                is_workspace_binding(program, cur.output_slots[0]) &&
                value_dead_after(cur.output_slots[0], i + 1u)) {
                if (quant_linear_pair_matches(
                        quant, linear,
                        KernelId::ACTIVATION_QUANTIZE_FP8_FINEGRAINED,
                        KernelId::LINEAR_FP8_FINEGRAINED)) {
                    cur.prematched_fusion = DispatchFusionKind::SWIGLU_FP8_QUANT;
                    cur.prematched_fusion_span = 2u;
                    ++metrics.fusion_candidates_found;
                    continue;
                }
                if (quant_linear_pair_matches(
                        quant, linear,
                        KernelId::ACTIVATION_QUANTIZE_MXFP4_ROWREF,
                        KernelId::LINEAR_MXFP4_W4A8)) {
                    cur.prematched_fusion = DispatchFusionKind::SWIGLU_MXFP4_QUANT;
                    cur.prematched_fusion_span = 2u;
                    ++metrics.fusion_candidates_found;
                    continue;
                }
            }
        }

        if (i + 2u < n &&
            cur.kernel_id == KernelId::SILU &&
            cur.input_count == 1u && cur.output_count == 1u) {
            const auto& quant = dispatches[i + 1u];
            const auto& linear = dispatches[i + 2u];
            if (cur.output_slots[0] == quant.input_slots[0] &&
                is_workspace_binding(program, cur.output_slots[0]) &&
                value_dead_after(cur.output_slots[0], i + 1u) &&
                quant_linear_pair_matches(
                    quant, linear,
                    KernelId::ACTIVATION_QUANTIZE_FP8_FINEGRAINED,
                    KernelId::LINEAR_FP8_FINEGRAINED)) {
                cur.prematched_fusion = DispatchFusionKind::SILU_FP8_QUANT;
                cur.prematched_fusion_span = 2u;
                ++metrics.fusion_candidates_found;
                continue;
            }
        }
    }
    return Status::make_ok();
}

Status WorkspacePlanningPass::run(Program& program, const ProgramPassContext&,
                                  ProgramPassMetrics& metrics) const {
    Status v = program.validate();
    if (!v.ok()) return v;
    uint64_t fp = 14695981039346656037ull;
    fp = fnv1a_mix(fp, static_cast<uint64_t>(program.row_bucket));
    fp = fnv1a_mix(fp, static_cast<uint64_t>(program.execution_class));
    fp = fnv1a_mix(fp, program.workspace.total_bytes);
    fp = fnv1a_mix(fp, program.workspace.ranges.size());
    fp = fnv1a_mix(fp, program.plan_scratch_slot);
    fp = fnv1a_mix(fp, program.dispatches.size());
    for (const auto& d : program.dispatches) {
        fp = fnv1a_mix(fp, static_cast<uint64_t>(d.kernel_id));
        fp = fnv1a_mix(fp, d.weight_index);
        fp = fnv1a_mix(fp, static_cast<uint64_t>(d.prematched_fusion));
        fp = fnv1a_mix(fp, static_cast<uint64_t>(d.prematched_fusion_span));
    }
    metrics.layout_fingerprint = fp;
    return Status::make_ok();
}

void ProgramPassPipeline::add_pass(std::unique_ptr<IProgramPass> pass) {
    if (!pass) return;
    Entry e;
    e.ref = pass.get();
    e.owned = std::move(pass);
    passes_.push_back(std::move(e));
}

void ProgramPassPipeline::add_external_pass(const IProgramPass* pass) {
    if (!pass) return;
    Entry e;
    e.ref = pass;
    passes_.push_back(std::move(e));
}

Status ProgramPassPipeline::run(Program& program, const ProgramPassContext& ctx,
                                ProgramPassMetrics* out_metrics) const {
    ProgramPassMetrics local_metrics{};
    for (const auto& entry : passes_) {
        if (!entry.ref) continue;
        Status st = entry.ref->run(program, ctx, local_metrics);
        if (!st.ok()) return st;
        ++local_metrics.passes_run;
    }
    if (out_metrics != nullptr) {
        *out_metrics = local_metrics;
    }
    return Status::make_ok();
}

ProgramPassPipeline make_default_program_pass_pipeline(
    const std::vector<const IProgramPass*>* model_passes) {
    ProgramPassPipeline pipeline;
    pipeline.add_pass(std::make_unique<QuantLoweringPass>());
    pipeline.add_pass(std::make_unique<GenericFusionPass>());
    if (model_passes != nullptr) {
        for (const IProgramPass* pass : *model_passes) {
            pipeline.add_external_pass(pass);
        }
    }
    pipeline.add_pass(std::make_unique<WorkspacePlanningPass>());
    return pipeline;
}

}
