#include <shelf/runtime/program/program_pass.h>
#include <shelf/quantization/weight_format.h>
#include <cstdint>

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

bool is_quant_producer_candidate(KernelId k) noexcept {
    switch (k) {
        case KernelId::RMS_NORM:
        case KernelId::RESIDUAL_ADD:
        case KernelId::SWIGLU:
        case KernelId::SILU:
            return true;
        default:
            return false;
    }
}

bool is_activation_quant_kernel(KernelId k) noexcept {
    switch (k) {
        case KernelId::ACTIVATION_QUANTIZE_FP8_FINEGRAINED:
        case KernelId::ACTIVATION_QUANTIZE_FP8_PERTOKEN:
        case KernelId::ACTIVATION_QUANTIZE_MXFP4_ROWREF:
            return true;
        default:
            return false;
    }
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
    const auto& dispatches = program.dispatches;
    for (size_t i = 0; i + 1 < dispatches.size(); ++i) {
        const auto& cur = dispatches[i];
        const auto& next = dispatches[i + 1];
        if (!is_quant_producer_candidate(cur.kernel_id)) continue;
        if (!is_activation_quant_kernel(next.kernel_id)) continue;
        if (cur.output_count == 0 || next.input_count == 0) continue;
        if (cur.output_slots[0] == next.input_slots[0]) {
            ++metrics.fusion_candidates_found;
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
