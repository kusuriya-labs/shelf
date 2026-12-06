#pragma once
#include <shelf/core/status.h>
#include <shelf/runtime/program/program.h>
#include <cstdint>
#include <memory>
#include <vector>

namespace shelf::runtime {

struct ProgramPassContext {
    const PrimitiveGraph* graph = nullptr;
    WeightTableView weights{};
    const ProgramBuildOptions* options = nullptr;
};

struct ProgramPassMetrics {
    uint32_t passes_run = 0;
    uint32_t quant_dispatches_checked = 0;
    uint32_t fusion_candidates_found = 0;
    uint64_t layout_fingerprint = 0;
};

class IProgramPass {
public:
    virtual ~IProgramPass() = default;
    virtual const char* name() const noexcept = 0;
    virtual Status run(Program& program, const ProgramPassContext& ctx,
                       ProgramPassMetrics& metrics) const = 0;
};

class QuantLoweringPass final : public IProgramPass {
public:
    const char* name() const noexcept override { return "quant_lowering"; }
    Status run(Program& program, const ProgramPassContext& ctx,
               ProgramPassMetrics& metrics) const override;
};

class GenericFusionPass final : public IProgramPass {
public:
    const char* name() const noexcept override { return "generic_fusion"; }
    Status run(Program& program, const ProgramPassContext& ctx,
               ProgramPassMetrics& metrics) const override;
};

class WorkspacePlanningPass final : public IProgramPass {
public:
    const char* name() const noexcept override { return "workspace_planning"; }
    Status run(Program& program, const ProgramPassContext& ctx,
               ProgramPassMetrics& metrics) const override;
};

class ProgramPassPipeline {
public:
    void add_pass(std::unique_ptr<IProgramPass> pass);
    void add_external_pass(const IProgramPass* pass);
    Status run(Program& program, const ProgramPassContext& ctx,
               ProgramPassMetrics* out_metrics = nullptr) const;
    size_t pass_count() const noexcept { return passes_.size(); }

private:
    struct Entry {
        std::unique_ptr<IProgramPass> owned;
        const IProgramPass* ref = nullptr;
    };
    std::vector<Entry> passes_;
};

ProgramPassPipeline make_default_program_pass_pipeline(
    const std::vector<const IProgramPass*>* model_passes = nullptr);

}
