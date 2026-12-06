#include <shelf/quantization/weight_format.h>
#include <shelf/runtime/program/program.h>
#include <shelf/runtime/program/program_pass.h>

#include <array>
#include <cstdio>
#include <vector>

namespace rt = shelf::runtime;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool condition, const char* message) {
    if (condition) {
        ++g_passed;
    } else {
        ++g_failed;
        std::printf("FAIL: %s\n", message);
    }
}

class RecordingPass final : public rt::IProgramPass {
public:
    const char* name() const noexcept override { return "recording_pass"; }

    shelf::Status run(rt::Program& program,
                      const rt::ProgramPassContext& ctx,
                      rt::ProgramPassMetrics& metrics) const override {
        ++invocations;
        saw_graph = (ctx.graph != nullptr);
        saw_options = (ctx.options != nullptr);
        dispatches_seen = program.dispatches.size();
        if (!program.dispatches.empty()) {
            program.dispatches[0].flags |= 0x4000u;
        }
        (void)metrics;
        return shelf::Status::make_ok();
    }

    mutable uint32_t invocations = 0u;
    mutable bool saw_graph = false;
    mutable bool saw_options = false;
    mutable size_t dispatches_seen = 0u;
};

class FailingPass final : public rt::IProgramPass {
public:
    const char* name() const noexcept override { return "failing_pass"; }

    shelf::Status run(rt::Program&,
                      const rt::ProgramPassContext&,
                      rt::ProgramPassMetrics&) const override {
        return shelf::Status::invalid_argument("injected pass failure", __FILE__, __LINE__);
    }
};

rt::PrimitiveGraph make_two_linear_graph(bool with_silu) {
    rt::PrimitiveGraph graph;
    const auto input =
        graph.alloc_value(128, rt::ValueDType::BF16, rt::ValueRowDomain::TOKEN_ROWS);
    const auto lin0_out =
        graph.alloc_value(128, rt::ValueDType::BF16, rt::ValueRowDomain::TOKEN_ROWS);
    const auto lin1_out =
        graph.alloc_value(128, rt::ValueDType::BF16, rt::ValueRowDomain::TOKEN_ROWS);

    graph.external_inputs.push_back(input);
    graph.external_outputs.push_back(lin1_out);

    const rt::MatrixwiseShapeKey shape{.output_features = 128, .input_features = 128};
    const uint32_t w0 = graph.register_weight(shape);
    const uint32_t w1 = graph.register_weight(shape);

    {
        rt::LinearNode node{};
        node.shape = shape;
        node.weight_index = w0;
        node.out_dtype = rt::ValueDType::BF16;
        auto& gn = graph.add_node(node);
        gn.inputs = {input};
        gn.outputs = {lin0_out};
    }

    rt::ValueId second_input = lin0_out;
    if (with_silu) {
        const auto silu_out =
            graph.alloc_value(128, rt::ValueDType::BF16, rt::ValueRowDomain::TOKEN_ROWS);
        rt::SiLUNode node{};
        node.shape = rt::RowwiseShapeKey{128};
        auto& gn = graph.add_node(node);
        gn.inputs = {lin0_out};
        gn.outputs = {silu_out};
        second_input = silu_out;
    }

    {
        rt::LinearNode node{};
        node.shape = shape;
        node.weight_index = w1;
        node.out_dtype = rt::ValueDType::BF16;
        auto& gn = graph.add_node(node);
        gn.inputs = {second_input};
        gn.outputs = {lin1_out};
    }

    return graph;
}

}

int main() {
    {
        const auto pipeline = rt::make_default_program_pass_pipeline(nullptr);
        check(pipeline.pass_count() == 3u, "default pipeline has 3 built-in passes");
    }

    const rt::PrimitiveGraph graph_silu = make_two_linear_graph(true);
    const rt::PrimitiveGraph graph_plain = make_two_linear_graph(false);
    check(rt::validate_primitive_graph(graph_silu).ok(), "graph_silu validates");
    check(rt::validate_primitive_graph(graph_plain).ok(), "graph_plain validates");

    std::array<rt::WeightSlot, 2> weights{};
    for (auto& w : weights) {
        w.rows = 128u;
        w.cols = 128u;
        w.k_padded = 128u;
        w.format = shelf::quantization::WeightFormat::Fp8Block128;
        w.compute = shelf::quantization::ComputePolicy::W8A8AccumF32;
    }
    const rt::WeightTableView weight_view{weights.data(), weights.size()};

    rt::ProgramBuildOptions opts{};
    opts.validate_workspace = true;
    opts.max_token_rows = 16u;
    opts.max_output_rows = 16u;

    auto prog_a = rt::build_program(
        graph_silu, weight_view, rt::RowBucket::R16, rt::ExecutionClass::DECODE, opts);
    auto prog_b = rt::build_program(
        graph_silu, weight_view, rt::RowBucket::R16, rt::ExecutionClass::DECODE, opts);
    auto prog_c = rt::build_program(
        graph_plain, weight_view, rt::RowBucket::R16, rt::ExecutionClass::DECODE, opts);

    check(prog_a.ok(), "prog_a build ok");
    check(prog_b.ok(), "prog_b build ok");
    check(prog_c.ok(), "prog_c build ok");

    if (prog_a.ok() && prog_b.ok() && prog_c.ok()) {
        check(prog_a.value().layout_fingerprint != 0u, "fingerprint is non-zero");
        check(prog_a.value().layout_fingerprint == prog_b.value().layout_fingerprint,
              "fingerprint is deterministic");
        check(prog_a.value().layout_fingerprint != prog_c.value().layout_fingerprint,
              "different graphs yield different fingerprints");

        rt::ProgramPassContext ctx{};
        ctx.graph = &graph_silu;
        ctx.weights = weight_view;
        ctx.options = &opts;

        const auto pipeline = rt::make_default_program_pass_pipeline(nullptr);
        rt::ProgramPassMetrics metrics{};
        rt::Program copy = prog_a.value();
        check(pipeline.run(copy, ctx, &metrics).ok(), "pipeline run ok");
        check(metrics.passes_run == 3u, "all 3 passes ran");
        check(metrics.quant_dispatches_checked == 2u, "2 linear dispatches checked");
        check(metrics.fusion_candidates_found >= 1u,
              "silu + activation quant fusion candidate detected");
        check(metrics.layout_fingerprint == prog_a.value().layout_fingerprint,
              "pipeline fingerprint matches build_program");
    }

    {
        RecordingPass custom_pass;
        std::vector<const rt::IProgramPass*> custom_list = {&custom_pass};
        rt::ProgramBuildOptions custom_opts = opts;
        custom_opts.custom_passes = &custom_list;

        auto prog_custom = rt::build_program(
            graph_silu, weight_view, rt::RowBucket::R16, rt::ExecutionClass::DECODE, custom_opts);
        check(prog_custom.ok(), "custom pass build ok");
        check(custom_pass.invocations == 1u, "custom pass ran exactly once");
        check(custom_pass.saw_graph, "custom pass received graph");
        check(custom_pass.saw_options, "custom pass received options");
        check(custom_pass.dispatches_seen > 0u, "custom pass saw lowered dispatches");
        if (prog_custom.ok() && !prog_custom.value().dispatches.empty()) {
            check((prog_custom.value().dispatches[0].flags & 0x4000u) != 0u,
                  "custom pass mutation persisted on Program");
        }
    }

    {
        FailingPass fail_pass;
        std::vector<const rt::IProgramPass*> custom_list = {&fail_pass};
        rt::ProgramBuildOptions fail_opts = opts;
        fail_opts.custom_passes = &custom_list;

        auto prog_fail = rt::build_program(
            graph_silu, weight_view, rt::RowBucket::R16, rt::ExecutionClass::DECODE, fail_opts);
        check(!prog_fail.ok(), "failing custom pass aborts build_program");
    }

    std::printf("test_program_pass: passed=%d failed=%d\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
