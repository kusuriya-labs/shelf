#include <shelf/runtime/program/program.h>
#include <shelf/runtime/program/program_pass.h>
#include <shelf/quantization/quantization_types.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace rt = shelf::runtime;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

rt::Program build_valid_swiglu_fp8_program() {
    rt::PrimitiveGraph g;
    const auto input = g.alloc_value(64u, rt::ValueDType::BF16, rt::ValueRowDomain::TOKEN_ROWS);
    const auto gate = g.alloc_value(64u, rt::ValueDType::BF16, rt::ValueRowDomain::TOKEN_ROWS);
    const auto up = g.alloc_value(64u, rt::ValueDType::BF16, rt::ValueRowDomain::TOKEN_ROWS);
    const auto swiglu_out = g.alloc_value(64u, rt::ValueDType::BF16, rt::ValueRowDomain::TOKEN_ROWS);
    const auto out = g.alloc_value(64u, rt::ValueDType::BF16, rt::ValueRowDomain::TOKEN_ROWS);
    g.external_inputs.push_back(input);
    g.external_outputs.push_back(out);

    const rt::MatrixwiseShapeKey shape{64u, 64u};
    const uint32_t w_gate = g.register_weight(shape);
    const uint32_t w_up = g.register_weight(shape);
    const uint32_t w_down = g.register_weight(shape);

    for (uint32_t w : {w_gate, w_up}) {
        rt::LinearNode n{};
        n.shape = shape;
        n.weight_index = w;
        n.out_dtype = rt::ValueDType::BF16;
        auto& gn = g.add_node(n);
        gn.inputs = {input};
        gn.outputs = {w == w_gate ? gate : up};
    }
    {
        rt::SwiGluNode n{};
        n.shape = rt::RowwiseShapeKey{64u};
        auto& gn = g.add_node(n);
        gn.inputs = {gate, up};
        gn.outputs = {swiglu_out};
    }
    {
        rt::LinearNode n{};
        n.shape = shape;
        n.weight_index = w_down;
        n.out_dtype = rt::ValueDType::BF16;
        auto& gn = g.add_node(n);
        gn.inputs = {swiglu_out};
        gn.outputs = {out};
    }

    std::array<rt::WeightSlot, 3> weights{};
    for (auto& ws : weights) {
        ws.rows = 64u;
        ws.cols = 64u;
        ws.k_padded = 64u;
    }
    weights[w_down].format = shelf::quantization::WeightFormat::Fp8Block128;
    weights[w_down].compute = shelf::quantization::ComputePolicy::W8A8AccumF32;

    rt::ProgramBuildOptions opts{};
    opts.validate_workspace = true;
    opts.no_workspace_reuse = false;
    opts.max_token_rows = 16u;
    opts.max_output_rows = 16u;

    auto res = rt::build_program(
        g, rt::WeightTableView{weights.data(), weights.size()},
        rt::RowBucket::R16, rt::ExecutionClass::DECODE, opts);
    check(res.ok(), "build_valid_swiglu_fp8_program succeeds");
    if (!res.ok()) return rt::Program{};
    rt::Program prog = res.release();

    rt::ProgramPassContext pctx{};
    pctx.weights = rt::WeightTableView{weights.data(), weights.size()};
    auto pipeline = rt::make_default_program_pass_pipeline();
    auto pst = pipeline.run(prog, pctx);
    check(pst.ok(), "default pass pipeline accepts valid swiglu fp8 program");
    return prog;
}

rt::Program make_minimal_program_with_two_ws_values() {
    rt::Program p{};
    p.row_bucket = rt::RowBucket::R16;
    p.execution_class = rt::ExecutionClass::DECODE;
    p.workspace.total_bytes = 4096u;
    p.workspace.ranges = {
        rt::WorkspaceRange{0u, 1024u, 0u, 1u},
        rt::WorkspaceRange{1024u, 1024u, 1u, 2u},
    };
    p.external_input_count = 1u;
    p.external_output_count = 1u;

    rt::ValueBinding in{};
    in.logical_value = rt::ValueId{1u};
    in.storage = rt::ValueStorage::EXTERNAL_INPUT;
    in.slot = 0u;
    in.feature_count = 64u;
    in.row_stride = 64u;
    in.bytes = 1024u;

    rt::ValueBinding mid0{};
    mid0.logical_value = rt::ValueId{2u};
    mid0.storage = rt::ValueStorage::WORKSPACE;
    mid0.slot = 0u;
    mid0.feature_count = 64u;
    mid0.row_stride = 64u;
    mid0.offset = 0u;
    mid0.bytes = 1024u;

    rt::ValueBinding mid1{};
    mid1.logical_value = rt::ValueId{3u};
    mid1.storage = rt::ValueStorage::WORKSPACE;
    mid1.slot = 1u;
    mid1.feature_count = 64u;
    mid1.row_stride = 64u;
    mid1.offset = 1024u;
    mid1.bytes = 1024u;

    rt::ValueBinding out{};
    out.logical_value = rt::ValueId{4u};
    out.storage = rt::ValueStorage::EXTERNAL_OUTPUT;
    out.slot = 0u;
    out.feature_count = 64u;
    out.row_stride = 64u;
    out.bytes = 1024u;

    p.values = {in, mid0, mid1, out};

    rt::DispatchBinding d0{};
    d0.kernel_id = rt::KernelId::SILU;
    d0.input_count = 1u;
    d0.input_slots[0] = 1u;
    d0.output_count = 1u;
    d0.output_slots[0] = 2u;

    rt::DispatchBinding d1{};
    d1.kernel_id = rt::KernelId::SILU;
    d1.input_count = 1u;
    d1.input_slots[0] = 2u;
    d1.output_count = 1u;
    d1.output_slots[0] = 3u;

    rt::DispatchBinding d2{};
    d2.kernel_id = rt::KernelId::SILU;
    d2.input_count = 1u;
    d2.input_slots[0] = 3u;
    d2.output_count = 1u;
    d2.output_slots[0] = 4u;

    p.dispatches = {d0, d1, d2};
    return p;
}

void test_workspace_layout_direct_contracts() {
    {
        rt::WorkspaceLayout l{};
        l.total_bytes = 2048u;
        l.ranges = {
            rt::WorkspaceRange{0u, 1024u, 0u, 2u},
            rt::WorkspaceRange{0u, 1024u, 3u, 5u},
            rt::WorkspaceRange{1024u, 1024u, 1u, 4u},
        };
        check(l.validate().ok(), "disjoint lifetimes sharing bytes validate");
    }
    {
        rt::WorkspaceLayout l{};
        l.total_bytes = 2048u;
        l.ranges = {
            rt::WorkspaceRange{0u, 1024u, 0u, 2u},
            rt::WorkspaceRange{512u, 1024u, 2u, 4u},
        };
        check(!l.validate().ok(), "boundary command overlap (last==first) rejected");
    }
    {
        rt::WorkspaceLayout l{};
        l.total_bytes = 2048u;
        l.ranges = {
            rt::WorkspaceRange{0u, 1024u, 5u, 2u},
            rt::WorkspaceRange{0u, 1024u, 3u, 4u},
        };
        check(!l.validate().ok(), "inverted range lifetime rejected");
    }
    {
        rt::WorkspaceLayout l{};
        l.total_bytes = 1024u;
        l.ranges = {
            rt::WorkspaceRange{512u, 768u, 0u, 1u},
        };
        check(!l.validate().ok(), "range exceeding total_bytes rejected");
    }
    {
        rt::WorkspaceLayout l{};
        l.total_bytes = std::numeric_limits<std::size_t>::max();
        l.ranges = {
            rt::WorkspaceRange{std::numeric_limits<std::size_t>::max() - 64u, 128u, 0u, 1u},
        };
        check(!l.validate().ok(), "range offset+bytes overflow rejected");
    }
}

void test_program_validate_positive_and_negative_cases() {
    const rt::Program base = make_minimal_program_with_two_ws_values();
    check(base.validate().ok(), "minimal valid program passes Program::validate");

    {
        rt::Program p = base;
        p.workspace.ranges[1].offset = 512u;
        p.values[2].offset = 512u;
        check(!p.validate().ok(), "overlapping live workspace ranges rejected");
    }
    {
        rt::Program p = base;
        p.values[2].offset = 4096u;
        check(!p.validate().ok(), "workspace value offset exceeding total_bytes rejected");
    }
    {
        rt::Program p = base;
        p.values[2].offset = std::numeric_limits<uint64_t>::max() - 32u;
        p.values[2].bytes = 128u;
        check(!p.validate().ok(), "workspace value offset+bytes overflow rejected");
    }
    {
        rt::Program p = base;
        p.values[2].offset = 1536u;
        p.values[2].bytes = 1024u;
        check(!p.validate().ok(), "workspace value exceeding backing range rejected");
    }
    {
        rt::Program p = base;
        p.values[2].slot = 99u;
        check(!p.validate().ok(), "workspace value slot out of range rejected");
    }
    {
        rt::Program p = base;
        p.workspace.ranges[0].last_command = 0u;
        check(!p.validate().ok(), "dispatch reading workspace value after range.last_command rejected");
    }
    {
        rt::Program p = base;
        p.workspace.ranges[1].first_command = 2u;
        check(!p.validate().ok(), "dispatch writing workspace value before range.first_command rejected");
    }
    {
        rt::Program p = base;
        p.values[2].slot = 0u;
        p.values[2].offset = 0u;
        p.workspace.ranges[0].last_command = 2u;
        check(!p.validate().ok(), "two simultaneously live WORKSPACE values sharing one slot rejected");
    }
    {
        rt::Program p = base;
        rt::ValueBinding view{};
        view.logical_value = rt::ValueId{5u};
        view.storage = rt::ValueStorage::WORKSPACE_VIEW;
        view.slot = 0u;
        view.feature_count = 32u;
        view.row_stride = 64u;
        view.offset = 64u;
        view.bytes = 64u;
        p.values.push_back(view);
        p.dispatches[1].input_slots[0] = 5u;
        check(p.validate().ok(), "valid WORKSPACE_VIEW within backing range and lifetime accepted");

        auto orphan = p;
        orphan.values[1].bytes = 64u;
        check(!orphan.validate().ok(), "view may not escape its base into allocation padding");
        auto cross_row = p;
        cross_row.values.back().offset = 80u;
        check(!cross_row.validate().ok(), "view cannot straddle two rows");
        auto alias = p;
        alias.dispatches[1].workspace_slot = 0u;
        check(!alias.validate().ok(), "activation must not alias a workspace value");
        rt::Program bad_view_bounds = p;
        bad_view_bounds.values.back().offset = 768u;
        bad_view_bounds.values.back().bytes = 512u;
        check(!bad_view_bounds.validate().ok(), "WORKSPACE_VIEW exceeding backing range rejected");

        rt::Program bad_view_life = p;
        bad_view_life.dispatches[2].input_slots[0] = 5u;
        check(!bad_view_life.validate().ok(), "WORKSPACE_VIEW used outside backing range lifetime rejected");
    }
    {
        rt::Program p = base;
        p.workspace.ranges.push_back(rt::WorkspaceRange{2048u, 2048u, 0u, 2u});
        p.plan_scratch_slot = 2u;
        p.dispatches[1].scratch_slot = 2u;
        p.dispatches[1].scratch_tokens = 16u;
        p.dispatches[1].scratch_experts = 4u;
        p.dispatches[1].scratch_top_k = 2u;
        check(p.validate().ok(), "disjoint plan_scratch_slot validates");

        auto too_small = p;
        too_small.workspace.ranges[2].bytes = 4u;
        check(!too_small.validate().ok(), "plan scratch must hold all arrays");
        auto alias = p;
        alias.dispatches[1].workspace_slot = 2u;
        check(!alias.validate().ok(), "activation must not alias plan scratch");

        rt::Program dead_collision = p;
        dead_collision.workspace.ranges[2].first_command = 1u;
        dead_collision.workspace.ranges[2].offset = 0u;
        dead_collision.workspace.ranges[1].offset = dead_collision.values[2].offset = 2048u;
        dead_collision.workspace.ranges[0].last_command = 0u;
        dead_collision.dispatches[1].input_slots[0] = 1u;
        check(!dead_collision.validate().ok(),
              "plan_scratch_slot sharing bytes with earlier dead range rejected (B-05)");

        rt::Program view_collision = p;
        rt::ValueBinding view{};
        view.logical_value = rt::ValueId{6u};
        view.storage = rt::ValueStorage::WORKSPACE_VIEW;
        view.slot = 2u;
        view.offset = 2048u;
        view.bytes = 256u;
        view_collision.values.push_back(view);
        check(!view_collision.validate().ok(),
              "plan_scratch_slot sharing bytes with WORKSPACE_VIEW rejected");
    }
    {
        rt::PrimitiveGraph sg;
        const auto in = sg.alloc_value(64u, rt::ValueDType::BF16, rt::ValueRowDomain::TOKEN_ROWS);
        const auto silu_out = sg.alloc_value(64u, rt::ValueDType::BF16, rt::ValueRowDomain::TOKEN_ROWS);
        const auto out = sg.alloc_value(64u, rt::ValueDType::BF16, rt::ValueRowDomain::TOKEN_ROWS);
        sg.external_inputs.push_back(in);
        sg.external_outputs.push_back(out);
        const rt::MatrixwiseShapeKey shape{64u, 64u};
        const uint32_t w0 = sg.register_weight(shape);
        {
            rt::SiLUNode n{};
            n.shape = rt::RowwiseShapeKey{64u};
            auto& gn = sg.add_node(n);
            gn.inputs = {in};
            gn.outputs = {silu_out};
        }
        {
            rt::LinearNode n{};
            n.shape = shape;
            n.weight_index = w0;
            n.out_dtype = rt::ValueDType::BF16;
            auto& gn = sg.add_node(n);
            gn.inputs = {silu_out};
            gn.outputs = {out};
        }
        std::array<rt::WeightSlot, 1> weights{};
        weights[0].rows = 64u;
        weights[0].cols = 64u;
        weights[0].k_padded = 64u;
        weights[0].format = shelf::quantization::WeightFormat::Fp8Block128;
        weights[0].compute = shelf::quantization::ComputePolicy::W8A8AccumF32;
        rt::ProgramBuildOptions opts{};
        opts.validate_workspace = true;
        opts.max_token_rows = 16u;
        opts.max_output_rows = 16u;
        auto sres = rt::build_program(
            sg, rt::WeightTableView{weights.data(), weights.size()},
            rt::RowBucket::R16, rt::ExecutionClass::DECODE, opts);
        check(sres.ok(), "SILU_FP8_QUANT program builds and passes Program::validate");
        if (sres.ok()) {
            rt::Program sp = sres.release();
            check(sp.dispatches.size() == 3u &&
                      sp.dispatches[0].prematched_fusion == rt::DispatchFusionKind::SILU_FP8_QUANT,
                  "SILU dispatch gets SILU_FP8_QUANT fusion");
            if (sp.dispatches.size() != 3u) return;
            const uint32_t act_slot = sp.dispatches[1].workspace_slot;
            check(act_slot < sp.workspace.ranges.size() &&
                      sp.workspace.ranges[act_slot].first_command == 0u &&
                      sp.workspace.ranges[act_slot].last_command >= 2u,
                  "SILU_FP8_QUANT activation workspace lifetime covers SILU producer through FP8 linear");
        }
    }
    {
        rt::Program p = build_valid_swiglu_fp8_program();
        check(p.validate().ok(), "built swiglu+fp8 program validates");
        check(p.dispatches.size() == 5u, "swiglu graph has expected dispatches");
        if (p.dispatches.size() == 5u) {
            check(p.dispatches[2].prematched_fusion == rt::DispatchFusionKind::SWIGLU_FP8_QUANT,
                  "swiglu dispatch has prematched SWIGLU_FP8_QUANT fusion");
            const uint32_t act_slot = p.dispatches[3].workspace_slot;
            check(act_slot != rt::kNoWorkspace, "quant dispatch has workspace slot");
            if (act_slot != rt::kNoWorkspace && act_slot < p.workspace.ranges.size()) {
                auto wrong = p;
                wrong.dispatches[2].prematched_fusion = rt::DispatchFusionKind::SILU_FP8_QUANT;
                check(!wrong.validate().ok(), "wrong fusion producer rejected");
                wrong = p;
                wrong.dispatches[4].workspace_slot = rt::kNoWorkspace;
                check(!wrong.validate().ok(), "disconnected quant and linear rejected");
                wrong = p;
                wrong.dispatches[2].prematched_fusion_span = 1u;
                check(!wrong.validate().ok(), "truncated fusion span rejected");
                rt::Program bad_fused = p;
                bad_fused.workspace.ranges[act_slot].first_command = 3u;
                check(!bad_fused.validate().ok(),
                      "fused producer starting before activation workspace lifetime rejected (B-19)");

                rt::Program bad_cmd_cov = p;
                bad_cmd_cov.dispatches[2].prematched_fusion = rt::DispatchFusionKind::NONE;
                bad_cmd_cov.dispatches[2].prematched_fusion_span = 0u;
                bad_cmd_cov.workspace.ranges[act_slot].last_command = 3u;
                check(!bad_cmd_cov.validate().ok(),
                      "linear dispatch using workspace_slot past range.last_command rejected");
            }
        }
    }
}

}

int main() {
    test_workspace_layout_direct_contracts();
    test_program_validate_positive_and_negative_cases();
    std::printf("test_pillar_b_workspace_lifetime_cpu: passed=%d failed=%d\n",
                g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
