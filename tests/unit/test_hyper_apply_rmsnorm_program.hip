#include <shelf/core/memory/types.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/hyper_connection_dispatch.h>
#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/inference/execution/program_executor.h>
#include <shelf/runtime/graph/primitive_graph.h>
#include <shelf/runtime/program/program.h>

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace rt = shelf::runtime;
namespace ex = shelf::execution;

namespace {

int failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        ++failures;
        std::printf("FAIL: %s\n", msg);
    }
}

template <typename T>
T* dalloc(std::size_t count) {
    T* p = nullptr;
    if (hipMalloc(&p, count * sizeof(T)) != hipSuccess) {
        std::printf("FAIL hipMalloc %zu\n", count);
        std::exit(1);
    }
    return p;
}

std::vector<shelf::bf16_t> fill_bf16(std::size_t n, uint32_t seed) {
    std::vector<shelf::bf16_t> out(n);
    uint32_t s = seed != 0u ? seed : 1u;
    for (std::size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        const float v = static_cast<float>(static_cast<int32_t>(s & 0x3ffu) - 512) * 0.005f;
        out[i].data = shelf::f32_to_bf16_rne(v);
    }
    return out;
}

rt::Program build_test_program() {
    constexpr uint32_t kHc = 4u;
    constexpr uint32_t kHidden = 2560u;
    constexpr uint32_t kWidth = kHc * kHidden;

    rt::PrimitiveGraph g;
    g.grouped_row_shape = rt::GroupedRowShape{0u, 0u};

    const rt::ValueId raw = g.alloc_value(kWidth);
    const rt::ValueId y_in = g.alloc_value(kHidden);
    const rt::ValueId inj = g.alloc_value(kHc);
    g.external_inputs = {raw, y_in, inj};

    const rt::ValueId applied = g.alloc_value(kWidth);
    {
        rt::HyperApplyNode n;
        n.shape = rt::RowwiseShapeKey{kWidth};
        n.hc = kHc;
        n.hidden = kHidden;
        auto& node = g.add_node(rt::PrimitiveNode{n});
        node.inputs = {raw, y_in, inj};
        node.outputs = {applied};
    }

    const rt::ValueId normed = g.alloc_value(kWidth);
    {
        rt::RmsNormNode n;
        n.shape = rt::RowwiseShapeKey{kWidth};
        n.eps = 1e-6f;
        n.group_size = kHidden;
        n.parameter_index = 0u;
        n.weight_mode = rt::RmsNormWeightMode::ONE_PLUS;
        auto& node = g.add_node(rt::PrimitiveNode{n});
        node.inputs = {applied};
        node.outputs = {normed};
    }

    g.external_outputs = {applied, normed};

    const std::vector<rt::WeightSlot> weights;
    const rt::WeightTableView view{weights.data(), weights.size()};
    auto built = rt::build_program(g, view, rt::RowBucket::R16,
                                   rt::ExecutionClass::DECODE,
                                   rt::ProgramBuildOptions{});
    if (!built.ok()) {
        std::printf("FAIL build_program: %s\n", built.status().message().c_str());
        std::exit(1);
    }
    return built.release();
}

void run_program_and_compare(bool norm_aliases_y, uint32_t rows, const char* label) {
    constexpr uint32_t kHc = 4u;
    constexpr uint32_t kHidden = 2560u;
    constexpr uint32_t kWidth = kHc * kHidden;
    constexpr uint32_t kBucketRows = 16u;

    const rt::Program program = build_test_program();

    const auto h_raw = fill_bf16(static_cast<std::size_t>(kBucketRows) * kWidth, 101u);
    const auto h_y = fill_bf16(static_cast<std::size_t>(kBucketRows) * kHidden, 202u);
    const auto h_inj = fill_bf16(static_cast<std::size_t>(kBucketRows) * kHc, 303u);
    const auto h_w = fill_bf16(kWidth, 404u);

    auto* d_raw = dalloc<shelf::bf16_t>(h_raw.size());
    auto* d_y = dalloc<shelf::bf16_t>(static_cast<std::size_t>(kBucketRows) * kWidth);
    auto* d_y_ref = dalloc<shelf::bf16_t>(static_cast<std::size_t>(kBucketRows) * kWidth);
    auto* d_inj = dalloc<shelf::bf16_t>(h_inj.size());
    auto* d_w = dalloc<shelf::bf16_t>(h_w.size());
    auto* d_apply = dalloc<shelf::bf16_t>(static_cast<std::size_t>(kBucketRows) * kWidth);
    auto* d_norm = dalloc<shelf::bf16_t>(static_cast<std::size_t>(kBucketRows) * kWidth);
    auto* d_apply_ref = dalloc<shelf::bf16_t>(static_cast<std::size_t>(kBucketRows) * kWidth);
    auto* d_norm_ref = dalloc<shelf::bf16_t>(static_cast<std::size_t>(kBucketRows) * kWidth);
    auto* d_ws = dalloc<uint8_t>(program.workspace.total_bytes > 0u ? program.workspace.total_bytes : 256u);
    auto* d_err = dalloc<uint32_t>(1u);

    check(hipMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess, "h2d raw");
    check(hipMemcpy(d_y, h_y.data(), h_y.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess, "h2d y");
    check(hipMemcpy(d_y_ref, h_y.data(), h_y.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess, "h2d y ref");
    check(hipMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess, "h2d inj");
    check(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess, "h2d w");

    rt::StaticParameterSlot param_slot{};
    param_slot.device_ptr = d_w;
    param_slot.elements = kWidth;
    param_slot.dtype = rt::ValueDType::BF16;

    rt::StaticParameterSlot* d_params = nullptr;
    check(hipMalloc(&d_params, sizeof(param_slot)) == hipSuccess, "malloc params");
    check(hipMemcpy(d_params, &param_slot, sizeof(param_slot), hipMemcpyHostToDevice) == hipSuccess, "h2d params");

    hipStream_t stream = nullptr;
    check(hipStreamCreate(&stream) == hipSuccess, "stream create");

    shelf::bf16_t* norm_target = norm_aliases_y ? d_y : d_norm;
    const void* inputs[3] = {d_raw, d_y, d_inj};
    void* outputs_fused[2] = {d_apply, norm_target};

    ex::HostExecutionContext ctx{};
    ctx.host_parameters = &param_slot;
    ctx.parameters = d_params;
    ctx.host_parameter_count = 1u;
    ctx.parameter_count = 1u;
    ctx.workspace = d_ws;
    ctx.workspace_bytes = program.workspace.total_bytes;
    ctx.error_word = d_err;
    ctx.actual_rows = rows;
    ctx.bucket_m = kBucketRows;
    ctx.external_inputs = inputs;
    ctx.external_input_count = 3u;
    ctx.external_outputs = outputs_fused;
    ctx.external_output_count = 2u;

    check(hipMemset(d_ws, 0, program.workspace.total_bytes > 0u ? program.workspace.total_bytes : 256u) == hipSuccess, "zero ws");
    ex::perf_stats_reset();
    const shelf::Status st_fused = ex::execute_program(program, ctx, stream);
    check(st_fused.ok(), label);
    check(hipStreamSynchronize(stream) == hipSuccess, "sync fused");
    const uint64_t fused_launches = ex::perf_stats_instance().physical_kernel_launches;

    auto ref_ctx = ctx;
    const void* ref_in[3] = {d_raw, d_y_ref, d_inj};
    void* ref_out[2] = {d_apply_ref, d_norm_ref};
    ref_ctx.external_inputs = ref_in;
    ref_ctx.external_outputs = ref_out;
    check(ex::try_launch_hyper_apply(program, program.dispatches[0], ref_ctx, stream).ok(), "ref apply");
    check(ex::try_launch_rmsnorm(program, program.dispatches[1], ref_ctx, stream).ok(), "ref norm");
    check(hipStreamSynchronize(stream) == hipSuccess, "sync ref");

    if (norm_aliases_y) {
        check(fused_launches == 2u, "alias case skips fusion and runs 2 launches");
    } else {
        check(fused_launches == 1u, "non-alias program launches 1 fused kernel");
    }

    const std::size_t elems = static_cast<std::size_t>(rows) * kWidth;
    std::vector<shelf::bf16_t> got_apply(elems), want_apply(elems);
    std::vector<shelf::bf16_t> got_norm(elems), want_norm(elems);
    check(hipMemcpy(got_apply.data(), d_apply, elems * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess, "d2h apply");
    check(hipMemcpy(want_apply.data(), d_apply_ref, elems * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess, "d2h ref apply");
    check(hipMemcpy(got_norm.data(), norm_target, elems * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess, "d2h norm");
    check(hipMemcpy(want_norm.data(), d_norm_ref, elems * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess, "d2h ref norm");

    std::size_t diff_a = 0u;
    std::size_t diff_n = 0u;
    for (std::size_t i = 0; i < elems; ++i) {
        if (got_apply[i].data != want_apply[i].data) ++diff_a;
        if (got_norm[i].data != want_norm[i].data) ++diff_n;
    }
    check(diff_a == 0u && diff_n == 0u, label);

    if (!norm_aliases_y) {
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        check(hipMemset(d_apply, 0, elems * sizeof(shelf::bf16_t)) == hipSuccess, "clear graph apply");
        check(hipMemset(d_norm, 0, elems * sizeof(shelf::bf16_t)) == hipSuccess, "clear graph norm");
        check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) == hipSuccess, "graph begin");
        check(ex::execute_program(program, ctx, stream).ok(), "graph capture");
        check(hipStreamEndCapture(stream, &graph) == hipSuccess, "graph end");
        check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess, "graph instantiate");
        check(hipGraphLaunch(exec, stream) == hipSuccess, "graph launch");
        check(hipStreamSynchronize(stream) == hipSuccess, "graph sync");
        std::vector<shelf::bf16_t> g_apply(elems), g_norm(elems);
        check(hipMemcpy(g_apply.data(), d_apply, elems * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess, "d2h g apply");
        check(hipMemcpy(g_norm.data(), d_norm, elems * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess, "d2h g norm");
        std::size_t gdiff = 0u;
        for (std::size_t i = 0; i < elems; ++i) {
            if (g_apply[i].data != want_apply[i].data || g_norm[i].data != want_norm[i].data) ++gdiff;
        }
        check(gdiff == 0u, "hip graph replay bit-exact");
        (void)hipGraphExecDestroy(exec);
        (void)hipGraphDestroy(graph);
    }

    (void)hipStreamDestroy(stream);
    (void)hipFree(d_params);
    (void)hipFree(d_raw);
    (void)hipFree(d_y);
    (void)hipFree(d_y_ref);
    (void)hipFree(d_inj);
    (void)hipFree(d_w);
    (void)hipFree(d_apply);
    (void)hipFree(d_norm);
    (void)hipFree(d_apply_ref);
    (void)hipFree(d_norm_ref);
    (void)hipFree(d_ws);
    (void)hipFree(d_err);
}

void run_workspace_chain_test() {
    constexpr uint32_t kHc = 4u;
    constexpr uint32_t kHidden = 2560u;
    constexpr uint32_t kWidth = kHc * kHidden;
    constexpr uint32_t kBucketRows = 16u;
    constexpr uint32_t kRows = 4u;
    constexpr uint32_t kLayers = 4u;

    rt::PrimitiveGraph g;
    g.grouped_row_shape = rt::GroupedRowShape{0u, 0u};

    const rt::ValueId ext_raw = g.alloc_value(kWidth);
    const rt::ValueId ext_y = g.alloc_value(kHidden);
    const rt::ValueId ext_inj = g.alloc_value(kHc);
    g.external_inputs = {ext_raw, ext_y, ext_inj};

    rt::ValueId cur = ext_raw;
    for (uint32_t l = 0; l < kLayers; ++l) {
        const rt::ValueId ws_raw = g.alloc_value(kWidth);
        {
            rt::ScaleNode sn{rt::RowwiseShapeKey{kWidth}, 1.0f};
            auto& node = g.add_node(rt::PrimitiveNode{sn});
            node.inputs = {cur};
            node.outputs = {ws_raw};
        }
        const rt::ValueId ws_y = g.alloc_value(kHidden);
        {
            rt::ScaleNode sn{rt::RowwiseShapeKey{kHidden}, 1.0f};
            auto& node = g.add_node(rt::PrimitiveNode{sn});
            node.inputs = {ext_y};
            node.outputs = {ws_y};
        }
        const rt::ValueId ws_inj = g.alloc_value(kHc);
        {
            rt::ScaleNode sn{rt::RowwiseShapeKey{kHc}, 1.0f};
            auto& node = g.add_node(rt::PrimitiveNode{sn});
            node.inputs = {ext_inj};
            node.outputs = {ws_inj};
        }
        const rt::ValueId applied = g.alloc_value(kWidth);
        {
            rt::HyperApplyNode n;
            n.shape = rt::RowwiseShapeKey{kWidth};
            n.hc = kHc;
            n.hidden = kHidden;
            auto& node = g.add_node(rt::PrimitiveNode{n});
            node.inputs = {ws_raw, ws_y, ws_inj};
            node.outputs = {applied};
        }
        const rt::ValueId normed = g.alloc_value(kWidth);
        {
            rt::RmsNormNode n;
            n.shape = rt::RowwiseShapeKey{kWidth};
            n.eps = 1e-6f;
            n.group_size = kHidden;
            n.parameter_index = 0u;
            n.weight_mode = rt::RmsNormWeightMode::ONE_PLUS;
            auto& node = g.add_node(rt::PrimitiveNode{n});
            node.inputs = {applied};
            node.outputs = {normed};
        }
        cur = normed;
    }
    g.external_outputs = {cur};

    const std::vector<rt::WeightSlot> weights;
    const rt::WeightTableView view{weights.data(), weights.size()};
    auto built = rt::build_program(g, view, rt::RowBucket::R16,
                                   rt::ExecutionClass::DECODE,
                                   rt::ProgramBuildOptions{});
    check(built.ok(), "chain build_program");
    if (!built.ok()) return;
    const rt::Program program = built.release();

    const auto h_raw = fill_bf16(static_cast<std::size_t>(kBucketRows) * kWidth, 505u);
    const auto h_y = fill_bf16(static_cast<std::size_t>(kBucketRows) * kHidden, 606u);
    const auto h_inj = fill_bf16(static_cast<std::size_t>(kBucketRows) * kHc, 707u);
    const auto h_w = fill_bf16(kWidth, 808u);

    auto* d_raw = dalloc<shelf::bf16_t>(h_raw.size());
    auto* d_y = dalloc<shelf::bf16_t>(h_y.size());
    auto* d_inj = dalloc<shelf::bf16_t>(h_inj.size());
    auto* d_w = dalloc<shelf::bf16_t>(h_w.size());
    auto* d_out = dalloc<shelf::bf16_t>(static_cast<std::size_t>(kBucketRows) * kWidth);
    auto* d_ref_out = dalloc<shelf::bf16_t>(static_cast<std::size_t>(kBucketRows) * kWidth);
    auto* d_ws = dalloc<uint8_t>(program.workspace.total_bytes);
    auto* d_err = dalloc<uint32_t>(1u);

    check(hipMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess, "chain h2d raw");
    check(hipMemcpy(d_y, h_y.data(), h_y.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess, "chain h2d y");
    check(hipMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess, "chain h2d inj");
    check(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess, "chain h2d w");

    rt::StaticParameterSlot param_slot{};
    param_slot.device_ptr = d_w;
    param_slot.elements = kWidth;
    param_slot.dtype = rt::ValueDType::BF16;

    rt::StaticParameterSlot* d_params = nullptr;
    check(hipMalloc(&d_params, sizeof(param_slot)) == hipSuccess, "chain malloc params");
    check(hipMemcpy(d_params, &param_slot, sizeof(param_slot), hipMemcpyHostToDevice) == hipSuccess, "chain h2d params");

    hipStream_t stream = nullptr;
    check(hipStreamCreate(&stream) == hipSuccess, "chain stream create");

    const void* inputs[3] = {d_raw, d_y, d_inj};
    void* outputs[1] = {d_out};
    ex::HostExecutionContext ctx{};
    ctx.host_parameters = &param_slot;
    ctx.parameters = d_params;
    ctx.host_parameter_count = 1u;
    ctx.parameter_count = 1u;
    ctx.workspace = d_ws;
    ctx.workspace_bytes = program.workspace.total_bytes;
    ctx.error_word = d_err;
    ctx.actual_rows = kRows;
    ctx.bucket_m = kBucketRows;
    ctx.external_inputs = inputs;
    ctx.external_input_count = 3u;
    ctx.external_outputs = outputs;
    ctx.external_output_count = 1u;

    check(hipMemset(d_ws, 0, program.workspace.total_bytes) == hipSuccess, "chain zero ws");
    ex::perf_stats_reset();
    check(ex::execute_program(program, ctx, stream).ok(), "chain exec");
    check(hipStreamSynchronize(stream) == hipSuccess, "chain sync");
    const uint64_t fused_launches = ex::perf_stats_instance().physical_kernel_launches;
    const uint64_t expected_fused = static_cast<uint64_t>(program.dispatches.size() - kLayers);
    check(fused_launches == expected_fused, "workspace chain fuses all 4 hyper_apply+rmsnorm pairs");

    void* ref_outputs[1] = {d_ref_out};
    ctx.external_outputs = ref_outputs;
    check(hipMemset(d_ws, 0, program.workspace.total_bytes) == hipSuccess, "chain ref zero ws");
    for (size_t di = 0; di < program.dispatches.size(); ++di) {
        const auto& b = program.dispatches[di];
        if (b.kernel_id == rt::KernelId::HYPER_APPLY) {
            check(ex::try_launch_hyper_apply(program, b, ctx, stream).ok(), "chain ref apply");
        } else if (b.kernel_id == rt::KernelId::RMS_NORM) {
            check(ex::try_launch_rmsnorm(program, b, ctx, stream).ok(), "chain ref norm");
        } else {
            check(ex::try_launch_optimized(program, di, ctx, stream, program.dispatches.size()).ok(),
                  "chain ref other");
        }
    }
    check(hipStreamSynchronize(stream) == hipSuccess, "chain ref sync");
    const std::size_t elems = static_cast<std::size_t>(kRows) * kWidth;
    std::vector<shelf::bf16_t> got_chain(elems), want_chain(elems);
    check(hipMemcpy(got_chain.data(), d_out, elems * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess, "chain d2h");
    check(hipMemcpy(want_chain.data(), d_ref_out, elems * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess, "chain ref d2h");
    std::size_t chain_diff = 0u;
    for (std::size_t i = 0; i < elems; ++i) {
        if (got_chain[i].data != want_chain[i].data) ++chain_diff;
    }
    check(chain_diff == 0u, "workspace chain bit-exact");

    (void)hipStreamDestroy(stream);
    (void)hipFree(d_params);
    (void)hipFree(d_raw);
    (void)hipFree(d_y);
    (void)hipFree(d_inj);
    (void)hipFree(d_w);
    (void)hipFree(d_out);
    (void)hipFree(d_ref_out);
    (void)hipFree(d_ws);
    (void)hipFree(d_err);
}

}  // namespace

int main() {
    setenv("SHELF_QWEN35_PERF_STATS", "1", 1);
    run_program_and_compare(false, 1u, "direct program fusion r1");
    run_program_and_compare(false, 4u, "direct program fusion r4");
    run_program_and_compare(true, 4u, "alias-safe fallback r4");
    run_workspace_chain_test();
    std::printf("%s (failures=%d)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
