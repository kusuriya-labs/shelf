#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/types.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/inference/execution/program_executor.h>
#include <shelf/inference/execution/qsa_dispatch.h>
#include <shelf/inference/state/qsa_state_pool.h>
#include <shelf/inference/state/spec_state_history.h>
#include <shelf/kernels/arch/qsa/qsa_key_cache.h>
#include <shelf/kernels/arch/qsa/qsa.h>
#include <shelf/kernels/optimized/rmsnorm.h>
#include <shelf/models/common/emitter.h>
#include <shelf/models/common/qwen_backbone/weight_slot.h>
#include <shelf/models/qwen4/model/qsa_lowering.h>
#include <shelf/runtime/batch/device_batch_context.h>
#include <shelf/runtime/graph/primitive_graph.h>
#include <shelf/runtime/program/program.h>
#include <shelf/weights/matrix_weight.h>

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

constexpr uint32_t kHidden = 2560u;
constexpr uint32_t kIndexHeads = 4u;
constexpr uint32_t kIndexDim = 128u;
constexpr uint32_t kRotary = 64u;
constexpr uint32_t kCompress = 4u;
constexpr uint32_t kBlocks = 8u;
constexpr uint32_t kTopK = 3u;
constexpr uint32_t kMaskBytes = 4u;
constexpr uint32_t kSequences = 6u;

struct BuiltQsaProgram {
    rt::Program program;
    rt::ValueId q_value{};
};

BuiltQsaProgram build_qsa_indexer_program(
    rt::RowBucket bucket, rt::ExecutionClass exec_class,
    shelf::weights::MatrixWeight& qk, rt::WeightSlot& wslot) {
    rt::PrimitiveGraph graph;
    const rt::ValueId normed = graph.alloc_value(kHidden);
    graph.external_inputs = {normed};

    qk = shelf::weights::MatrixWeight{};
    qk.rows = (kIndexHeads + 1u) * kIndexDim;
    qk.cols = kHidden;
    qk.k_padded = kHidden;
    qk.encoding = shelf::weights::MatrixEncoding::Bf16;

    const uint32_t weight_index = static_cast<uint32_t>(graph.weight_table.size());
    graph.weight_table.push_back(rt::MatrixwiseShapeKey{qk.rows, qk.cols});

    shelf::models::Emitter em{graph};
    shelf::qwen4::Qwen4QsaIndexerGeometry geometry;
    geometry.hidden = kHidden;
    geometry.heads = kIndexHeads;
    geometry.head_dim = kIndexDim;
    geometry.rotary_dim = kRotary;
    geometry.compress_ratio = kCompress;
    geometry.blocks = kBlocks;
    geometry.top_k = kTopK;
    geometry.mask_bytes = kMaskBytes;
    geometry.state_index = 0u;
    geometry.theta = 10000000.0f;
    geometry.position_scale = 1.0f;
    geometry.pre_pool_key_norm = false;

    shelf::qwen4::Qwen4QsaIndexerWeights weights;
    weights.qk_proj = &qk;
    shelf::qwen4::Qwen4QsaIndexerIndices indices;
    indices.w_qk_proj = weight_index;
    indices.p_q_norm = 0u;
    indices.p_k_norm = 1u;

    auto emitted = shelf::qwen4::emit_qwen4_qsa_indexer(
        em, geometry, weights, indices, normed, "qsa_prep_test.");
    if (!emitted.ok()) {
        std::printf("FAIL emit_qwen4_qsa_indexer: %s\n", emitted.status().message().c_str());
        std::exit(1);
    }
    graph.external_outputs = {emitted.value().mask};

    const auto st = rt::validate_primitive_graph(graph);
    if (!st.ok()) {
        std::printf("FAIL validate_primitive_graph: %s\n", st.message().c_str());
        std::exit(1);
    }

    wslot = shelf::qwen_backbone::make_weight_slot(qk);
    const rt::WeightSlot slots[1] = {wslot};
    const rt::WeightTableView wview{slots, 1u};
    rt::ProgramBuildOptions options;
    options.max_token_rows = rt::row_bucket_limit(bucket);
    options.max_output_rows = options.max_token_rows;
    auto built = rt::build_program(graph, wview, bucket, exec_class, options);
    if (!built.ok()) {
        std::printf("FAIL build_program: %s\n", built.status().message().c_str());
        std::exit(1);
    }
    return BuiltQsaProgram{built.release(), emitted.value().q};
}

void run_reference_unfused(
    const rt::Program& program, ex::HostExecutionContext& ctx, hipStream_t stream) {
    for (size_t i = 0; i < program.dispatches.size(); ++i) {
        const auto& b = program.dispatches[i];
        shelf::Status st = shelf::Status::make_ok();
        if (b.kernel_id == rt::KernelId::LINEAR_BF16) {
            auto r = ex::try_launch_optimized(program, i, ctx, stream, i + 1u);
            check(r.ok() && r.value().kind == ex::OptimizedLaunchKind::Launched, "ref linear");
            continue;
        }
        if (b.kernel_id == rt::KernelId::RMS_NORM) {
            auto r = ex::try_launch_rmsnorm(program, b, ctx, stream);
            check(r.ok() && r.value().kind == ex::OptimizedLaunchKind::Launched, "ref rmsnorm");
            continue;
        }
        if (b.kernel_id == rt::KernelId::QSA_ROPE) {
            auto r = ex::try_launch_qsa_rope(program, b, ctx, stream);
            check(r.ok() && r.value().kind == ex::OptimizedLaunchKind::Launched, "ref qsa_rope");
            continue;
        }
        if (b.kernel_id == rt::KernelId::QSA_KEY_CACHE) {
            auto r = ex::try_launch_qsa_key_cache(program, b, ctx, stream);
            check(r.ok() && r.value().kind == ex::OptimizedLaunchKind::Launched, "ref qsa_key_cache");
            continue;
        }
        if (b.kernel_id == rt::KernelId::QSA_SELECT) {
            auto r = ex::try_launch_qsa_select(program, b, ctx, stream);
            check(r.ok() && r.value().kind == ex::OptimizedLaunchKind::Launched, "ref qsa_select");
            continue;
        }
        (void)st;
        check(false, "unexpected kernel in ref");
    }
}

void read_qsa_slot(
    shelf::state::QsaKeyStatePool& pool, uint32_t slot,
    std::vector<uint8_t>& pooled, std::vector<uint16_t>& scales,
    std::vector<shelf::bf16_t>& partial,
    uint32_t& pool_count, uint32_t& partial_count) {
    auto state = pool.qsa_state(slot, 0u);
    const auto dtype = pool.layout().index_dtype;
    const size_t elem_bytes = shelf::state::qsa_index_elem_bytes(dtype);
    pooled.resize(static_cast<size_t>(kBlocks) * kIndexDim * elem_bytes);
    const void* pooled_src = dtype == shelf::state::QsaIndexDType::BF16
                                 ? static_cast<const void*>(state.pooled.data<shelf::bf16_t>())
                                 : static_cast<const void*>(state.pooled.data<uint8_t>());
    check(hipMemcpy(pooled.data(), pooled_src, pooled.size(), hipMemcpyDeviceToHost) == hipSuccess,
          "d2h pooled");
    if (shelf::state::qsa_index_has_scale(dtype)) {
        scales.resize(kBlocks);
        check(hipMemcpy(scales.data(), state.pooled_scales.data<uint16_t>(),
                        scales.size() * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess,
              "d2h pooled_scales");
    } else {
        scales.clear();
    }
    partial.resize(kCompress * kIndexDim);
    check(hipMemcpy(partial.data(), state.partial.data<shelf::bf16_t>(),
                    partial.size() * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess,
          "d2h partial");
    check(hipMemcpy(&pool_count, state.pool_count.data<uint32_t>(),
                    sizeof(pool_count), hipMemcpyDeviceToHost) == hipSuccess,
          "d2h pool_count");
    check(hipMemcpy(&partial_count, state.partial_count.data<uint32_t>(),
                    sizeof(partial_count), hipMemcpyDeviceToHost) == hipSuccess,
          "d2h partial_count");
}

void compare_qsa_slots(
    shelf::state::QsaKeyStatePool& pool, uint32_t fused_slot, uint32_t ref_slot,
    const char* label) {
    std::vector<uint8_t> fp, rp;
    std::vector<uint16_t> fs, rs;
    std::vector<shelf::bf16_t> fpart, rpart;
    uint32_t fpc = 0u, fqc = 0u, rpc = 0u, rqc = 0u;
    read_qsa_slot(pool, fused_slot, fp, fs, fpart, fpc, fqc);
    read_qsa_slot(pool, ref_slot, rp, rs, rpart, rpc, rqc);
    check(fpc == rpc && fqc == rqc, label);
    check(fp == rp && fs == rs, label);
    check(std::memcmp(fpart.data(), rpart.data(), fpart.size() * sizeof(shelf::bf16_t)) == 0, label);
}

}  // namespace

int main() {
    if (setenv("SHELF_QWEN35_PERF_STATS", "1", 1) != 0) return 1;
    auto arena = shelf::gpu::GpuArena::create(0, 32ull * 1024ull * 1024ull);
    check(arena.ok(), "arena create");
    if (!arena.ok()) return 1;

    auto pool_res = shelf::state::QsaKeyStatePool::create(
        arena.value(), kSequences,
        shelf::state::QsaKeyStatePoolLayout::make(1u, kIndexDim, kCompress, kBlocks));
    check(pool_res.ok(), "pool create");
    if (!pool_res.ok()) return 1;
    auto pool = std::move(pool_res.value());
    for (uint32_t s = 0u; s < kSequences; ++s) {
        check(pool.initialize(s, nullptr).ok(), "init slot");
    }

    shelf::weights::MatrixWeight qk_w;
    rt::WeightSlot qk_slot;
    auto built_r1 = build_qsa_indexer_program(
        rt::RowBucket::R16, rt::ExecutionClass::DECODE, qk_w, qk_slot);
    auto built_r16 = build_qsa_indexer_program(
        rt::RowBucket::R16, rt::ExecutionClass::DECODE, qk_w, qk_slot);
    const rt::Program& prog_r1 = built_r1.program;
    const rt::Program& prog_r16 = built_r16.program;

    check(prog_r1.dispatches.size() == 5u &&
              prog_r1.dispatches[0].kernel_id == rt::KernelId::LINEAR_BF16 &&
              prog_r1.dispatches[1].kernel_id == rt::KernelId::RMS_NORM &&
              prog_r1.dispatches[2].kernel_id == rt::KernelId::QSA_ROPE &&
              prog_r1.dispatches[3].kernel_id == rt::KernelId::QSA_KEY_CACHE &&
              prog_r1.dispatches[4].kernel_id == rt::KernelId::QSA_SELECT,
          "qwen4exp indexer lowers to LINEAR,RMS_NORM,QSA_ROPE,QSA_KEY_CACHE,QSA_SELECT");

    const auto h_qk_w = fill_bf16((kIndexHeads + 1u) * kIndexDim * kHidden, 11u);
    const auto h_q_norm = fill_bf16(kIndexDim, 22u);
    const auto h_k_norm = fill_bf16(kIndexDim, 33u);
    const auto h_in = fill_bf16(16u * kHidden, 44u);

    auto* d_qk_w = dalloc<shelf::bf16_t>(h_qk_w.size());
    auto* d_q_norm = dalloc<shelf::bf16_t>(h_q_norm.size());
    auto* d_k_norm = dalloc<shelf::bf16_t>(h_k_norm.size());
    auto* d_in = dalloc<shelf::bf16_t>(h_in.size());
    auto* d_mask_fused = dalloc<uint8_t>(16u * kMaskBytes);
    auto* d_mask_ref = dalloc<uint8_t>(16u * kMaskBytes);
    auto* d_ws_fused = dalloc<uint8_t>(std::max<std::size_t>(
        256u, std::max(prog_r1.workspace.total_bytes, prog_r16.workspace.total_bytes)));
    auto* d_ws_ref = dalloc<uint8_t>(std::max<std::size_t>(
        256u, std::max(prog_r1.workspace.total_bytes, prog_r16.workspace.total_bytes)));
    auto* d_err = dalloc<uint32_t>(1u);
    auto* d_pos = dalloc<uint32_t>(16u);
    auto* d_slots = dalloc<uint32_t>(16u);
    auto* d_reqs = dalloc<rt::DeviceRequestDescriptor>(16u);
    auto* d_qsa_ws = dalloc<uint8_t>(shelf::kernel::qsa_select_workspace_bytes());

    check(hipMemcpy(d_qk_w, h_qk_w.data(), h_qk_w.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess, "h2d qk_w");
    check(hipMemcpy(d_q_norm, h_q_norm.data(), h_q_norm.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess, "h2d q_norm");
    check(hipMemcpy(d_k_norm, h_k_norm.data(), h_k_norm.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess, "h2d k_norm");
    check(hipMemcpy(d_in, h_in.data(), h_in.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess, "h2d in");

    qk_slot.payload.bf16.data = d_qk_w;
    auto* d_weights = dalloc<rt::WeightSlot>(1u);
    check(hipMemcpy(d_weights, &qk_slot, sizeof(qk_slot), hipMemcpyHostToDevice) == hipSuccess, "h2d wslot");

    rt::StaticParameterSlot params[2]{};
    params[0].device_ptr = d_q_norm;
    params[0].elements = kIndexDim;
    params[0].dtype = rt::ValueDType::BF16;
    params[1].device_ptr = d_k_norm;
    params[1].elements = kIndexDim;
    params[1].dtype = rt::ValueDType::BF16;
    auto* d_params = dalloc<rt::StaticParameterSlot>(2u);
    check(hipMemcpy(d_params, params, sizeof(params), hipMemcpyHostToDevice) == hipSuccess, "h2d params");

    hipStream_t stream = nullptr;
    check(hipStreamCreate(&stream) == hipSuccess, "stream create");

    rt::DeviceRequestDescriptor* staged_requests = nullptr;
    if (hipHostMalloc(&staged_requests, 16u * sizeof(*staged_requests), hipHostMallocMapped) != hipSuccess) {
        std::fprintf(stderr, "hipHostMalloc failed for staged requests\n");
        return 1;
    }
    auto stage_requests = [&](const rt::DeviceRequestDescriptor* requests, std::size_t bytes) {
        auto status = hipStreamSynchronize(stream);
        if (status != hipSuccess) return status;
        std::memcpy(staged_requests, requests, bytes);
        return hipMemcpy(d_reqs, staged_requests, bytes, hipMemcpyHostToDevice);
    };

    auto make_ctx = [&](uint32_t rows, uint32_t num_req,
                        uint8_t* ws, uint64_t ws_bytes, void* mask_out,
                        const rt::Program& prog) {
        ex::HostExecutionContext ctx{};
        ctx.weights = &qk_slot;
        ctx.device_weights = d_weights;
        ctx.weight_count = 1u;
        ctx.host_parameters = params;
        ctx.parameters = d_params;
        ctx.host_parameter_count = 2u;
        ctx.parameter_count = 2u;
        ctx.model_state.qsa = pool.device_view();
        ctx.workspace = ws;
        ctx.workspace_bytes = ws_bytes;
        ctx.error_word = d_err;
        ctx.actual_rows = rows;
        ctx.num_requests = num_req;
        ctx.num_decode_requests = num_req;
        ctx.staged_requests = staged_requests;
        ctx.staged_request_count = num_req;
        ctx.device_requests = d_reqs;
        ctx.row_positions = d_pos;
        ctx.row_sequence_slots = d_slots;
        ctx.bucket_m = rt::row_bucket_limit(prog.row_bucket);
        ctx.qsa_scores = reinterpret_cast<float*>(d_qsa_ws);
        ctx.qsa_topk_scores = reinterpret_cast<float*>(
            d_qsa_ws + static_cast<std::size_t>(shelf::kernel::kQsaScoreRowTile) *
                           shelf::kernel::kQsaScoreBlockTile * sizeof(float));
        ctx.qsa_topk_indices = reinterpret_cast<int32_t*>(
            reinterpret_cast<uint8_t*>(ctx.qsa_topk_scores) +
            static_cast<std::size_t>(shelf::kernel::kQsaScoreRowTile) *
                shelf::kernel::kQsaSelectMaxTopK * sizeof(float));
        return ctx;
    };

    const std::size_t q_bytes = kIndexHeads * kIndexDim * sizeof(shelf::bf16_t);
    auto verify_q_match = [&](const rt::Program& prog, const ex::HostExecutionContext& fctx,
                              const ex::HostExecutionContext& rctx, uint32_t rows,
                              const char* label) {
        auto fq = ex::resolve_host_value(prog, built_r1.q_value, fctx);
        auto rq = ex::resolve_host_value(prog, built_r1.q_value, rctx);
        check(fq.ok() && rq.ok(), label);
        for (uint32_t r = 0u; r < rows; ++r) {
            std::vector<shelf::bf16_t> frow(kIndexHeads * kIndexDim), rrow(kIndexHeads * kIndexDim);
            check(hipMemcpy(frow.data(),
                            static_cast<const shelf::bf16_t*>(fq.value().ptr) +
                                static_cast<std::size_t>(r) * fq.value().row_stride,
                            q_bytes, hipMemcpyDeviceToHost) == hipSuccess, label);
            check(hipMemcpy(rrow.data(),
                            static_cast<const shelf::bf16_t*>(rq.value().ptr) +
                                static_cast<std::size_t>(r) * rq.value().row_stride,
                            q_bytes, hipMemcpyDeviceToHost) == hipSuccess, label);
            check(std::memcmp(frow.data(), rrow.data(), q_bytes) == 0, label);
        }
    };

    {
        check(pool.reset(0u, stream).ok() && pool.reset(1u, stream).ok() &&
                  pool.reset(2u, stream).ok() && pool.reset(3u, stream).ok(),
              "reset b1 slots");
        rt::DeviceRequestDescriptor staged{};
        staged.request_handle.slot = 0u;
        staged.row_begin = 0u;
        staged.row_count = 1u;

        const void* ext_in[1] = {d_in};
        void* ext_out_f[1] = {d_mask_fused};
        void* ext_out_r[1] = {d_mask_ref};

        auto fctx = make_ctx(1u, 1u, d_ws_fused, prog_r1.workspace.total_bytes,
                             d_mask_fused, prog_r1);
        fctx.external_inputs = ext_in;
        fctx.external_input_count = 1u;
        fctx.external_outputs = ext_out_f;
        fctx.external_output_count = 1u;

        auto rctx = make_ctx(1u, 1u, d_ws_ref, prog_r1.workspace.total_bytes,
                             d_mask_ref, prog_r1);
        rctx.external_inputs = ext_in;
        rctx.external_input_count = 1u;
        rctx.external_outputs = ext_out_r;
        rctx.external_output_count = 1u;

        uint32_t pos0 = 0u;
        uint32_t slot0 = 0u;
        check(hipMemcpy(d_pos, &pos0, sizeof(pos0), hipMemcpyHostToDevice) == hipSuccess, "h2d pos0");
        check(hipMemcpy(d_slots, &slot0, sizeof(slot0), hipMemcpyHostToDevice) == hipSuccess, "h2d slot0");
        check(stage_requests(&staged, sizeof(staged)) == hipSuccess, "h2d req0");

        ex::perf_stats_reset();
        check(ex::execute_program(prog_r1, fctx, stream).ok(), "eager fused B1");
        check(hipStreamSynchronize(stream) == hipSuccess, "sync eager fused B1");
        const uint64_t fused_launches = ex::perf_stats_instance().physical_kernel_launches;

        staged.request_handle.slot = 1u;
        slot0 = 1u;
        check(hipMemcpy(d_slots, &slot0, sizeof(slot0), hipMemcpyHostToDevice) == hipSuccess, "h2d ref slot");
        check(stage_requests(&staged, sizeof(staged)) == hipSuccess, "h2d ref req");
        ex::perf_stats_reset();
        rctx.qsa_topk_workspace_bytes = 256u + 4u * sizeof(int32_t) - 1u;
        run_reference_unfused(prog_r1, rctx, stream);
        check(hipStreamSynchronize(stream) == hipSuccess, "sync ref B1");
        const uint64_t ref_launches = ex::perf_stats_instance().physical_kernel_launches;
        check(fused_launches + 2u == ref_launches,
              "fused 3-op saves 2 physical kernel launches (plus D2D copy when out!=in)");

        check(rctx.qsa_dense_blocks == nullptr, "short top-k workspace uses the bitmap");
        ++rctx.qsa_topk_workspace_bytes;
        for (const auto& binding : prog_r1.dispatches) {
            if (binding.kernel_id != rt::KernelId::QSA_SELECT) continue;
            auto selection = ex::try_launch_qsa_select(prog_r1, binding, rctx, stream);
            check(selection.ok() && rctx.qsa_dense_rows == 1u &&
                  rctx.qsa_dense_counts == reinterpret_cast<uint32_t*>(rctx.qsa_topk_scores) &&
                  rctx.qsa_dense_blocks == reinterpret_cast<int32_t*>(rctx.qsa_dense_counts + 64u),
                  "exact top-k workspace fits one aligned dense row");
        }
        check(hipStreamSynchronize(stream) == hipSuccess, "sync exact workspace");

        verify_q_match(prog_r1, fctx, rctx, 1u, "eager B1 Q matches ref");
        compare_qsa_slots(pool, 0u, 1u, "eager B1 state matches ref");
        uint32_t fm = 0u, rm = 0u;
        check(hipMemcpy(&fm, d_mask_fused, sizeof(fm), hipMemcpyDeviceToHost) == hipSuccess &&
                  hipMemcpy(&rm, d_mask_ref, sizeof(rm), hipMemcpyDeviceToHost) == hipSuccess &&
                  fm == rm,
              "eager B1 mask matches ref");

        staged.request_handle.slot = 2u;
        slot0 = 2u;
        pos0 = 0u;
        check(hipMemcpy(d_pos, &pos0, sizeof(pos0), hipMemcpyHostToDevice) == hipSuccess, "h2d cap pos");
        check(hipMemcpy(d_slots, &slot0, sizeof(slot0), hipMemcpyHostToDevice) == hipSuccess, "h2d cap slot");
        check(stage_requests(&staged, sizeof(staged)) == hipSuccess, "h2d cap req");

        auto* graph_input = dalloc<shelf::bf16_t>(kHidden);
        const void* graph_inputs[] = {graph_input};
        fctx.external_inputs = graph_inputs;
        rctx.external_inputs = graph_inputs;
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) == hipSuccess, "graph begin");
        check(ex::execute_program(prog_r1, fctx, stream).ok(), "graph capture");
        check(hipStreamEndCapture(stream, &graph) == hipSuccess, "graph end");
        check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess, "graph instantiate");

        for (uint32_t step = 0u; step < 8u; ++step) {
            const uint32_t fused_slot = step < 4u ? 2u : 4u;
            const uint32_t ref_slot = step < 4u ? 3u : 5u;
            staged.request_handle.slot = fused_slot;
            check(hipMemcpyAsync(graph_input, d_in + static_cast<std::size_t>(step) * kHidden,
                                 kHidden * sizeof(*graph_input), hipMemcpyDeviceToDevice, stream) == hipSuccess,
                  "copy graph step input");
            check(hipMemcpy(d_pos, &step, sizeof(step), hipMemcpyHostToDevice) == hipSuccess, "h2d step pos");
            check(hipMemcpy(d_slots, &fused_slot, sizeof(fused_slot), hipMemcpyHostToDevice) == hipSuccess, "h2d step slot");
            check(stage_requests(&staged, sizeof(staged)) == hipSuccess, "h2d step req");
            if (step == 0u) {
                check(hipGraphLaunch(exec, stream) == hipSuccess, "graph replay 0");
            } else {
                check(hipGraphLaunch(exec, stream) == hipSuccess, "graph replay step");
            }

            staged.request_handle.slot = ref_slot;
            check(hipMemcpy(d_slots, &ref_slot, sizeof(ref_slot), hipMemcpyHostToDevice) == hipSuccess, "h2d ref step slot");
            check(stage_requests(&staged, sizeof(staged)) == hipSuccess, "h2d ref step req");
            run_reference_unfused(prog_r1, rctx, stream);
            check(hipStreamSynchronize(stream) == hipSuccess, "sync graph step");

            verify_q_match(prog_r1, fctx, rctx, 1u, "graph replay Q matches ref");
            compare_qsa_slots(pool, fused_slot, ref_slot, "graph replay state matches ref");
            check(hipMemcpy(&fm, d_mask_fused, sizeof(fm), hipMemcpyDeviceToHost) == hipSuccess &&
                      hipMemcpy(&rm, d_mask_ref, sizeof(rm), hipMemcpyDeviceToHost) == hipSuccess &&
                      fm == rm,
                  "graph replay mask matches ref");
        }
        (void)hipGraphExecDestroy(exec);
        (void)hipGraphDestroy(graph);
        check(hipFree(graph_input) == hipSuccess, "free graph input");
    }

    {
        for (uint32_t s = 0u; s < kSequences; ++s) check(pool.reset(s, stream).ok(), "reset b2");
        rt::DeviceRequestDescriptor pre_desc[2]{};
        pre_desc[0].request_handle.slot = 0u;
        pre_desc[0].row_begin = 0u;
        pre_desc[0].row_count = 3u;
        pre_desc[1].request_handle.slot = 1u;
        pre_desc[1].row_begin = 3u;
        pre_desc[1].row_count = 1u;
        uint32_t pre_pos[4] = {0u, 1u, 2u, 0u};
        uint32_t pre_slots[4] = {0u, 0u, 0u, 1u};
        check(hipMemcpy(d_pos, pre_pos, sizeof(pre_pos), hipMemcpyHostToDevice) == hipSuccess, "pre pos");
        check(hipMemcpy(d_slots, pre_slots, sizeof(pre_slots), hipMemcpyHostToDevice) == hipSuccess, "pre slots");
        check(stage_requests(pre_desc, sizeof(pre_desc)) == hipSuccess, "pre reqs");

        const void* ext_in[1] = {d_in};
        void* ext_out_f[1] = {d_mask_fused};
        void* ext_out_r[1] = {d_mask_ref};
        auto pctx = make_ctx(4u, 2u, d_ws_fused, prog_r16.workspace.total_bytes,
                             d_mask_fused, prog_r16);
        pctx.num_decode_requests = 0u;
        pctx.num_prefill_requests = 2u;
        pctx.external_inputs = ext_in;
        pctx.external_input_count = 1u;
        pctx.external_outputs = ext_out_f;
        pctx.external_output_count = 1u;
        ex::perf_stats_reset();
        check(ex::execute_program(prog_r16, pctx, stream).ok(), "prefill skips fusion");
        check(hipStreamSynchronize(stream) == hipSuccess, "sync prefill");
        const uint64_t prefill_launches = ex::perf_stats_instance().physical_kernel_launches;
        check(prefill_launches >= 5u, "prefill does not fuse 3-op prep");

        check(pool.copy_slot_from(2u, pool, 0u, stream).ok() &&
                  pool.copy_slot_from(3u, pool, 1u, stream).ok(),
              "copy prefill slots for B2 ref");

        rt::DeviceRequestDescriptor b2_staged[2]{};
        b2_staged[0].request_handle.slot = 0u;
        b2_staged[0].row_begin = 0u;
        b2_staged[0].row_count = 1u;
        b2_staged[1].request_handle.slot = 1u;
        b2_staged[1].row_begin = 1u;
        b2_staged[1].row_count = 1u;
        uint32_t b2_pos[2] = {3u, 1u};
        uint32_t b2_slots[2] = {0u, 1u};
        check(hipMemcpy(d_pos, b2_pos, sizeof(b2_pos), hipMemcpyHostToDevice) == hipSuccess, "b2 pos");
        check(hipMemcpy(d_slots, b2_slots, sizeof(b2_slots), hipMemcpyHostToDevice) == hipSuccess, "b2 slots");
        check(stage_requests(b2_staged, sizeof(b2_staged)) == hipSuccess, "b2 reqs");

        auto fctx = make_ctx(2u, 2u, d_ws_fused, prog_r16.workspace.total_bytes,
                             d_mask_fused, prog_r16);
        fctx.external_inputs = ext_in;
        fctx.external_input_count = 1u;
        fctx.external_outputs = ext_out_f;
        fctx.external_output_count = 1u;
        ex::perf_stats_reset();
        check(ex::execute_program(prog_r16, fctx, stream).ok(), "fused B2 decode");
        check(hipStreamSynchronize(stream) == hipSuccess, "sync B2 fused");

        const auto fused_stats = ex::perf_stats_instance();

        b2_staged[0].request_handle.slot = 2u;
        b2_staged[1].request_handle.slot = 3u;
        b2_slots[0] = 2u;
        b2_slots[1] = 3u;
        check(hipMemcpy(d_slots, b2_slots, sizeof(b2_slots), hipMemcpyHostToDevice) == hipSuccess, "b2 ref slots");
        check(stage_requests(b2_staged, sizeof(b2_staged)) == hipSuccess, "b2 ref reqs");
        auto rctx = make_ctx(2u, 2u, d_ws_ref, prog_r16.workspace.total_bytes,
                             d_mask_ref, prog_r16);
        rctx.external_inputs = ext_in;
        rctx.external_input_count = 1u;
        rctx.external_outputs = ext_out_r;
        rctx.external_output_count = 1u;
        ex::perf_stats_reset();
        run_reference_unfused(prog_r16, rctx, stream);
        check(hipStreamSynchronize(stream) == hipSuccess, "sync B2 ref");

        const auto& ref_stats = ex::perf_stats_instance();
        check(fused_stats.physical_kernel_launches + 2u == ref_stats.physical_kernel_launches,
              "B2 decode saves two physical launches");
        check(fused_stats.optimized_operations == ref_stats.optimized_operations,
              "B2 fusion counts all optimized operations");

        verify_q_match(prog_r16, fctx, rctx, 2u, "B2 Q matches ref");
        compare_qsa_slots(pool, 0u, 2u, "B2 slot 0 (completes block) matches ref");
        compare_qsa_slots(pool, 1u, 3u, "B2 slot 1 (partial) matches ref");
    }

    {
        for (uint32_t s = 0u; s < kSequences; ++s) check(pool.reset(s, stream).ok(), "reset spec");
        auto history_res = shelf::state::create_spec_state_history(
            arena.value(), shelf::state::SpecStatePools{&pool, nullptr}, 5u);
        check(history_res.ok(), "spec history create");
        auto history = history_res.release();

        rt::DeviceRequestDescriptor verify_desc{};
        verify_desc.request_handle.slot = 0u;
        verify_desc.row_begin = 0u;
        verify_desc.row_count = 5u;
        uint32_t vpos[5] = {0u, 1u, 2u, 3u, 4u};
        uint32_t vslots[5] = {0u, 0u, 0u, 0u, 0u};
        check(hipMemcpy(d_pos, vpos, sizeof(vpos), hipMemcpyHostToDevice) == hipSuccess, "vpos");
        check(hipMemcpy(d_slots, vslots, sizeof(vslots), hipMemcpyHostToDevice) == hipSuccess, "vslots");
        check(stage_requests(&verify_desc, sizeof(verify_desc)) == hipSuccess, "vreq");
        const void* ext_in[1] = {d_in};
        void* ext_out_f[1] = {d_mask_fused};
        auto vctx = make_ctx(5u, 1u, d_ws_fused, prog_r16.workspace.total_bytes,
                             d_mask_fused, prog_r16);
        vctx.num_decode_requests = 0u;
        vctx.num_verify_requests = 1u;
        vctx.spec.qsa_spec_history = history.qsa;
        vctx.external_inputs = ext_in;
        vctx.external_input_count = 1u;
        vctx.external_outputs = ext_out_f;
        vctx.external_output_count = 1u;
        check(ex::execute_program(prog_r16, vctx, stream).ok(), "verify captures history");
        check(hipStreamSynchronize(stream) == hipSuccess, "sync verify");

        for (uint32_t accept_row : {2u, 3u}) {
            const uint32_t replay_rows = accept_row + 1u;
            int32_t row_map[4] = {0, 1, 2, 3};
            auto* d_row_map = dalloc<int32_t>(4u);
            check(hipMemcpy(d_row_map, row_map, replay_rows * sizeof(int32_t),
                            hipMemcpyHostToDevice) == hipSuccess, "h2d row_map");
            for (uint32_t slot : {0u, 1u}) {
                check(pool.reset(slot, stream).ok(), "reset before replay");
                check(shelf::state::restore_spec_state(
                          shelf::state::SpecStatePools{&pool, nullptr}, slot, history, 0u,
                          stream).ok(),
                      "restore spec state");
                const auto pv = pool.device_view();
                shelf::kernel::QsaKeyCacheBatchArgs rargs{};
                rargs.norm_weight = d_k_norm;
                rargs.raw_keys = history.qsa.key_journal;
                rargs.positions = d_pos;
                rargs.raw_row_map = d_row_map;
                rargs.pooled_base = pv.pooled_base;
                rargs.pooled_scales_base = pv.pooled_scales_base;
                rargs.partial_base = pv.partial_base;
                rargs.pool_count_base = pv.pool_count_base;
                rargs.partial_count_base = pv.partial_count_base;
                rargs.num_requests = 1u;
                rargs.actual_rows = replay_rows;
                rargs.replay_slot = slot;
                rargs.replay_rows = replay_rows;
                rargs.max_sequences = pv.max_sequences;
                rargs.state_index = 0u;
                rargs.max_blocks = pv.max_blocks;
                rargs.head_dim = pv.head_dim;
                rargs.compress_ratio = pv.compress_ratio;
                rargs.rotary_dim = kRotary;
                rargs.raw_row_stride = kIndexDim;
                rargs.pooled_slot_stride = pv.pooled_slot_stride;
                rargs.pooled_layer_stride = pv.pooled_layer_stride;
                rargs.pooled_scale_slot_stride = pv.scale_slot_stride();
                rargs.pooled_scale_layer_stride = pv.scale_layer_stride();
                rargs.partial_slot_stride = pv.partial_slot_stride;
                rargs.partial_layer_stride = pv.partial_layer_stride;
                rargs.count_slot_stride = pv.count_slot_stride;
                rargs.count_layer_stride = pv.count_layer_stride;
                rargs.index_dtype = static_cast<uint32_t>(pv.index_dtype);
                rargs.theta = 10000000.0f;
                rargs.position_scale = 1.0f;
                check(shelf::kernel::launch_qsa_key_cache_batch(rargs, stream) == hipSuccess,
                      "replay accepted rows");
            }
            (void)hipFree(d_row_map);

            rt::DeviceRequestDescriptor post_desc{};
            post_desc.request_handle.slot = 0u;
            post_desc.row_begin = 0u;
            post_desc.row_count = 1u;
            uint32_t next_pos = replay_rows;
            uint32_t next_slot = 0u;
            check(hipMemcpy(d_pos, &next_pos, sizeof(next_pos), hipMemcpyHostToDevice) == hipSuccess, "next pos");
            check(hipMemcpy(d_slots, &next_slot, sizeof(next_slot), hipMemcpyHostToDevice) == hipSuccess, "next slot");
            check(stage_requests(&post_desc, sizeof(post_desc)) == hipSuccess, "next req");

            auto fctx = make_ctx(1u, 1u, d_ws_fused, prog_r1.workspace.total_bytes,
                                 d_mask_fused, prog_r1);
            fctx.external_inputs = ext_in;
            fctx.external_input_count = 1u;
            fctx.external_outputs = ext_out_f;
            fctx.external_output_count = 1u;
            check(ex::execute_program(prog_r1, fctx, stream).ok(), "post-accept fused decode");

            post_desc.request_handle.slot = 1u;
            next_slot = 1u;
            check(hipMemcpy(d_slots, &next_slot, sizeof(next_slot), hipMemcpyHostToDevice) == hipSuccess, "next ref slot");
            check(stage_requests(&post_desc, sizeof(post_desc)) == hipSuccess, "next ref req");
            void* ext_out_r[1] = {d_mask_ref};
            auto rctx = make_ctx(1u, 1u, d_ws_ref, prog_r1.workspace.total_bytes,
                                 d_mask_ref, prog_r1);
            rctx.external_inputs = ext_in;
            rctx.external_input_count = 1u;
            rctx.external_outputs = ext_out_r;
            rctx.external_output_count = 1u;
            run_reference_unfused(prog_r1, rctx, stream);
            check(hipStreamSynchronize(stream) == hipSuccess, "sync post-accept");

            verify_q_match(prog_r1, fctx, rctx, 1u, "post-accept Q matches ref");
            compare_qsa_slots(pool, 0u, 1u, "post-accept QSA state matches ref");
        }
    }

    {
        for (uint32_t s = 0u; s < kSequences; ++s) check(pool.reset(s, stream).ok(), "reset overflow");
        std::vector<shelf::bf16_t> big_in(kHidden, shelf::bf16_t{0});
        big_in[0].data = shelf::f32_to_bf16_rne(1.0e25f);
        big_in[1].data = shelf::f32_to_bf16_rne(-2.0e24f);
        std::vector<shelf::bf16_t> id_w((kIndexHeads + 1u) * kIndexDim * kHidden, shelf::bf16_t{0});
        id_w[0].data = shelf::f32_to_bf16_rne(1.0f);
        id_w[kHidden + 1u].data = shelf::f32_to_bf16_rne(1.0f);
        check(hipMemcpy(d_in, big_in.data(), big_in.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess, "h2d big_in");
        check(hipMemcpy(d_qk_w, id_w.data(), id_w.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess, "h2d id_w");
        rt::DeviceRequestDescriptor desc{};
        desc.request_handle.slot = 0u;
        desc.row_begin = 0u;
        desc.row_count = 1u;
        uint32_t pos = 3u;
        uint32_t slot = 0u;
        check(hipMemcpy(d_pos, &pos, sizeof(pos), hipMemcpyHostToDevice) == hipSuccess, "big pos");
        check(hipMemcpy(d_slots, &slot, sizeof(slot), hipMemcpyHostToDevice) == hipSuccess, "big slot");
        check(stage_requests(&desc, sizeof(desc)) == hipSuccess, "big req");
        const void* ext_in[1] = {d_in};
        void* ext_out_f[1] = {d_mask_fused};
        void* ext_out_r[1] = {d_mask_ref};
        auto fctx = make_ctx(1u, 1u, d_ws_fused, prog_r1.workspace.total_bytes, d_mask_fused, prog_r1);
        fctx.external_inputs = ext_in;
        fctx.external_input_count = 1u;
        fctx.external_outputs = ext_out_f;
        fctx.external_output_count = 1u;
        check(ex::execute_program(prog_r1, fctx, stream).ok(), "overflow fused execute");

        desc.request_handle.slot = 1u;
        slot = 1u;
        check(hipMemcpy(d_slots, &slot, sizeof(slot), hipMemcpyHostToDevice) == hipSuccess, "big ref slot");
        check(stage_requests(&desc, sizeof(desc)) == hipSuccess, "big ref req");
        auto rctx = make_ctx(1u, 1u, d_ws_ref, prog_r1.workspace.total_bytes, d_mask_ref, prog_r1);
        rctx.external_inputs = ext_in;
        rctx.external_input_count = 1u;
        rctx.external_outputs = ext_out_r;
        rctx.external_output_count = 1u;
        run_reference_unfused(prog_r1, rctx, stream);
        check(hipStreamSynchronize(stream) == hipSuccess, "sync overflow");
        verify_q_match(prog_r1, fctx, rctx, 1u, "overflow Q matches ref bit-for-bit");
        compare_qsa_slots(pool, 0u, 1u, "overflow K state matches ref");
    }

    check(hipHostFree(staged_requests) == hipSuccess, "free staged requests");
    (void)hipStreamDestroy(stream);
    (void)hipFree(d_qk_w);
    (void)hipFree(d_q_norm);
    (void)hipFree(d_k_norm);
    (void)hipFree(d_in);
    (void)hipFree(d_mask_fused);
    (void)hipFree(d_mask_ref);
    (void)hipFree(d_ws_fused);
    (void)hipFree(d_ws_ref);
    (void)hipFree(d_err);
    (void)hipFree(d_pos);
    (void)hipFree(d_slots);
    (void)hipFree(d_reqs);
    (void)hipFree(d_qsa_ws);
    (void)hipFree(d_weights);
    (void)hipFree(d_params);

    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
