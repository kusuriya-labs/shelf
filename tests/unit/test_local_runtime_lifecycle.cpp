#include <shelf/runtime/local_runtime_prepare.h>
#include <shelf/runtime/local_runtime.h>
#include <shelf/runtime/graph/primitive_graph.h>
#include <shelf/runtime/graph/primitive_node.h>

#include <cstdio>
#include <string>
#include <type_traits>

namespace rt = shelf::runtime;

namespace {

int g_failed = 0;
int g_passed = 0;

void check(bool cond, const std::string& what) {
    if (!cond) {
        std::printf("FAIL: %s\n", what.c_str());
        ++g_failed;
    } else {
        ++g_passed;
    }
}

rt::PrimitiveGraph silu_graph() {
    rt::PrimitiveGraph graph;
    const auto in = graph.alloc_value(64, rt::ValueDType::BF16, rt::ValueRowDomain::TOKEN_ROWS);
    const auto out = graph.alloc_value(64, rt::ValueDType::BF16, rt::ValueRowDomain::TOKEN_ROWS);
    graph.external_inputs.push_back(in);
    graph.external_outputs.push_back(out);
    rt::SiLUNode node{};
    node.shape = rt::RowwiseShapeKey{64};
    auto& graph_node = graph.add_node(node);
    graph_node.inputs = {in};
    graph_node.outputs = {out};
    return graph;
}

rt::ModelDefinition make_definition() {
    rt::ModelDefinition definition;
    definition.input.model.geometry.hidden_size = 64;
    definition.input.model.geometry.vocab_size = 128;
    definition.input.model.geometry.num_layers = 2;
    definition.input.lowered.graph = silu_graph();
    definition.config.max_batch_rows = 16;
    definition.config.max_scheduled_requests = 2;
    definition.config.max_scheduled_output_rows = 2;
    definition.config.rope.rotary_dim = 16;
    definition.config.kv.head_dim = 256;
    definition.config.kv.kv_heads = 2;
    definition.config.kv.num_attention_layers = 1;
    return definition;
}

rt::LocalRuntimePrepareRequest budget_request(std::size_t capacity) {
    rt::LocalRuntimePrepareRequest request;
    request.budget.arena_capacity = capacity;
    request.budget.arena_used = 0;
    request.budget.page_tokens = 4;
    request.budget.num_attention_layers = 1;
    request.budget.kv_heads = 2;
    request.budget.head_dim = 16;
    request.budget.requested_context_tokens = 33;
    request.topology = rt::MemoryTopology::Single;
    return request;
}

shelf::Result<rt::LocalRuntimePrepare> compile_and_prepare(
    std::size_t capacity, rt::MemoryTopology topology = rt::MemoryTopology::Single) {
    auto plan = rt::compile_local_plan(make_definition(), 4u);
    if (!plan.ok()) return plan.status();
    auto request = budget_request(capacity);
    request.plan = plan.release();
    request.topology = topology;
    return rt::prepare_local_runtime(std::move(request));
}

}  // namespace

int main() {
    {
        auto prepared = compile_and_prepare(64ull * 1024ull * 1024ull);
        check(prepared.ok(), "prepare succeeds");
        if (!prepared.ok()) {
            std::printf("prepare: %s\n", prepared.status().message().c_str());
            return 1;
        }
        const auto& p = prepared.value();
        check(p.plan.arena_bytes > 0u, "the plan is compiled");
        check(p.budget.executor_reserve_bytes == p.plan.arena_bytes,
              "the budget uses the compiled plan, not an estimate");
        check(p.budget.usable_tokens > 0u, "the budget decides usable tokens");
        check(p.report.workspace == p.budget.reserve.executor,
              "the report workspace is the compiled executor requirement");
        check(p.report.kv_tokens == p.budget.usable_tokens, "the report carries KV tokens");
        check(p.report.prefix_state + p.report.prefix_capture ==
                  p.budget.reserve.prefix_state + p.budget.reserve.prefix_capture,
              "the report keeps the prefix split");
    }

    {
        auto plan = rt::compile_local_plan(make_definition(), 4u);
        check(plan.ok(), "compile succeeds");
        if (!plan.ok()) return 1;
        auto request = budget_request(64ull * 1024ull * 1024ull);
        request.plan = plan.release();
        request.budget.required_executor_bytes = 1u;
        auto prepared = rt::prepare_local_runtime(std::move(request));
        check(prepared.ok(), "prepare overrides the supplied requirement");
        if (prepared.ok()) {
            check(prepared.value().budget.executor_reserve_bytes ==
                      prepared.value().plan.arena_bytes,
                  "the compiled requirement replaces the supplied one");
        }
    }

    for (const std::size_t table_bytes : {1024u, 64u * 1024u * 1024u}) {
        auto request = budget_request(64ull * 1024ull * 1024ull);
        auto plan = rt::compile_local_plan(make_definition(), 4u);
        if (!plan.ok()) return 1;
        request.plan = plan.release();
        request.plan.head_screen_bytes = table_bytes;
        request.budget.optional_reserve_bytes = 256u;
        auto prepared = rt::prepare_local_runtime(std::move(request));
        if (!prepared.ok()) return 1;
        const auto retained = table_bytes == 1024u ? table_bytes : 0u;
        check(prepared.value().plan.head_screen_bytes == retained &&
              prepared.value().budget.reserve.optional == 256u + retained,
              "reserve the shared table only when the required KV fits");
    }

    {
        auto single = compile_and_prepare(64ull * 1024ull * 1024ull);
        auto tp = compile_and_prepare(64ull * 1024ull * 1024ull,
                                      rt::MemoryTopology::TensorParallel);
        auto pp = compile_and_prepare(6ull * 1024ull * 1024ull * 1024ull,
                                      rt::MemoryTopology::PipelineParallel);
        check(single.ok() && tp.ok() && pp.ok(), "all topologies prepare");
        if (single.ok() && tp.ok() && pp.ok()) {
            check(single.value().budget.usable_tokens ==
                      tp.value().budget.usable_tokens,
                  "single and tp agree without an explicit reserve");
            check(pp.value().budget.reserve.safety ==
                      2ull * 1024ull * 1024ull * 1024ull,
                  "pp keeps its safety margin in the prepare budget");
        }
    }

    {
        auto request = budget_request(64ull * 1024ull * 1024ull);
        check(!rt::prepare_local_runtime(std::move(request)).ok(),
              "prepare without a compiled plan is rejected");

        check(!rt::compile_local_plan(make_definition(), 0u).ok(),
              "compile with zero sequences is rejected");

        auto used = compile_and_prepare(64ull * 1024ull * 1024ull);
        check(used.ok(), "baseline prepare");
        auto plan = rt::compile_local_plan(make_definition(), 4u);
        if (plan.ok()) {
            auto bad = budget_request(4096u);
            bad.plan = plan.release();
            bad.budget.arena_used = 8192u;
            check(!rt::prepare_local_runtime(std::move(bad)).ok(),
                  "a used > capacity snapshot is rejected");
        }

        auto tiny = compile_and_prepare(1024u);
        check(!tiny.ok(), "a budget with no room for the plan is rejected");
    }

    {
        static_assert(!std::is_copy_constructible_v<rt::LocalRuntime>,
                      "a local runtime owns GPU resources");
        static_assert(!std::is_move_constructible_v<rt::LocalRuntime>,
                      "a local runtime stays at a stable address");
    }

    {
        rt::LocalRuntime local;
        check(local.shutdown().ok(), "an unbound runtime shuts down");
        check(local.shutdown().ok(), "shutdown is idempotent");
        check(!local.state_pools_ready(), "no state pool is left");
        check(!local.kv_pool_ready(), "no KV pool is left");
        check(!local.executor_ready(), "no executor is left");
    }

    {
        auto plan = rt::compile_local_plan(make_definition(), 4u);
        check(plan.ok(), "compile for explicit pages");
        if (plan.ok()) {
            auto request = budget_request(64ull * 1024ull * 1024ull);
            request.plan = plan.release();
            request.topology = rt::MemoryTopology::TensorParallel;
            request.budget.explicit_pages = 1u << 30u;
            check(!rt::prepare_local_runtime(std::move(request)).ok(),
                  "tp rejects an explicit page count that does not fit");
        }
    }


    // Failure injection for the owner contract (Gate 5 §9.3): a rejected request must not
    // leave a half-built runtime ready, and every failure must be recoverable by shutdown.
    {
        // A consumed plan cannot be prepared twice.
        auto plan = rt::compile_local_plan(make_definition(), 4u);
        check(plan.ok(), "failure: plan compiles");
        if (plan.ok()) {
            auto first = budget_request(64ull * 1024ull * 1024ull);
            first.plan = plan.release();
            auto prepared = rt::prepare_local_runtime(std::move(first));
            check(prepared.ok(), "failure: first prepare consumes the plan");
            auto again = budget_request(64ull * 1024ull * 1024ull);
            check(!rt::prepare_local_runtime(std::move(again)).ok(),
                  "failure: a request without a plan is rejected");
        }

        // Before bind, the pools and executor reject creation and stay absent.
        rt::LocalRuntime unbound;
        const shelf::state::GdnStatePoolLayout empty_layout{};
        check(!unbound.create_state_pools(1u, 1u, empty_layout).ok(),
              "failure: pools require a bound arena");
        check(!unbound.state_pools_ready(), "failure: no sequence pool after rejection");
        check(!unbound.kv_pool_ready(), "failure: no KV pool after rejection");
        check(!unbound.executor_ready(), "failure: no executor after rejection");

        // A KV pool that cannot be allocated leaves the runtime without one.
        auto arena_result = shelf::gpu::GpuArena::create(0, 64ull * 1024ull * 1024ull);
        if (arena_result.ok()) {
            auto arena = arena_result.release();
            hipStream_t stream = nullptr;
            check(hipStreamCreate(&stream) == hipSuccess, "failure: stream creates");
            rt::LocalRuntime local;
            local.bind(0, stream, arena);
            check(!local.create_kv_pool(1u << 30u, 16u, 1u, 1u, 16u,
                                        shelf::kernel::KVCacheDType::BF16, {})
                       .ok(),
                  "failure: an oversized KV pool is rejected");
            check(!local.kv_pool_ready(), "failure: no KV pool after an allocation failure");
            check(!local.executor_ready(),
                  "failure: no executor without a KV pool");
            check(local.shutdown().ok(), "failure: shutdown after a failed allocation");
            check(local.shutdown().ok(), "failure: shutdown stays idempotent");
            check(hipStreamDestroy(stream) == hipSuccess, "failure: stream destroys");
        }

        // A runtime that never bound still shuts down cleanly after a rejected prepare.
        rt::LocalRuntime untouched;
        auto tiny = compile_and_prepare(1024u);
        check(!tiny.ok(), "failure: tiny budget is rejected");
        check(untouched.shutdown().ok(), "failure: shutdown after a rejected prepare");
    }

    std::printf("test_local_runtime_lifecycle: %s (%d passed, %d failed)\n",
                g_failed == 0 ? "PASS" : "FAIL", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
