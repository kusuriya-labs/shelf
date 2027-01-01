#include <shelf/runtime/local_runtime_prepare.h>

namespace shelf {
namespace runtime {

Result<ExecutorPlan> compile_local_plan(ModelDefinition&& definition,
                                       std::uint32_t max_sequences) {
    if (max_sequences == 0u) {
        return Status::invalid_argument("prepare needs max_sequences > 0", __FILE__,
                                        __LINE__);
    }
    return plan_executor(std::move(definition), max_sequences);
}

Result<LocalRuntimePrepare> prepare_local_runtime(LocalRuntimePrepareRequest&& request) {
    LocalRuntimePrepare prepared;
    prepared.plan = std::move(request.plan);
    if (prepared.plan.arena_bytes == 0u) {
        return Status::invalid_argument("prepare needs a compiled plan", __FILE__,
                                        __LINE__);
    }

    MemoryPlanInputs budget = std::move(request.budget);
    budget.required_executor_bytes = prepared.plan.arena_bytes;
    budget.mtp_reserve_bytes = request.draft_runtime_mtp;
    budget.optional_reserve_bytes += prepared.plan.head_screen_bytes;
    auto budget_result = plan_memory_budget(budget, request.topology);
    if (!budget_result.ok() && budget_result.status().code() == Status::Code::insufficient_memory &&
        prepared.plan.head_screen_bytes != 0u) {
        budget.optional_reserve_bytes -= prepared.plan.head_screen_bytes;
        prepared.plan.head_screen_bytes = 0u;
        budget_result = plan_memory_budget(budget, request.topology);
    }
    if (!budget_result.ok()) return budget_result.status();
    prepared.budget = budget_result.value();

    MemoryPlanReport& report = prepared.report;
    report.auto_mode = request.auto_mode;
    report.available_bytes = budget.arena_capacity;
    report.arena_capacity = budget.arena_capacity;
    report.target_weights = request.resident_target_weights;
    report.draft_weights = request.resident_draft_weights;
    report.draft_runtime = prepared.budget.reserve.draft_runtime;
    report.draft_runtime_mtp = prepared.budget.reserve.mtp;
    report.workspace = prepared.budget.reserve.executor;
    report.kv_tokens = prepared.budget.usable_tokens;
    report.prefix_state = prepared.budget.reserve.prefix_state;
    report.prefix_capture = prepared.budget.reserve.prefix_capture;
    report.prefix_enabled = request.prefix_enabled;
    return prepared;
}

Result<std::size_t> finalize_local_runtime(
    LocalRuntime& local, LocalRuntimePrepare&& prepared, std::uint32_t max_sequences,
    std::uint32_t max_blocks_per_sequence, const state::GdnStatePoolLayout& gdn_layout,
    std::uint32_t page_tokens, std::uint32_t num_attention_layers, std::uint32_t kv_heads,
    std::uint32_t head_dim, kernel::KVCacheDType dtype,
    kernel::RotG4KVCacheFormat rotg4_format,
    kernel::SrKVCacheFormat sr_kv_format) {
    if (!local.state_pools_ready()) {
        Status pools = local.create_state_pools(max_sequences, max_blocks_per_sequence,
                                                gdn_layout);
        if (!pools.ok()) return pools;
    }

    Status kv = local.create_kv_pool(
        prepared.budget.physical_pages, page_tokens,
        num_attention_layers, kv_heads, head_dim, dtype, rotg4_format,
        prepared.budget.host_pages,
        prepared.budget.far_lru.enabled ? prepared.budget.far_lru.slots_per_layer : 0u,
        prepared.budget.vram_sink_tokens, sr_kv_format);
    if (!kv.ok()) {
        (void)local.shutdown();
        return kv;
    }

    MemoryPlanReport report = prepared.report;
    report.kv = local.kv_pool().reserved_bytes();
    report.kv_vram_tokens =
        (local.kv_pool().vram_num_pages() > 0u ? local.kv_pool().vram_num_pages() - 1u : 0u) *
        page_tokens;
    report.kv_host_bytes = local.kv_pool().host_reserved_bytes();
    report.kv_host_pages = local.kv_pool().host_num_pages();
    report.far_lru_bytes = local.kv_pool().far_lru_reserved_bytes();
    report.far_lru_slots_per_layer = local.kv_pool().far_lru_view().slots_per_layer;
    report.far_lru_num_sets = local.kv_pool().far_lru_view().num_sets;
    report.far_lru_mode = prepared.budget.far_lru.mode;
    report.far_lru_reason = prepared.budget.far_lru.reason;
    local.set_memory_plan(report);

    const std::size_t used_before = local.arena().used();
    Status executor = local.create_executor(std::move(prepared.plan));
    if (!executor.ok()) {
        (void)local.shutdown();
        return executor;
    }
    const std::size_t executor_bytes = local.arena().used() - used_before;
    return executor_bytes;
}

}  // namespace runtime
}  // namespace shelf
