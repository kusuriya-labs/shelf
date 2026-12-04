#include "support/model_executor.h"
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/models/loaded_model.h>
#include <shelf/models/qwen35/weights/tp_rank_model.h>
#include <shelf/runtime/tp/tensor_parallel.h>
#include <shelf/models/qwen35/weights/pipeline_stage_model.h>
#include <shelf/runtime/tp/pipeline_parallel.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/tp/tp_rank_model.h>
#include <shelf/runtime/tp/pipeline_stage_model.h>

#include <hip/hip_runtime.h>

#include <cstdint>
#include <unistd.h>
#include <cstdio>
#include <filesystem>
#include <string>

#include "support/qwen35_tp_fixture.h"

namespace fs = std::filesystem;
namespace rt = shelf::runtime;

namespace {

int g_failed = 0;

void check(bool cond, const std::string& what) {
    if (!cond) {
        std::printf("FAIL: %s\n", what.c_str());
        ++g_failed;
    }
}

bool same_program(const rt::Program& a, const rt::Program& b) {
    if (a.dispatches.size() != b.dispatches.size()) return false;
    for (std::size_t i = 0; i < a.dispatches.size(); ++i) {
        if (a.dispatches[i].kernel_id != b.dispatches[i].kernel_id) return false;
        if (a.dispatches[i].workspace_slot != b.dispatches[i].workspace_slot) return false;
    }
    if (a.values.size() != b.values.size()) return false;
    for (std::size_t i = 0; i < a.values.size(); ++i) {
        if (a.values[i].storage != b.values[i].storage) return false;
        if (a.values[i].bytes != b.values[i].bytes) return false;
    }
    return true;
}

void compare_plans(const rt::ExecutorPlan& a, const rt::ExecutorPlan& b,
                   const std::string& tag) {
    const auto want = [&](bool cond, const char* what) {
        check(cond, tag + " " + what);
    };
    want(a.max_batch_rows == b.max_batch_rows, "max_batch_rows");
    want(a.max_batch_rows_padded == b.max_batch_rows_padded, "max_batch_rows_padded");
    want(a.max_scheduled_requests == b.max_scheduled_requests, "max_scheduled_requests");
    want(a.max_scheduled_output_rows == b.max_scheduled_output_rows,
         "max_scheduled_output_rows");
    want(a.logits_width == b.logits_width, "logits_width");
    want(a.external_input_count == b.external_input_count, "external_input_count");
    want(a.external_output_count == b.external_output_count, "external_output_count");
    want(a.rope_half == b.rope_half, "rope_half");
    want(a.rope_table_count == b.rope_table_count, "rope_table_count");
    want(a.first_stage == b.first_stage, "first_stage");
    want(a.last_stage == b.last_stage, "last_stage");
    want(a.max_program_workspace_bytes == b.max_program_workspace_bytes,
         "max_program_workspace_bytes");
    want(a.exec_workspace_bytes == b.exec_workspace_bytes, "exec_workspace_bytes");
    want(a.max_staging_bytes == b.max_staging_bytes, "max_staging_bytes");
    want(a.arena_bytes == b.arena_bytes, "arena_bytes");
    want(a.host_weight_slots.size() == b.host_weight_slots.size(), "weight slot count");
    want(a.host_parameter_slots.size() == b.host_parameter_slots.size(),
         "parameter slot count");
    want(a.model.geometry.hidden_size == b.model.geometry.hidden_size, "geometry hidden");
    want(a.model.geometry.vocab_size == b.model.geometry.vocab_size, "geometry vocab");
    want(a.model.geometry.num_layers == b.model.geometry.num_layers, "geometry layers");
    for (std::size_t i = 0; i < rt::ProgramSet::kRowBucketCount; ++i) {
        check(same_program(a.program_set.programs[i], b.program_set.programs[i]),
              tag + " program bucket " + std::to_string(i));
    }
}

rt::ExecutorConfig make_exec_config() {
    rt::ExecutorConfig config;
    config.max_batch_rows = 16u;
    config.max_scheduled_requests = 1u;
    config.max_scheduled_output_rows = 1u;
    return config;
}

}  // namespace

int main() {
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
        std::printf("SKIP: no GPU available\n");
        return 77;
    }
    if (hipSetDevice(0) != hipSuccess) return 1;
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) return 1;

    std::error_code ec;
    const fs::path root = fs::temp_directory_path(ec) /
                          ("shelf_entry_parity_" + std::to_string(::getpid()));
    fs::remove_all(root, ec);

    tp_fixture::FixtureShape shape;
    const auto built = tp_fixture::build_fixture(root, shape);
    if (!built.ok()) {
        std::printf("FAIL: fixture: %s\n", built.message().c_str());
        return 1;
    }

    auto arena = shelf::gpu::GpuArena::create(0, 1024ull * 1024ull * 1024ull);
    if (!arena.ok()) {
        std::printf("FAIL: arena\n");
        return 1;
    }
    shelf::gpu::GpuArena gpu_arena = arena.release();

    const rt::ExecutorConfig exec_config = make_exec_config();

    auto loaded = shelf::models::LoadedModel::load(root.string(), gpu_arena, stream);
    if (!loaded.ok()) {
        std::printf("FAIL: load: %s\n", loaded.status().message().c_str());
        return 1;
    }
    shelf::models::LoadedModel model = loaded.release();

    auto single_plan = shelf_test::plan_loaded_model(model, 1u, exec_config);
    check(single_plan.ok(), "single plan");
    auto single_definition = model.build_model_definition(exec_config);
    check(single_definition.ok(), "single definition");
    if (!single_plan.ok() || !single_definition.ok()) {
        return 1;
    }

    rt::TpRankRuntimeConfig rank_config;
    rank_config.model_dir = root.string();
    rank_config.tp_size = 1u;
    rank_config.tp_rank = 0u;
    rank_config.device_id = 0;
    auto rank_model = shelf::qwen35::build_tp_rank_model(
        rank_config, gpu_arena, stream);
    check(rank_model.ok(), "dense rank model");
    if (!rank_model.ok()) {
        std::printf("rank: %s\n", rank_model.status().message().c_str());
        return 1;
    }
    auto rank_definition = rank_model.value()->build_model_definition(exec_config);
    check(rank_definition.ok(), "rank definition");
    if (!rank_definition.ok()) return 1;
    auto rank_plan =
        rt::plan_executor(std::move(rank_definition.value()), 1u);
    check(rank_plan.ok(), "rank plan");
    if (!rank_plan.ok()) return 1;

    auto stage_model = shelf::qwen35::build_pipeline_stage_model(
        root.string(), rt::PipelineStage{}, gpu_arena, stream, {});
    check(stage_model.ok(), "dense stage model");
    if (!stage_model.ok()) {
        std::printf("stage: %s\n", stage_model.status().message().c_str());
        return 1;
    }
    auto stage_definition = stage_model.value()->build_model_definition(exec_config);
    check(stage_definition.ok(), "stage definition");
    if (!stage_definition.ok()) return 1;
    auto stage_plan = rt::plan_executor(std::move(stage_definition.value()), 1u);
    check(stage_plan.ok(), "stage plan");
    if (!stage_plan.ok()) return 1;

    compare_plans(single_plan.value(), rank_plan.value(), "single-vs-rank");
    compare_plans(single_plan.value(), stage_plan.value(), "single-vs-stage");
    compare_plans(rank_plan.value(), stage_plan.value(), "rank-vs-stage");

    // Gate 3-B: arena_bytes is the sole source of required executor capacity. Creating the
    // executor from each path's plan must consume no more than the plan says, and the slack
    // must stay inside the per-allocation alignment padding the plan accounts for.
    const auto check_actual = [&](const rt::ExecutorPlan& plan, const char* tag) {
        auto kv_result = shelf::state::PagedKVPool::create(
            gpu_arena, 4u, 16u, 2u, 2u, 16u, shelf::kernel::KVCacheDType::BF16);
        if (!kv_result.ok()) {
            check(false, std::string(tag) + " kv pool: " + kv_result.status().message());
            return;
        }
        auto gdn_result = shelf::state::GdnStatePool::create(
            gpu_arena, 2u,
            shelf::state::GdnStatePoolLayout::make(2u, 2048u, 3u, 8u, 128u, 128u));
        if (!gdn_result.ok()) {
            check(false, std::string(tag) + " gdn pool: " + gdn_result.status().message());
            return;
        }
        auto seq_result = shelf::state::SequenceSlotPool::create(gpu_arena, 2u, 16u);
        if (!seq_result.ok()) {
            check(false, std::string(tag) + " seq pool: " + seq_result.status().message());
            return;
        }
        shelf::state::PagedKVPool kv_pool = kv_result.release();
        shelf::state::GdnStatePool gdn_pool = gdn_result.release();
        shelf::state::SequenceSlotPool seq_pool = seq_result.release();
        rt::ExecutorPlan plan_copy = plan;
        const std::size_t before = gpu_arena.used();
        auto created = rt::create_executor_from_plan(
            std::move(plan_copy), seq_pool, gdn_pool, kv_pool, gpu_arena);
        const std::size_t actual = gpu_arena.used() - before;
        if (!created.ok()) {
            check(false, std::string(tag) + " create: " + created.status().message());
            return;
        }
        std::printf("PLAN_ACTUAL %s planned=%zu actual=%zu\n", tag, plan.arena_bytes,
                    actual);
        check(actual <= plan.arena_bytes, std::string(tag) + " plan covers actual allocation");
        check(plan.arena_bytes - actual <= 4096u,
              std::string(tag) + " plan stays within alignment slack");
        auto shutdown = rt::executor_shutdown(created.value());
        check(shutdown.ok(), std::string(tag) + " shutdown");
    };

    check_actual(single_plan.value(), "single");
    check_actual(rank_plan.value(), "rank");
    check_actual(stage_plan.value(), "stage");

    std::printf("test_entry_point_parity: %s\n", g_failed == 0 ? "PASS" : "FAIL");
    return g_failed == 0 ? 0 : 1;
}
