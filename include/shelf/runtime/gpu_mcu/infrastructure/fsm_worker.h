#pragma once

#include <cstddef>
#include <cstdint>

namespace shelf::runtime::gpu_mcu {

inline constexpr const char* kGpuMcuFsmWorkerSymbol = "shelf_gpu_mcu_fsm_worker";
inline constexpr const char* kGpuMcuChainedWorkerSymbol = "shelf_gpu_mcu_chained_worker";
inline constexpr const char* kGpuMcuScalarWriterSymbol = "shelf_gpu_mcu_scalar_writer";
inline constexpr const char* kGpuMcuScalarReaderSymbol = "shelf_gpu_mcu_scalar_reader";
inline constexpr const char* kGpuMcuMoeSynthRouterSymbol = "shelf_gpu_mcu_moe_synth_router";
inline constexpr const char* kGpuMcuMoeSynthExpertSparseSymbol = "shelf_gpu_mcu_moe_synth_expert_sparse";
inline constexpr const char* kGpuMcuMoeSynthExpertDenseSymbol = "shelf_gpu_mcu_moe_synth_expert_dense";
inline constexpr const char* kGpuMcuSharedWgpCoopV120Symbol = "shelf_gpu_mcu_shared_wgp_coop_v120";
inline constexpr const char* kGpuMcuSharedWgpCoopV141Symbol = "shelf_gpu_mcu_shared_wgp_coop_v141";

struct GpuMcuFsmWorkerArgs {
    uint64_t output = 0;
    uint64_t device_completion = 0;
    uint64_t input = 0;
    uint64_t timestamps = 0;
    uint32_t value = 0;
    uint32_t element_count = 0;
    uint32_t generation = 0;
    uint32_t status_detail = 0;
    uint32_t work = 0;
    uint32_t flags = 0;
};

static_assert(sizeof(GpuMcuFsmWorkerArgs) == 56);
static_assert(offsetof(GpuMcuFsmWorkerArgs, output) == 0);
static_assert(offsetof(GpuMcuFsmWorkerArgs, device_completion) == 8);
static_assert(offsetof(GpuMcuFsmWorkerArgs, input) == 16);
static_assert(offsetof(GpuMcuFsmWorkerArgs, timestamps) == 24);
static_assert(offsetof(GpuMcuFsmWorkerArgs, value) == 32);
static_assert(offsetof(GpuMcuFsmWorkerArgs, element_count) == 36);
static_assert(offsetof(GpuMcuFsmWorkerArgs, generation) == 40);
static_assert(offsetof(GpuMcuFsmWorkerArgs, status_detail) == 44);
static_assert(offsetof(GpuMcuFsmWorkerArgs, work) == 48);
static_assert(offsetof(GpuMcuFsmWorkerArgs, flags) == 52);

struct GpuMcuScalarTestArgs {
    uint64_t table_ptr = 0;
    uint64_t output_ptr = 0;
    uint64_t device_completion = 0;
    uint32_t iteration_seed = 0;
    uint32_t word_count = 0;
    uint32_t generation = 0;
    uint32_t flags = 0;
};

static_assert(sizeof(GpuMcuScalarTestArgs) == 40);
static_assert(offsetof(GpuMcuScalarTestArgs, table_ptr) == 0);
static_assert(offsetof(GpuMcuScalarTestArgs, output_ptr) == 8);
static_assert(offsetof(GpuMcuScalarTestArgs, device_completion) == 16);
static_assert(offsetof(GpuMcuScalarTestArgs, iteration_seed) == 24);
static_assert(offsetof(GpuMcuScalarTestArgs, word_count) == 28);
static_assert(offsetof(GpuMcuScalarTestArgs, generation) == 32);
static_assert(offsetof(GpuMcuScalarTestArgs, flags) == 36);

struct GpuMcuMoeSynthRouterArgs {
    uint64_t hit_count_ptr = 0;
    uint64_t hit_rows_ptr = 0;
    uint64_t obs_ptr = 0;
    uint32_t desired_hit_count = 0;
    uint32_t desired_max_rows = 0;
};

static_assert(sizeof(GpuMcuMoeSynthRouterArgs) == 32);

struct GpuMcuMoeSynthExpertArgs {
    uint64_t obs_ptr = 0;
    uint64_t device_completion = 0;
    uint32_t generation = 0;
    uint32_t slot_index = 0;
};

static_assert(sizeof(GpuMcuMoeSynthExpertArgs) == 24);

struct GpuMcuSharedWgpProbeArgs {
    uint64_t barrier_counter_ptr = 0;
    uint64_t barrier_sense_ptr = 0;
    uint64_t timed_out_ptr = 0;
    uint64_t max_arrived_ptr = 0;
    uint64_t wgp_hits_ptr = 0;
    uint64_t completed_ptr = 0;
    uint32_t expected_blocks = 0;
    uint32_t barrier_rounds = 0;
    uint32_t watchdog_ticks = 0;
    uint32_t work_iters = 0;
};

static_assert(sizeof(GpuMcuSharedWgpProbeArgs) == 64);

}
