#include "mcu_batch_decode.h"
#include "mcu_mtp_verify.h"
#include <shelf/models/qwen4/model/megakernel_dispatch.h>

#include <shelf/inference/execution/mcu_moe_dispatch.h>
#include <shelf/inference/scheduling/scheduled_batch.h>

#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/kernels/optimized/linear/head_screen.h>
#include <shelf/runtime/gpu_mcu/execution/micro_fsm.h>
#include <shelf/runtime/gpu_mcu/execution/multi_req_batch_options.h>
#include <shelf/runtime/logit_bias.h>
#include <shelf/runtime/gpu_mcu/infrastructure/aql.h>
#include <shelf/runtime/gpu_mcu/infrastructure/cu_partition.h>
#include <shelf/runtime/gpu_mcu/infrastructure/worker_image.h>
#include <shelf/runtime/gpu_mcu/mcu_policy.h>
#include <shelf/runtime/gpu_mcu/workers/moe_exl3_abi.h>
#include <shelf/runtime/request_handle.h>
#include <shelf/runtime/tp/tp_argmax.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <unordered_set>

namespace shelf::qwen4 {
namespace {

namespace mcu = ::shelf::runtime::gpu_mcu;
namespace krn = ::shelf::kernel;
using ::shelf::execution::HostExecutionContext;
using ::shelf::runtime::ExecutionClass;
using ::shelf::runtime::ExecutionRole;
using ::shelf::runtime::KernelId;
using ::shelf::runtime::Program;
using ::shelf::runtime::WeightSlot;

constexpr uint32_t kBatchPlanNodes = 24u;
constexpr uint32_t kBatchHsStartPc = 1u;
constexpr uint32_t kBatchInt8StartPc = 11u;
constexpr uint32_t kBatchBackboneStartPc = 16u;
constexpr uint32_t kBatchEndPc = 19u;
constexpr uint16_t kSingleRowBase = 18u;
constexpr uint32_t kBatchVariants = kSingleRowBase + 3u;
constexpr uint32_t kBatchMaxUnique = mcu::kMultiReqMaxUnique;
constexpr uint32_t kBatchPtrSlots = 7u;
constexpr uint32_t kBatchGrid = mcu::kMultiReqR9700MaxCoopGrid;
constexpr uint32_t kBatchKernargSlots = 16u;
constexpr std::size_t kBatchSlotStride = 512u;

enum class BatchTailMode : uint8_t {
    HipBackboneOnly = 0u,
    HeadScreenExl3 = 1u,
    Int8W32 = 2u,
};

inline std::size_t align_up_256(std::size_t v) noexcept {
    return (v + 255u) & ~std::size_t{255u};
}

inline std::size_t head_screen_unique_count_offset(
    uint32_t rows, uint32_t vocab, uint32_t hidden, uint32_t hot) noexcept {
    const uint32_t groups = hidden >> 7u;
    const uint32_t nb = vocab >> 7u;
    const uint32_t eff_hot = hot > nb ? nb : hot;
    const std::size_t max_picks = static_cast<std::size_t>(rows) * eff_hot;
    const std::size_t max_unique = std::min<std::size_t>(max_picks, nb);
    const bool use_wmma = rows > 4u;
    std::size_t cur = 0u;
    if (!use_wmma) {
        cur = align_up_256(cur + static_cast<std::size_t>(rows) * hidden * sizeof(uint16_t));
        cur = align_up_256(cur + static_cast<std::size_t>(rows) * groups * sizeof(float));
    }
    cur = align_up_256(cur + static_cast<std::size_t>(rows) * groups * sizeof(float));
    cur = align_up_256(cur + static_cast<std::size_t>(rows) * nb * sizeof(float));
    cur = align_up_256(cur + max_picks * sizeof(int32_t));
    cur = align_up_256(cur + max_unique * sizeof(int32_t));
    cur = align_up_256(cur + max_unique * sizeof(uint64_t));
    return cur;
}

bool batch_pages_disjoint(const HostExecutionContext& ctx,
                          const krn::Qwen4_35bMegakernelArgs& args,
                          uint32_t max_steps,
                          const mcu::McuMultiReqBurstContext* burst = nullptr) {
    if (!ctx.scheduled_requests || max_steps == 0u) return false;
    const bool bf16 = args.kv_dtype == krn::KVCacheDType::BF16;
    const uint32_t page_tokens = bf16 ? args.kv_bf16.page_tokens : args.rotg4_page_tokens;
    const uint32_t page_count = bf16 ? args.kv_bf16.num_pages : args.rotg4_num_pages;
    if (!page_tokens || !page_count) return false;
    const bool use_fl = (burst != nullptr && burst->use_kv_freelist && max_steps > 1u);
    const uint32_t check_steps = use_fl ? 1u : max_steps;
    std::unordered_set<uint32_t> pages;
    for (uint32_t r = 0; r < ctx.actual_rows; ++r) {
        const auto* seq = ctx.scheduled_requests[r].sequence;
        const auto& req = ctx.staged_requests[r];
        if (!seq || !seq->is_usable() || seq->is_ring() ||
            !::shelf::runtime::request_handle_equal(seq->request_handle(), req.request_handle) ||
            req.prefix_length != seq->position ||
            (static_cast<uint64_t>(req.prefix_length) + check_steps - 1ull) / page_tokens >=
                seq->block_table.size() ||
            seq->block_table.size() > args.table.block_table_stride ||
            (use_fl && burst->row_initial_blocks[r] != seq->block_table.size())) {
            return false;
        }
        for (const auto page : seq->block_table) {
            if (page >= page_count || !pages.insert(page).second) return false;
        }
    }
    if (use_fl) {
        if (burst->kv_freelist_count > mcu::kMultiReqKvFreeListCap) return false;
        for (uint32_t i = 0u; i < burst->kv_freelist_count; ++i) {
            const uint32_t page = burst->kv_freelist_pages[i];
            if (page >= page_count || !pages.insert(page).second) return false;
        }
    }
    return true;
}

bool batch_greedy_sampling_eligible(const HostExecutionContext& ctx) noexcept {
    if (!ctx.sampled_ids_only || ctx.value_trace ||
        ::shelf::runtime::logit_bias_enabled() ||
        ctx.has_presence_penalty ||
        ctx.actual_outputs != ctx.actual_rows ||
        ctx.actual_sampled_outputs != ctx.actual_outputs ||
        ctx.actual_stochastic_outputs != 0u ||
        ctx.staged_requests == nullptr ||
        ctx.staged_request_count != ctx.actual_rows ||
        ctx.external_output_count < 3u ||
        ctx.external_outputs == nullptr ||
        ctx.external_outputs[2] == nullptr) {
        return false;
    }
    for (uint32_t i = 0u; i < ctx.staged_request_count; ++i) {
        const auto& req = ctx.staged_requests[i];
        if (req.output_index != i || req.output_count != 1u) return false;
        const auto& sampling = req.sampling;
        if (sampling.mode != 1u || sampling.reserved[1] != 0u) return false;
        ::shelf::runtime::TpGreedyProbe probe;
        probe.temperature = sampling.temperature;
        probe.top_p = sampling.top_p;
        probe.min_p = sampling.min_p;
        probe.presence_penalty = 0.0f;
        probe.top_k = sampling.top_k;
        probe.has_token_bitmask = sampling.token_bitmask != nullptr;
        if (!::shelf::runtime::tp_greedy_argmax_eligible(probe)) return false;
    }
    return true;
}

struct alignas(64) McuBatchDecodePayload {
    krn::Qwen4_35bMegakernelArgs decode_args{};
    mcu::McuHeadScreenVerifyArgs head_args{};
    mcu::McuMultiReqFinalizeArgs finalize_args{};
    mcu::McuMultiReqInt8LmHeadArgs int8_lm_args{};
    mcu::McuMultiReqPleGatherArgs ple_args{};
    mcu::McuMultiReqLoopStepArgs loop_step_args{};
    int32_t decode_tokens_dev[mcu::kMultiReqPrimaryMaxConcurrency]{};
    uint32_t decode_positions_dev[mcu::kMultiReqPrimaryMaxConcurrency]{};
    uint32_t decode_rope_positions_dev[mcu::kMultiReqPrimaryMaxConcurrency]{};
    uint32_t decode_slots_dev[mcu::kMultiReqPrimaryMaxConcurrency]{};
    uint32_t int8_active_blocks_dev = 0u;
    uint32_t loop_continue_flag = 0u;
};

struct McuBatchDecodeRuntime {
    int device = -1;
    bool initialized = false;
    uint32_t host_epoch = 0u;
    hipStream_t copy_stream = nullptr;
    mcu::GpuMcuCuPartition partition;
    mcu::GpuMcuAqlQueue queue;
    mcu::GpuMcuAqlCodeObject co_decode_rotg4;
    mcu::GpuMcuAqlCodeObject co_decode_bf16;
    mcu::GpuMcuAqlCodeObject co_decode_fp8;
    mcu::GpuMcuAqlCodeObject co_decode_m16_rotg4;
    mcu::GpuMcuAqlCodeObject co_decode_m16_bf16;
    mcu::GpuMcuAqlCodeObject co_decode_m16_fp8;
    std::array<mcu::GpuMcuAqlCodeObject, 3> co_single_row;
    mcu::GpuMcuAqlCodeObject co_finalize;
    mcu::GpuMcuAqlCodeObject co_hs_rot_prep;
    mcu::GpuMcuAqlCodeObject co_hs_fwd_r4;
    mcu::GpuMcuAqlCodeObject co_hs_rot_prep_wmma;
    mcu::GpuMcuAqlCodeObject co_hs_fwd_wmma;
    mcu::GpuMcuAqlCodeObject co_hs_pick;
    mcu::GpuMcuAqlCodeObject co_hs_dedup;
    mcu::GpuMcuAqlCodeObject co_hs_refine_argmax;
    mcu::GpuMcuAqlCodeObject co_lm_head_int8;
    mcu::GpuMcuAqlCodeObject co_lm_head_int8_wmma;
    mcu::GpuMcuAqlCodeObject co_ple_gather;
    mcu::GpuMcuAqlCodeObject co_loop_step;
    mcu::GpuMcuFsm fsm;

    void* vram_kernarg = nullptr;
    uint32_t* output_dummy = nullptr;
    uint64_t* timestamps_dummy = nullptr;
    uint64_t* chain_counter = nullptr;
    mcu::GpuMcuDeviceCompletion* completions = nullptr;
    mcu::McuPlanNode* plan = nullptr;
    mcu::McuKernelVariantDesc* variants = nullptr;
    mcu::GpuMcuRetainedPacket* retained = nullptr;
    mcu::McuKernargSourceDesc* sources = nullptr;
    mcu::McuRuntimeNodeBinding* bindings = nullptr;
    mcu::McuPtrArg* ptr_args = nullptr;
    mcu::GpuMcuFsmRunContext* device_run_ctx = nullptr;
    uint32_t* signals_host = nullptr;
    uint32_t* signals_dev = nullptr;

    McuBatchDecodePayload* dev_payload = nullptr;
    krn::Qwen4_35bCtrl* dev_decode_ctrl = nullptr;
    int8_t* hs_x_codes = nullptr;
    float* hs_x_scales = nullptr;
    void* hs_scratch = nullptr;
    std::size_t hs_scratch_bytes = 0u;
    float* refine_max_val = nullptr;
    int32_t* refine_max_id = nullptr;
    int32_t* dev_output_ring = nullptr;
    mcu::McuMultiReqStepOutput* host_step_out = nullptr;
    mcu::McuMultiReqStepOutput* dev_step_out = nullptr;
    mcu::McuMultiReqLoopState* host_loop_state = nullptr;
    mcu::McuMultiReqLoopState* dev_loop_state = nullptr;
    mcu::McuMultiReqKvFreeList* host_kv_freelist = nullptr;
    mcu::McuMultiReqKvFreeList* dev_kv_freelist = nullptr;

    uint32_t int8_grid_limit = 0u;
    uint32_t int8_wmma_grid_limit = 0u;
    uint32_t refine_occ = 0u;
    uint32_t refine_chain_limit = 0u;
    uint32_t last_bind_rows = 0u;
    uint16_t last_bind_var = 0xFFFFu;
    uint16_t last_bind_lm_var = 0xFFFFu;
    uint32_t last_bind_vocab = 0u;
    uint32_t last_bind_hidden = 0u;
    uint32_t last_bind_max_unique = 0u;
    uint32_t active_batch_grid = kBatchGrid;
    bool single_row_grid = false;
    uint32_t last_bind_int8_blocks = 0u;
    uint32_t last_bind_ple_blocks = 0u;
    bool last_bind_ple_enabled = false;
    BatchTailMode last_bind_mode = BatchTailMode::HipBackboneOnly;
    bool bindings_uploaded = false;

    std::array<uint64_t, mcu::kMultiReqMaxSlots> ring_seq_key{};
    std::array<uint32_t, mcu::kMultiReqMaxSlots> ring_cursor{};

    Status init(int dev) {
        if (initialized) return Status::make_ok();
        device = dev;
        host_epoch = 0u;
        bindings_uploaded = false;
        ring_seq_key.fill(0u);
        ring_cursor.fill(0u);
        if (hipStreamCreateWithFlags(&copy_stream, hipStreamNonBlocking) != hipSuccess) {
            return Status::hip_error("hipStreamCreateWithFlags(mcu batch decode)",
                                     "create failed", __FILE__, __LINE__);
        }
        const mcu::GpuMcuWorkerImage img_bd_g124 = mcu::gpu_mcu_qwen4_batch_decode_image();
        const mcu::GpuMcuWorkerImage img_bd_g128 = mcu::gpu_mcu_qwen4_batch_decode_g128_image();
        const mcu::GpuMcuWorkerImage img_bd_m16_g124 = mcu::gpu_mcu_qwen4_batch_decode_m16_image();
        const mcu::GpuMcuWorkerImage img_bd_m16_g128 = mcu::gpu_mcu_qwen4_batch_decode_m16_g128_image();
        const mcu::GpuMcuWorkerImage img_hs = mcu::gpu_mcu_head_screen_image();

        constexpr std::array single_symbols{
            mcu::kGpuMcuQwen4BatchDecodeSingleRotG4G124Symbol,
            mcu::kGpuMcuQwen4BatchDecodeBf16G124Symbol,
            mcu::kGpuMcuQwen4BatchDecodeFp8G124Symbol};
        const bool allow_single = mcu::mcu_batch_decode_min_rows() == 1u;
        (void)mcu::resolve_runtime_mcu_policy(dev, /*emit_startup_log=*/true);
        bool use_shared_wgp = false;
        if (mcu::gpu_mcu_shared_wgp_env_enabled()) {
            auto fsm_res = mcu::gpu_mcu_query_fsm_kernel_resource(mcu::kGpuMcuQwen4FsmDynamicLdsBytes);
            use_shared_wgp =
                fsm_res.ok() &&
                (!allow_single || mcu::gpu_mcu_coop_image_fits(
                    dev, img_bd_g124, {single_symbols[0], single_symbols[1], single_symbols[2]},
                    kBatchGrid, &fsm_res.value())) &&
                mcu::gpu_mcu_coop_image_fits(
                    dev, img_bd_g128, {mcu::kGpuMcuQwen4BatchDecodeRotG4G128Symbol,
                                       mcu::kGpuMcuQwen4BatchDecodeBf16G128Symbol,
                                       mcu::kGpuMcuQwen4BatchDecodeFp8G128Symbol},
                    krn::kQwen4_35bGrid, &fsm_res.value()) &&
                mcu::gpu_mcu_coop_image_fits(
                    dev, img_bd_m16_g128, {mcu::kGpuMcuQwen4BatchDecodeM16RotG4G128Symbol,
                                           mcu::kGpuMcuQwen4BatchDecodeM16Bf16G128Symbol,
                                           mcu::kGpuMcuQwen4BatchDecodeM16Fp8G128Symbol},
                    krn::kQwen4_35bGrid, &fsm_res.value());
        }
        active_batch_grid = use_shared_wgp ? krn::kQwen4_35bGrid : kBatchGrid;
        single_row_grid = allow_single;
        const uint32_t variant_count = single_row_grid ? kBatchVariants : kSingleRowBase;
        const size_t ctrl_bytes = sizeof(krn::Qwen4_35bCtrl) * (single_row_grid ? 2u : 1u);

        auto part = mcu::GpuMcuCuPartition::create(
            dev, mcu::kMultiReqR9700McuWgps, use_shared_wgp);
        if (!part.ok()) { (void)shutdown(); return part.status(); }
        partition = part.release();

        auto q = mcu::GpuMcuAqlQueue::create_with_mask(
            dev, mcu::AqlQueueOwner::GpuMcu, mcu::kAqlDefaultQueueSize,
            partition.hsa_worker_cu_mask_view());
        if (!q.ok()) { (void)shutdown(); return q.status(); }
        queue = q.release();

        const mcu::GpuMcuWorkerImage img_bd = use_shared_wgp ? img_bd_g128 : img_bd_g124;
        const mcu::GpuMcuWorkerImage img_bd_m16 = use_shared_wgp ? img_bd_m16_g128 : img_bd_m16_g124;
        const char* sym_rotg4 = use_shared_wgp ? mcu::kGpuMcuQwen4BatchDecodeRotG4G128Symbol
                                               : mcu::kGpuMcuQwen4BatchDecodeRotG4G124Symbol;
        const char* sym_bf16 = use_shared_wgp ? mcu::kGpuMcuQwen4BatchDecodeBf16G128Symbol
                                              : mcu::kGpuMcuQwen4BatchDecodeBf16G124Symbol;
        const char* sym_fp8 = use_shared_wgp ? mcu::kGpuMcuQwen4BatchDecodeFp8G128Symbol
                                             : mcu::kGpuMcuQwen4BatchDecodeFp8G124Symbol;
        const char* sym_m16_rotg4 = use_shared_wgp ? mcu::kGpuMcuQwen4BatchDecodeM16RotG4G128Symbol
                                                   : mcu::kGpuMcuQwen4BatchDecodeM16RotG4G124Symbol;
        const char* sym_m16_bf16 = use_shared_wgp ? mcu::kGpuMcuQwen4BatchDecodeM16Bf16G128Symbol
                                                  : mcu::kGpuMcuQwen4BatchDecodeM16Bf16G124Symbol;
        const char* sym_m16_fp8 = use_shared_wgp ? mcu::kGpuMcuQwen4BatchDecodeM16Fp8G128Symbol
                                                 : mcu::kGpuMcuQwen4BatchDecodeM16Fp8G124Symbol;

        if (!use_shared_wgp) {
            auto check_img = [&](const mcu::GpuMcuWorkerImage& img,
                                 std::initializer_list<const char*> syms) -> bool {
                hipModule_t module = nullptr;
                if (hipModuleLoadData(&module, img.data) != hipSuccess) return false;
                bool ok = true;
                for (const auto* symbol : syms) {
                    hipFunction_t fn = nullptr;
                    int blocks = 0;
                    if (hipModuleGetFunction(&fn, module, symbol) != hipSuccess ||
                        hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, 256, 0) != hipSuccess ||
                        blocks < static_cast<int>(mcu::kMultiReqR9700MaxCoopPerWgp)) {
                        ok = false;
                        break;
                    }
                }
                return hipModuleUnload(module) == hipSuccess && ok;
            };
            const bool fits =
                partition.worker_wgp_count() == mcu::kMultiReqR9700WorkerWgps &&
                check_img(img_bd, {sym_rotg4, sym_bf16, sym_fp8}) &&
                (!allow_single || check_img(img_bd_g124, {single_symbols[0]})) &&
                check_img(img_bd_m16, {sym_m16_rotg4, sym_m16_bf16, sym_m16_fp8});
            if (!fits) {
                (void)shutdown();
                return Status::invalid_state("MCU decode grid exceeds worker capacity", __FILE__, __LINE__);
            }
        }
        auto occupancy = [](hipModule_t mod, const char* symbol, int threads) -> uint32_t {
            hipFunction_t fn = nullptr;
            int blocks = 0;
            if (hipModuleGetFunction(&fn, mod, symbol) != hipSuccess ||
                hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, threads, 0) != hipSuccess ||
                blocks < 1) return 0u;
            return static_cast<uint32_t>(blocks);
        };
        hipModule_t tail = nullptr;
        if (hipModuleLoadData(&tail, img_bd_g124.data) != hipSuccess) {
            (void)shutdown();
            return Status::invalid_state("cannot inspect MCU batch tail", __FILE__, __LINE__);
        }
        const auto lm = occupancy(tail, mcu::kGpuMcuQwen4BatchLmHeadInt8W32Symbol, 256);
        const auto lm_wmma = occupancy(tail, mcu::kGpuMcuQwen4BatchLmHeadInt8W32WmmaSymbol, 256);
        const auto loop = occupancy(tail, mcu::kGpuMcuQwen4BatchLoopStepSymbol, 256);
        if (hipModuleUnload(tail) != hipSuccess || !lm || !lm_wmma || !loop ||
            hipModuleLoadData(&tail, img_hs.data) != hipSuccess) {
            (void)shutdown();
            return Status::invalid_state("invalid MCU batch tail capacity", __FILE__, __LINE__);
        }
        const auto pick = occupancy(tail, mcu::kGpuMcuHeadScreenPickSymbol, 512);
        const auto dedup = occupancy(tail, mcu::kGpuMcuHeadScreenDedupSymbol, 256);
        const auto refine = occupancy(tail, mcu::kGpuMcuHeadScreenRefineArgmaxSymbol, 256);
        if (hipModuleUnload(tail) != hipSuccess || !pick || !dedup || !refine) {
            (void)shutdown();
            return Status::invalid_state("invalid MCU HeadScreen capacity", __FILE__, __LINE__);
        }
        constexpr uint32_t workers = mcu::kMultiReqR9700WorkerWgps;
        int8_grid_limit = std::min(mcu::kMultiReqInt8LmHeadBlocks, workers * std::min(lm, loop) - 1u);
        int8_wmma_grid_limit = std::min(mcu::kMultiReqInt8LmHeadBlocks, workers * std::min(lm_wmma, loop) - 1u);
        refine_occ = refine;
        refine_chain_limit = (workers - 4u - 2u) * refine;
        auto r0 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_bd.data, img_bd.bytes, sym_rotg4);
        auto r1 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_bd.data, img_bd.bytes, sym_bf16);
        auto r2 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_bd.data, img_bd.bytes, sym_fp8);
        auto r3 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_bd_g124.data, img_bd_g124.bytes, mcu::kGpuMcuQwen4BatchDecodeFinalizeSymbol);
        auto r4 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_hs.data, img_hs.bytes, mcu::kGpuMcuHeadScreenRotatePrepSymbol);
        auto r5 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_hs.data, img_hs.bytes, mcu::kGpuMcuHeadScreenFwdR4Symbol);
        auto r6 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_hs.data, img_hs.bytes, mcu::kGpuMcuHeadScreenPickSymbol);
        auto r7 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_hs.data, img_hs.bytes, mcu::kGpuMcuHeadScreenDedupSymbol);
        auto r8 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_hs.data, img_hs.bytes, mcu::kGpuMcuHeadScreenRefineArgmaxSymbol);
        auto r9 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_bd_g124.data, img_bd_g124.bytes, mcu::kGpuMcuQwen4BatchLmHeadInt8W32Symbol);
        auto r10 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_bd_g124.data, img_bd_g124.bytes, mcu::kGpuMcuQwen4BatchPleGatherSymbol);
        auto r11 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_bd_g124.data, img_bd_g124.bytes, mcu::kGpuMcuQwen4BatchLoopStepSymbol);
        auto r12 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_bd_m16.data, img_bd_m16.bytes, sym_m16_rotg4);
        auto r13 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_bd_m16.data, img_bd_m16.bytes, sym_m16_bf16);
        auto r14 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_bd_m16.data, img_bd_m16.bytes, sym_m16_fp8);
        auto r15 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_bd_g124.data, img_bd_g124.bytes, mcu::kGpuMcuQwen4BatchLmHeadInt8W32WmmaSymbol);
        auto r16 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_bd_g124.data, img_bd_g124.bytes, mcu::kGpuMcuQwen4BatchHeadScreenRotatePrepWmmaSymbol);
        auto r17 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_bd_g124.data, img_bd_g124.bytes, mcu::kGpuMcuQwen4BatchHeadScreenFwdWmmaSymbol);
        if (!r0.ok() || !r1.ok() || !r2.ok() || !r3.ok() || !r4.ok() ||
            !r5.ok() || !r6.ok() || !r7.ok() || !r8.ok() || !r9.ok() ||
            !r10.ok() || !r11.ok() || !r12.ok() || !r13.ok() || !r14.ok() ||
            !r15.ok() || !r16.ok() || !r17.ok()) {
            (void)shutdown();
            return Status::invalid_state("failed to load GPU-MCU batch decode HSACO kernels",
                                         __FILE__, __LINE__);
        }
        co_decode_rotg4 = r0.release();
        co_decode_bf16 = r1.release();
        co_decode_fp8 = r2.release();
        co_finalize = r3.release();
        co_hs_rot_prep = r4.release();
        co_hs_fwd_r4 = r5.release();
        co_hs_pick = r6.release();
        co_hs_dedup = r7.release();
        co_hs_refine_argmax = r8.release();
        co_lm_head_int8 = r9.release();
        co_ple_gather = r10.release();
        co_loop_step = r11.release();
        co_decode_m16_rotg4 = r12.release();
        co_decode_m16_bf16 = r13.release();
        co_decode_m16_fp8 = r14.release();
        co_lm_head_int8_wmma = r15.release();
        co_hs_rot_prep_wmma = r16.release();
        co_hs_fwd_wmma = r17.release();

        hs_scratch_bytes = std::max(
            krn::head_screen_scratch_bytes(4u, 262144u, 4096u, 64u),
            krn::head_screen_scratch_bytes(mcu::kMultiReqPrimaryMaxConcurrency, 262144u, 4096u, 64u));
        if (hs_scratch_bytes < 512u * 1024u) hs_scratch_bytes = 512u * 1024u;

        const std::size_t output_ring_bytes =
            static_cast<std::size_t>(mcu::kMultiReqMaxSlots) *
            mcu::kMultiReqDefaultOutputRingCap * sizeof(int32_t);

        if (hipMalloc(&vram_kernarg, kBatchSlotStride * kBatchKernargSlots) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&output_dummy), 16u * sizeof(uint32_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&timestamps_dummy), 64u * sizeof(uint64_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&chain_counter), 2u * sizeof(uint64_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&completions), 4u * sizeof(mcu::GpuMcuDeviceCompletion)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&plan), kBatchPlanNodes * sizeof(mcu::McuPlanNode)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&variants), kBatchVariants * sizeof(mcu::McuKernelVariantDesc)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&retained), kBatchVariants * sizeof(mcu::GpuMcuRetainedPacket)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&sources), kBatchPlanNodes * sizeof(mcu::McuKernargSourceDesc)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&bindings), kBatchPlanNodes * sizeof(mcu::McuRuntimeNodeBinding)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&ptr_args), kBatchPtrSlots * sizeof(mcu::McuPtrArg)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&device_run_ctx), sizeof(mcu::GpuMcuFsmRunContext)) != hipSuccess ||
            hipHostMalloc(reinterpret_cast<void**>(&signals_host), 8u * sizeof(uint32_t),
                          hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess ||
            hipHostGetDevicePointer(reinterpret_cast<void**>(&signals_dev),
                                    signals_host, 0u) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&dev_payload), sizeof(McuBatchDecodePayload)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&dev_decode_ctrl), ctrl_bytes) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&hs_x_codes),
                      mcu::kMultiReqPrimaryMaxConcurrency * 4096u) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&hs_x_scales),
                      mcu::kMultiReqPrimaryMaxConcurrency * 32u * sizeof(float)) != hipSuccess ||
            hipMalloc(&hs_scratch, hs_scratch_bytes) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&refine_max_val),
                      mcu::kMultiReqPrimaryMaxConcurrency * kBatchMaxUnique * sizeof(float)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&refine_max_id),
                      mcu::kMultiReqPrimaryMaxConcurrency * kBatchMaxUnique * sizeof(int32_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&dev_output_ring), output_ring_bytes) != hipSuccess ||
            hipHostMalloc(reinterpret_cast<void**>(&host_step_out), sizeof(mcu::McuMultiReqStepOutput),
                          hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess ||
            hipHostGetDevicePointer(reinterpret_cast<void**>(&dev_step_out),
                                    host_step_out, 0u) != hipSuccess ||
            hipHostMalloc(reinterpret_cast<void**>(&host_loop_state), sizeof(mcu::McuMultiReqLoopState),
                          hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess ||
            hipHostGetDevicePointer(reinterpret_cast<void**>(&dev_loop_state),
                                    host_loop_state, 0u) != hipSuccess ||
            hipHostMalloc(reinterpret_cast<void**>(&host_kv_freelist), sizeof(mcu::McuMultiReqKvFreeList),
                          hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess ||
            hipHostGetDevicePointer(reinterpret_cast<void**>(&dev_kv_freelist),
                                    host_kv_freelist, 0u) != hipSuccess) {
            (void)shutdown();
            return Status::hip_error("hipMalloc(mcu batch decode runtime)", "allocation failed",
                                     __FILE__, __LINE__);
        }

        if (hipMemsetAsync(vram_kernarg, 0, kBatchSlotStride * kBatchKernargSlots, copy_stream) != hipSuccess ||
            hipMemsetAsync(output_dummy, 0, 16u * sizeof(uint32_t), copy_stream) != hipSuccess ||
            hipMemsetAsync(timestamps_dummy, 0, 64u * sizeof(uint64_t), copy_stream) != hipSuccess ||
            hipMemsetAsync(chain_counter, 0, 2u * sizeof(uint64_t), copy_stream) != hipSuccess ||
            hipMemsetAsync(completions, 0, 4u * sizeof(mcu::GpuMcuDeviceCompletion), copy_stream) != hipSuccess ||
            hipMemsetAsync(device_run_ctx, 0, sizeof(mcu::GpuMcuFsmRunContext), copy_stream) != hipSuccess ||
            hipMemsetAsync(dev_decode_ctrl, 0, ctrl_bytes, copy_stream) != hipSuccess ||
            hipMemsetAsync(dev_output_ring, 0, output_ring_bytes, copy_stream) != hipSuccess) {
            (void)shutdown();
            return Status::hip_error("hipMemsetAsync(mcu batch decode)", "initialization failed",
                                     __FILE__, __LINE__);
        }
        std::memset(signals_host, 0, 8u * sizeof(uint32_t));
        *host_step_out = mcu::McuMultiReqStepOutput{};
        *host_loop_state = mcu::McuMultiReqLoopState{};
        *host_kv_freelist = mcu::McuMultiReqKvFreeList{};

        std::array<mcu::McuPtrArg, kBatchPtrSlots> h_ptrs{};
        h_ptrs[0].ptr = reinterpret_cast<uint64_t>(&dev_payload->decode_args);
        h_ptrs[1].ptr = reinterpret_cast<uint64_t>(&dev_payload->head_args);
        h_ptrs[2].ptr = reinterpret_cast<uint64_t>(&dev_payload->finalize_args);
        h_ptrs[3].ptr = reinterpret_cast<uint64_t>(&dev_payload->int8_lm_args);
        h_ptrs[4].ptr = reinterpret_cast<uint64_t>(&dev_payload->ple_args);
        h_ptrs[5].ptr = reinterpret_cast<uint64_t>(&dev_payload->loop_step_args);
        h_ptrs[6].ptr = reinterpret_cast<uint64_t>(&dev_payload->loop_continue_flag);

        std::array<mcu::McuPlanNode, kBatchPlanNodes> h_plan{};
        std::array<mcu::McuKernargSourceDesc, kBatchPlanNodes> h_srcs{};
        std::array<mcu::McuRuntimeNodeBinding, kBatchPlanNodes> h_bind{};

        auto set_src = [&](uint32_t pc, uint32_t ptr_idx) {
            h_srcs[pc] = mcu::McuKernargSourceDesc{
                reinterpret_cast<uint64_t>(ptr_args + ptr_idx),
                sizeof(mcu::McuPtrArg), mcu::kMcuKernargSourcePrepared};
        };
        const uint32_t kHwBar = mcu::kMcuNodeDispatch;
        const uint32_t kChain =
            mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable;
        const uint32_t kChainSig =
            mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
            mcu::kMcuNodeChainSignal;
        const uint32_t kHwBarSig =
            mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
            mcu::kMcuNodeForceBarrier | mcu::kMcuNodeChainSignal;
        auto def = [&](uint32_t pc, uint16_t var_id, uint32_t flags, int32_t ptr_idx,
                       uint16_t next_pc = 0xFFFFu) {
            h_plan[pc].variant_id = var_id;
            h_plan[pc].completion_slot = 0u;
            h_plan[pc].flags = flags;
            h_plan[pc].next = (next_pc == 0xFFFFu) ? static_cast<uint16_t>(pc + 1u) : next_pc;
            if (ptr_idx >= 0) set_src(pc, static_cast<uint32_t>(ptr_idx));
            h_bind[pc].enabled = 1u;
            h_bind[pc].variant_id = var_id;
            h_bind[pc].variant_override = 0xFFFFFFFFu;
            h_bind[pc].workgroup_count_x = 1u;
            h_bind[pc].workgroup_count_y = 1u;
            h_bind[pc].workgroup_count_z = 1u;
        };

        def(0u, 10u, kHwBar, 4);
        def(1u, 0u, kHwBar, 0);
        def(2u, 4u, kHwBar, 1);
        def(3u, 5u, kHwBar, 1);
        def(4u, 6u, kChain, 1);
        def(5u, 7u, kChain, 1);
        def(6u, 8u, kChain, 1, 18u);
        def(18u, 8u, kHwBar, 1, 7u);
        def(7u, 11u, kChainSig, 5);
        def(8u, 0u, mcu::kMcuNodeWaitChain, -1);
        def(9u, static_cast<uint16_t>(kBatchHsStartPc), mcu::kMcuNodeMtpLoopBranch, 6, kBatchEndPc);

        def(10u, 10u, kHwBar, 4);
        def(11u, 0u, kHwBar, 0);
        def(12u, 9u, kChain, 3);
        def(13u, 11u, kChainSig, 5);
        def(14u, 0u, mcu::kMcuNodeWaitChain, -1);
        def(15u, static_cast<uint16_t>(kBatchInt8StartPc), mcu::kMcuNodeMtpLoopBranch, 6, kBatchEndPc);

        def(16u, 0u, kHwBarSig, 0);
        def(17u, 0u, mcu::kMcuNodeWaitChain, -1, kBatchEndPc);

        for (uint32_t pc = kBatchEndPc; pc < kBatchPlanNodes; ++pc) {
            h_plan[pc].flags = mcu::kMcuNodeEnd;
            h_bind[pc].enabled = 1u;
        }

        const mcu::AqlMemoryPolicy wp = mcu::kMcuAgentAqlPolicy;
        std::array<mcu::McuKernelVariantDesc, kBatchVariants> h_vars{
            mcu::make_kernel_variant(0u, co_decode_rotg4.metadata(), 0u, 256u, active_batch_grid, wp),
            mcu::make_kernel_variant(1u, co_decode_bf16.metadata(), 0u, 256u, active_batch_grid, wp),
            mcu::make_kernel_variant(2u, co_decode_fp8.metadata(), 0u, 256u, active_batch_grid, wp),
            mcu::make_kernel_variant(3u, co_finalize.metadata(), 0u, 256u, 1u, wp),
            mcu::make_kernel_variant(4u, co_hs_rot_prep.metadata(), 0u, 128u, 4u, wp,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 16u, 1u),
            mcu::make_kernel_variant(5u, co_hs_fwd_r4.metadata(), 0u, 128u, 1940u, wp),
            mcu::make_kernel_variant(6u, co_hs_pick.metadata(), 0u, 512u, mcu::kMultiReqPrimaryMaxConcurrency, wp),
            mcu::make_kernel_variant(7u, co_hs_dedup.metadata(), 0u, 256u, 1u, wp),
            mcu::make_kernel_variant(8u, co_hs_refine_argmax.metadata(), 0u, 256u, kBatchMaxUnique, wp),
            mcu::make_kernel_variant(9u, co_lm_head_int8.metadata(), 0u, 256u, mcu::kMultiReqInt8LmHeadBlocks, wp),
            mcu::make_kernel_variant(10u, co_ple_gather.metadata(), 0u, 256u,
                                     (mcu::kMultiReqPrimaryMaxConcurrency * mcu::kMultiReqMaxPleHeads + 63u) / 64u, wp),
            mcu::make_kernel_variant(11u, co_loop_step.metadata(), 0u, 256u, 1u, wp),
            mcu::make_kernel_variant(12u, co_decode_m16_rotg4.metadata(), 0u, 256u, active_batch_grid, wp),
            mcu::make_kernel_variant(13u, co_decode_m16_bf16.metadata(), 0u, 256u, active_batch_grid, wp),
            mcu::make_kernel_variant(14u, co_decode_m16_fp8.metadata(), 0u, 256u, active_batch_grid, wp),
            mcu::make_kernel_variant(15u, co_lm_head_int8_wmma.metadata(), 0u, 256u, mcu::kMultiReqInt8LmHeadBlocks, wp),
            mcu::make_kernel_variant(16u, co_hs_rot_prep_wmma.metadata(), 0u, 32u,
                                     mcu::kMultiReqPrimaryMaxConcurrency, wp,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 16u, 1u),
            mcu::make_kernel_variant(17u, co_hs_fwd_wmma.metadata(), 0u, 256u, 1940u, wp),
        };
        if (single_row_grid) {
            for (uint16_t i = 0; i < single_symbols.size(); ++i) {
                auto code = mcu::GpuMcuAqlCodeObject::load_memory(
                    queue, img_bd_g124.data, img_bd_g124.bytes, single_symbols[i]);
                if (!code.ok()) {
                    (void)shutdown();
                    return code.status();
                }
                co_single_row[i] = code.release();
                const uint16_t id = kSingleRowBase + i;
                h_vars[id] = mcu::make_kernel_variant(id, co_single_row[i].metadata(), 0u, 256u, kBatchGrid, wp);
            }
        }
        std::array<mcu::GpuMcuRetainedPacket, kBatchVariants> h_ret{};
        for (uint32_t i = 0u; i < kBatchVariants; ++i) h_ret[i] = h_vars[i].packet;

        if (hipMemcpyAsync(ptr_args, h_ptrs.data(), sizeof(h_ptrs),
                           hipMemcpyHostToDevice, copy_stream) != hipSuccess ||
            hipMemcpyAsync(plan, h_plan.data(), sizeof(h_plan),
                           hipMemcpyHostToDevice, copy_stream) != hipSuccess ||
            hipMemcpyAsync(variants, h_vars.data(), sizeof(h_vars),
                           hipMemcpyHostToDevice, copy_stream) != hipSuccess ||
            hipMemcpyAsync(retained, h_ret.data(), sizeof(h_ret),
                           hipMemcpyHostToDevice, copy_stream) != hipSuccess ||
            hipMemcpyAsync(sources, h_srcs.data(), sizeof(h_srcs),
                           hipMemcpyHostToDevice, copy_stream) != hipSuccess ||
            hipMemcpyAsync(bindings, h_bind.data(), sizeof(h_bind),
                           hipMemcpyHostToDevice, copy_stream) != hipSuccess ||
            hipStreamSynchronize(copy_stream) != hipSuccess) {
            (void)shutdown();
            return Status::hip_error("hipMemcpyAsync(mcu batch decode tables)", "upload failed",
                                     __FILE__, __LINE__);
        }

        auto f = mcu::GpuMcuFsm::create_aql(dev, partition.hsa_control_cu_mask_view());
        if (!f.ok()) { (void)shutdown(); return f.status(); }
        fsm = f.release();

        mcu::GpuMcuFsmConfig cfg{};
        cfg.queue = queue.device_queue_view();
        cfg.plan = plan;
        cfg.node_count = kBatchPlanNodes;
        cfg.plan_id = 0x4d524234u;
        cfg.variants = variants;
        cfg.variant_count = variant_count;
        cfg.runtime_node_bindings = bindings;
        cfg.runtime_node_binding_count = kBatchPlanNodes;
        cfg.kernarg_sources = sources;
        cfg.kernarg_source_count = kBatchPlanNodes;
        cfg.retained = retained;
        cfg.retained_count = variant_count;
        cfg.kernarg_base = reinterpret_cast<uint64_t>(vram_kernarg);
        cfg.kernarg_slot_stride = kBatchSlotStride;
        cfg.kernarg_slot_count = kBatchKernargSlots;
        cfg.completions = completions;
        cfg.completion_count = 4u;
        cfg.output_base = reinterpret_cast<uint64_t>(output_dummy);
        cfg.timestamps_base = reinterpret_cast<uint64_t>(timestamps_dummy);
        cfg.template_source = 1u;
        cfg.lds_budget_bytes = mcu::kGpuMcuQwen4FsmDynamicLdsBytes;
        cfg.barrier = 1u;
        cfg.prepared_enabled = 1u;
        cfg.idle_sleep = 1u;
        cfg.chain_enabled = 1u;
        cfg.chain_counter = chain_counter;
        cfg.chain_max_rows = 32u;
        cfg.active_rows = 1u;
        cfg.queue_ahead_depth = 32u;
        cfg.doorbell_mode = static_cast<uint32_t>(mcu::McuDoorbellMode::coalesce);
        cfg.doorbell_batch = 8u;
        cfg.start_signal = signals_dev + 0;
        cfg.done_signal = signals_dev + 1;
        cfg.result_code = signals_dev + 2;
        cfg.external_active_rows = signals_dev + 3;
        cfg.external_pc_range = signals_dev + 4;
        cfg.device_run_ctx = device_run_ctx;
        cfg.external_signal_agent_scope = 0u;

        if (const Status st = fsm.configure(cfg); !st.ok()) {
            (void)shutdown();
            return st;
        }
        if (const Status st = fsm.start(); !st.ok()) {
            (void)shutdown();
            return st;
        }
        initialized = true;
        return Status::make_ok();
    }

    Status shutdown() noexcept {
        Status first = Status::make_ok();
        auto note = [&](Status s) { if (!s.ok() && first.ok()) first = s; };
        if (fsm.valid()) {
            initialized = false;
            note(fsm.shutdown(&queue));
            if (fsm.valid()) return first;
        }
        note(queue.shutdown());
        if (copy_stream != nullptr) {
            if (hipStreamDestroy(copy_stream) != hipSuccess) {
                note(Status::hip_error("hipStreamDestroy(mcu batch decode)", "destroy failed",
                                       __FILE__, __LINE__));
            }
            copy_stream = nullptr;
        }
        auto free_dev = [&](auto*& p) {
            if (p != nullptr) {
                if (hipFree(p) != hipSuccess) {
                    note(Status::hip_error("hipFree(mcu batch decode)", "free failed",
                                           __FILE__, __LINE__));
                }
                p = nullptr;
            }
        };
        free_dev(vram_kernarg);
        free_dev(output_dummy);
        free_dev(timestamps_dummy);
        free_dev(chain_counter);
        free_dev(completions);
        free_dev(plan);
        free_dev(variants);
        free_dev(retained);
        free_dev(sources);
        free_dev(bindings);
        free_dev(ptr_args);
        free_dev(device_run_ctx);
        free_dev(dev_payload);
        free_dev(dev_decode_ctrl);
        free_dev(hs_x_codes);
        free_dev(hs_x_scales);
        free_dev(hs_scratch);
        free_dev(refine_max_val);
        free_dev(refine_max_id);
        free_dev(dev_output_ring);
        if (signals_host != nullptr) {
            if (hipHostFree(signals_host) != hipSuccess) {
                note(Status::hip_error("hipHostFree(mcu batch signals)", "free failed",
                                       __FILE__, __LINE__));
            }
            signals_host = nullptr;
            signals_dev = nullptr;
        }
        if (host_step_out != nullptr) {
            if (hipHostFree(host_step_out) != hipSuccess) {
                note(Status::hip_error("hipHostFree(mcu batch step_out)", "free failed",
                                       __FILE__, __LINE__));
            }
            host_step_out = nullptr;
            dev_step_out = nullptr;
        }
        if (host_loop_state != nullptr) {
            if (hipHostFree(host_loop_state) != hipSuccess) {
                note(Status::hip_error("hipHostFree(mcu batch loop_state)", "free failed",
                                       __FILE__, __LINE__));
            }
            host_loop_state = nullptr;
            dev_loop_state = nullptr;
        }
        if (host_kv_freelist != nullptr) {
            if (hipHostFree(host_kv_freelist) != hipSuccess) {
                note(Status::hip_error("hipHostFree(mcu batch kv_freelist)", "free failed",
                                       __FILE__, __LINE__));
            }
            host_kv_freelist = nullptr;
            dev_kv_freelist = nullptr;
        }
        for (auto& code : co_single_row) note(code.shutdown());
        note(co_hs_fwd_wmma.shutdown());
        note(co_hs_rot_prep_wmma.shutdown());
        note(co_lm_head_int8_wmma.shutdown());
        note(co_decode_m16_fp8.shutdown());
        note(co_decode_m16_bf16.shutdown());
        note(co_decode_m16_rotg4.shutdown());
        note(co_loop_step.shutdown());
        note(co_ple_gather.shutdown());
        note(co_lm_head_int8.shutdown());
        note(co_hs_refine_argmax.shutdown());
        note(co_hs_dedup.shutdown());
        note(co_hs_pick.shutdown());
        note(co_hs_fwd_r4.shutdown());
        note(co_hs_rot_prep.shutdown());
        note(co_finalize.shutdown());
        note(co_decode_fp8.shutdown());
        note(co_decode_bf16.shutdown());
        note(co_decode_rotg4.shutdown());
        note(partition.shutdown());
        initialized = false;
        device = -1;
        host_epoch = 0u;
        bindings_uploaded = false;
        return first;
    }

    ~McuBatchDecodeRuntime() { (void)shutdown(); }
};

}

bool mcu_batch_decode_eligible(const HostExecutionContext& ctx) noexcept {
    if (!mcu::mcu_batch_decode_enabled() || !ctx.scheduled_requests || ctx.capturing_graph ||
        ctx.tp_active || ctx.tp_size > 1u ||
        mcu_mtp_verify_resident_active() || ::shelf::execution::mcu_moe_dynamic_enabled() ||
        (ctx.moe_aux && ctx.moe_aux->mcu_runtime) ||
        ctx.mcu_mtp_tail != nullptr ||
        ctx.role != ExecutionRole::Decode ||
        ctx.actual_rows < mcu::mcu_batch_decode_min_rows() ||
        ctx.actual_rows > mcu::kMultiReqPrimaryMaxConcurrency ||
        ctx.num_requests != ctx.actual_rows ||
        ctx.num_decode_requests != ctx.actual_rows ||
        ctx.num_prefill_requests != 0u ||
        ctx.num_verify_requests != 0u) {
        return false;
    }
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess || !mcu::gpu_mcu_device_supported(device)) return false;
    const auto kv = static_cast<krn::KVCacheDType>(ctx.model_state.kv_dtype);
    return kv == krn::KVCacheDType::ROTG4 ||
           kv == krn::KVCacheDType::BF16 ||
           kv == krn::KVCacheDType::FP8_E4M3;
}

Status warmup_qwen4_35b_mcu_batch_decode(int device, void*& runtime) {
    if (!mcu::mcu_batch_decode_enabled() || !mcu::gpu_mcu_device_supported(device)) {
        return Status::make_ok();
    }
    if (runtime != nullptr) {
        auto* existing = static_cast<McuBatchDecodeRuntime*>(runtime);
        if (existing->initialized && existing->device == device) return Status::make_ok();
        return Status::invalid_state("mcu batch decode runtime device mismatch", __FILE__, __LINE__);
    }
    auto rt = std::make_unique<McuBatchDecodeRuntime>();
    Status st = rt->init(device);
    if (st.ok() || rt->fsm.valid()) runtime = rt.release();
    return st;
}

Status shutdown_qwen4_35b_mcu_batch_decode(void*& runtime) noexcept {
    auto* rt = static_cast<McuBatchDecodeRuntime*>(runtime);
    if (rt == nullptr) return Status::make_ok();
    Status st = rt->shutdown();
    if (!rt->fsm.valid()) {
        delete rt;
        runtime = nullptr;
    }
    return st;
}

Result<bool> try_launch_qwen4_35b_mcu_batch_decode(
    const Program& program,
    size_t tail_begin,
    const krn::Qwen4_35bMegakernelArgs& base_args,
    HostExecutionContext& ctx,
    hipStream_t stream,
    void*& runtime,
    bool& tail_executed) {
    tail_executed = false;
    if (!mcu_batch_decode_eligible(ctx)) return false;
    if (base_args.verify_ctrl == nullptr || base_args.scratch == nullptr ||
        ctx.staged_requests == nullptr || ctx.staged_request_count != ctx.actual_rows) {
        return false;
    }

    const uint32_t rows = ctx.actual_rows;
    const uint32_t max_gdn = base_args.gdn_state.max_sequences;
    const uint32_t max_qsa = base_args.qsa_state.max_sequences;
    const uint32_t max_tbl = base_args.table.max_sequences;
    std::array<uint32_t, mcu::kMultiReqPrimaryMaxConcurrency> row_slots{};
    std::array<uint64_t, mcu::kMultiReqPrimaryMaxConcurrency> row_seq_ids{};
    uint32_t active_mask = 0u;
    for (uint32_t r = 0u; r < rows; ++r) {
        const auto& req = ctx.staged_requests[r];
        if (!::shelf::runtime::request_handle_valid(req.request_handle) ||
            req.execution_class != ExecutionClass::DECODE ||
            req.row_begin != r || req.row_count != 1u) {
            return false;
        }
        const uint32_t sl = req.request_handle.slot;
        const uint64_t sid = ::shelf::runtime::request_handle_key(req.request_handle);
        if (sl >= max_tbl || sl >= max_gdn || sl >= max_qsa ||
            sl >= mcu::kMultiReqMaxSlots ||
            (base_args.ple_conv_state_base != nullptr && sl >= base_args.ple_conv_max_sequences)) {
            return false;
        }
        for (uint32_t prev = 0u; prev < r; ++prev) {
            if (row_slots[prev] == sl || row_seq_ids[prev] == sid) {
                return false;
            }
        }
        row_slots[r] = sl;
        row_seq_ids[r] = sid;
        active_mask |= (1u << sl);
    }

    auto* burst = ctx.mcu_batch_burst;
    uint32_t requested_steps = 1u;
    if (burst != nullptr && burst->max_burst_steps > 1u &&
        burst->max_burst_steps <= mcu::kMultiReqMaxBurstSteps) {
        requested_steps = burst->max_burst_steps;
    }

    if (requested_steps > 1u) {
        const uint32_t min_kv_steps = burst->use_kv_freelist ? 1u : requested_steps;
        for (uint32_t r = 0; r < rows; ++r) {
            if (burst->initial_positions[r] != ctx.staged_requests[r].prefix_length ||
                burst->row_kv_steps_left[r] < min_kv_steps ||
                burst->row_remaining_tokens[r] < requested_steps ||
                burst->stop_token_count > mcu::kMultiReqMaxStopTokens) return false;
        }
    }
    if (!batch_pages_disjoint(ctx, base_args, requested_steps, burst)) {
        requested_steps = 1u;
        if (!batch_pages_disjoint(ctx, base_args, 1u, nullptr)) return false;
    }

    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) return false;
    if (runtime == nullptr) {
        Status wst = warmup_qwen4_35b_mcu_batch_decode(device, runtime);
        if (!wst.ok()) return wst;
        if (runtime == nullptr) return false;
    }
    auto* rt = static_cast<McuBatchDecodeRuntime*>(runtime);
    if (rt == nullptr || !rt->initialized || rt->device != device) {
        return Status::invalid_state("invalid mcu batch runtime", __FILE__, __LINE__);
    }

    if (rows == 1u && rt->active_batch_grid != kBatchGrid && !rt->single_row_grid) return false;
    const bool single_grid = rows == 1u && rt->single_row_grid;
    const uint32_t decode_grid = single_grid ? kBatchGrid : rt->active_batch_grid;
    const WeightSlot* lm_w = nullptr;
    uint32_t vocab = 0u;
    uint32_t hidden = krn::kQwen4_35bHidden;
    uint32_t hot = 0u;
    uint32_t max_unique = 0u;
    uint32_t int8_blocks = 0u;
    bool use_int8_wmma = false;
    BatchTailMode tail_mode = BatchTailMode::HipBackboneOnly;

    if (batch_greedy_sampling_eligible(ctx)) {
        if (ctx.head_screen_codes != nullptr && ctx.head_screen_scales != nullptr &&
            ctx.head_screen_source != nullptr &&
            ctx.head_screen_mode == krn::HeadScreenMode::Bit3) {
            for (size_t i = tail_begin; i < program.dispatches.size(); ++i) {
                const auto& d = program.dispatches[i];
                if (d.kernel_id == KernelId::LINEAR_EXL3_INT8 &&
                    d.weight_index < ctx.weight_count &&
                    ctx.weights[d.weight_index].format == ::shelf::quantization::WeightFormat::Exl3Mul24 &&
                    ctx.weights[d.weight_index].payload.exl3.codes == ctx.head_screen_source) {
                    lm_w = &ctx.weights[d.weight_index];
                    break;
                }
            }
            if (lm_w != nullptr && lm_w->payload.exl3.ka == 6u && lm_w->payload.exl3.half_rate == 0u &&
                !lm_w->payload.exl3.rate_blocks && !lm_w->vocab_sharded && !lm_w->vocab_offset &&
                lm_w->rows != 0u && (lm_w->rows % 128u) == 0u &&
                lm_w->cols == krn::kQwen4_35bHidden &&
                lm_w->payload.exl3.suh != nullptr && lm_w->payload.exl3.svh != nullptr) {
                vocab = lm_w->rows;
                hidden = lm_w->cols;
                hot = std::min(ctx.head_screen_hot, vocab / 128u);
                max_unique = std::min(rows * hot, vocab / 128u);
                const std::size_t need_scratch = krn::head_screen_scratch_bytes(rows, vocab, hidden, hot);
                if (hot != 0u && max_unique != 0u && max_unique <= kBatchMaxUnique &&
                    need_scratch != 0u && need_scratch <= rt->hs_scratch_bytes) {
                    tail_mode = BatchTailMode::HeadScreenExl3;
                }
            }
        }
        if (tail_mode == BatchTailMode::HipBackboneOnly) {
            for (size_t i = tail_begin; i < program.dispatches.size(); ++i) {
                const auto& d = program.dispatches[i];
                if (d.kernel_id == KernelId::LINEAR_INT8_W32 &&
                    d.weight_index < ctx.weight_count &&
                    ctx.weights[d.weight_index].format == ::shelf::quantization::WeightFormat::Int8W32) {
                    const auto& w = ctx.weights[d.weight_index];
                    const std::size_t exp_code_stride = w.cols;
                    const std::size_t exp_scale_stride = (static_cast<std::size_t>(w.cols) >> 5u) * 2u;
                    if (w.rows != 0u && w.rows <= INT32_MAX && w.cols == krn::kQwen4_35bHidden && (w.cols % 128u) == 0u &&
                        w.k_padded == w.cols && w.experts == 1u && !w.vocab_sharded &&
                        w.vocab_offset == 0u && !w.output_col_offset && !w.output_col_total &&
                        !w.payload.block.preshuffled &&
                        (!w.payload.block.weight_scale_group || w.payload.block.weight_scale_group == 32u) &&
                        w.payload.block.codes != nullptr && w.payload.block.scales != nullptr &&
                        (w.payload.block.codes_row_stride_bytes == 0u ||
                         w.payload.block.codes_row_stride_bytes == exp_code_stride) &&
                        (w.payload.block.scale_row_stride_bytes == 0u ||
                         w.payload.block.scale_row_stride_bytes == exp_scale_stride)) {
                        lm_w = &w;
                        vocab = w.rows;
                        hidden = w.cols;
                        const uint32_t wmma_vblocks = (vocab + 127u) >> 7u;
                        use_int8_wmma = (rows >= 5u && (hidden % 256u) == 0u && wmma_vblocks >= 32u);
                        const uint32_t vocab_blocks = use_int8_wmma ? wmma_vblocks : ((vocab + 7u) >> 3u);
                        const uint32_t limit = use_int8_wmma ? rt->int8_wmma_grid_limit : rt->int8_grid_limit;
                        int8_blocks = std::min(limit, std::max(1u, vocab_blocks));
                        max_unique = int8_blocks;
                        tail_mode = BatchTailMode::Int8W32;
                        break;
                    }
                }
            }
        }
    }

    const bool full_mcu_tail = (tail_mode != BatchTailMode::HipBackboneOnly);
    bool use_autonomous_loop = false;
    bool use_ple_gather = false;
    uint32_t ple_blocks = 1u;
    uint32_t eff_steps = 1u;

    if (full_mcu_tail && burst != nullptr && requested_steps > 1u) {
        const bool need_ple = (base_args.ple_external != nullptr);
        bool ple_ok = !need_ple;
        if (need_ple && burst->has_mcu_ple) {
            const auto& pg = burst->ple_gather;
            ple_ok = (pg.ngram_heads != nullptr &&
                      pg.head_count > 0u && pg.head_count <= mcu::kMultiReqMaxPleHeads &&
                      pg.row_width > 0u && (pg.row_width & 31u) == 0u &&
                      pg.output_row_stride >= pg.head_count * pg.row_width &&
                      pg.ngram_size >= 2u && pg.ngram_size <= mcu::kMultiReqMaxPleTail &&
                      uint64_t{pg.heads_per_ngram} * (pg.ngram_size - 1u) == pg.head_count &&
                      pg.all_heads_4bit != 0u);
            for (uint32_t r = 0u; ple_ok && r < rows; ++r) {
                ple_ok = pg.prefix_tail_len[r] < pg.ngram_size;
            }
        }
        if (ple_ok) {
            use_autonomous_loop = true;
            use_ple_gather = need_ple;
            eff_steps = requested_steps;
            if (use_ple_gather) {
                const uint32_t total_pairs = rows * burst->ple_gather.head_count;
                ple_blocks = std::max(1u, (total_pairs + 63u) >> 6u);
            }
        }
    }

    McuBatchDecodePayload p{};
    p.decode_args = base_args;
    p.decode_args.ctrl = rt->dev_decode_ctrl + (single_grid ? 1u : 0u);
    p.decode_args.rows = rows;
    p.loop_continue_flag = 0u;
    p.int8_active_blocks_dev = int8_blocks;

    if (use_autonomous_loop) {
        for (uint32_t r = 0u; r < rows; ++r) {
            p.decode_tokens_dev[r] = burst->initial_tokens[r];
            p.decode_positions_dev[r] = burst->initial_positions[r];
            p.decode_rope_positions_dev[r] = burst->initial_rope_positions[r];
            p.decode_slots_dev[r] = row_slots[r];
        }
        p.decode_args.token_ids = rt->dev_payload->decode_tokens_dev;
        p.decode_args.positions = rt->dev_payload->decode_positions_dev;
        p.decode_args.rope_positions = rt->dev_payload->decode_rope_positions_dev;
        p.decode_args.slots = rt->dev_payload->decode_slots_dev;
        if (use_ple_gather) {
            p.ple_args = burst->ple_gather;
            p.ple_args.rows = rows;
            p.ple_args.current_tokens = rt->dev_payload->decode_tokens_dev;
            p.ple_args.output = reinterpret_cast<uint16_t*>(
                const_cast<::shelf::bf16_t*>(base_args.ple_external));
        }
    }

    if (full_mcu_tail) {
        if (tail_mode == BatchTailMode::HeadScreenExl3) {
            p.head_args.hidden = base_args.final_hidden_out;
            p.head_args.suh = static_cast<const uint16_t*>(lm_w->payload.exl3.suh);
            p.head_args.screen_codes = ctx.head_screen_codes;
            p.head_args.screen_scales = ctx.head_screen_scales;
            p.head_args.trellis = static_cast<const uint16_t*>(lm_w->payload.exl3.codes);
            p.head_args.svh = static_cast<const uint16_t*>(lm_w->payload.exl3.svh);
            p.head_args.x_codes = rt->hs_x_codes;
            p.head_args.x_scales = rt->hs_x_scales;
            p.head_args.scratch = rt->hs_scratch;
            p.head_args.refine_max_val = rt->refine_max_val;
            p.head_args.refine_max_id = rt->refine_max_id;
            p.head_args.rows = rows;
            p.head_args.vocab = vocab;
            p.head_args.hidden_size = hidden;
            p.head_args.input_stride = hidden;
            p.head_args.code_stride = hidden;
            p.head_args.scale_stride = hidden >> 7u;
            p.head_args.hot = hot;
            p.head_args.max_unique = max_unique;

            const std::size_t uc_off = head_screen_unique_count_offset(rows, vocab, hidden, hot);
            p.loop_step_args.unique_count = reinterpret_cast<const uint32_t*>(
                static_cast<const uint8_t*>(rt->hs_scratch) + uc_off);
        } else {
            p.int8_lm_args.hidden = reinterpret_cast<const uint16_t*>(base_args.final_hidden_out);
            p.int8_lm_args.codes = static_cast<const uint8_t*>(lm_w->payload.block.codes);
            p.int8_lm_args.scales = static_cast<const uint16_t*>(lm_w->payload.block.scales);
            p.int8_lm_args.block_max_val = rt->refine_max_val;
            p.int8_lm_args.block_max_id = rt->refine_max_id;
            p.int8_lm_args.active_blocks_out = &rt->dev_payload->int8_active_blocks_dev;
            p.int8_lm_args.rows = rows;
            p.int8_lm_args.vocab = vocab;
            p.int8_lm_args.hidden_size = hidden;
            p.int8_lm_args.hidden_row_stride = hidden;
            p.int8_lm_args.num_blocks = int8_blocks;

            p.loop_step_args.unique_count = &rt->dev_payload->int8_active_blocks_dev;
        }

        p.loop_step_args.refine_max_val = rt->refine_max_val;
        p.loop_step_args.refine_max_id = rt->refine_max_id;
        p.loop_step_args.final_hidden_src = reinterpret_cast<const uint16_t*>(base_args.final_hidden_out);
        p.loop_step_args.output_hidden_dst =
            (ctx.external_output_count > 0u && ctx.external_outputs != nullptr)
                ? reinterpret_cast<uint16_t*>(ctx.external_outputs[0])
                : nullptr;
        p.loop_step_args.sampled_tokens_out = static_cast<int32_t*>(ctx.external_outputs[2]);
        p.loop_step_args.output_ring_base = rt->dev_output_ring;
        p.loop_step_args.step_out = rt->dev_step_out;
        p.loop_step_args.loop_state = rt->dev_loop_state;
        p.loop_step_args.decode_tokens_dev =
            use_autonomous_loop ? rt->dev_payload->decode_tokens_dev : nullptr;
        p.loop_step_args.decode_positions_dev =
            use_autonomous_loop ? rt->dev_payload->decode_positions_dev : nullptr;
        p.loop_step_args.decode_rope_positions_dev =
            use_autonomous_loop ? rt->dev_payload->decode_rope_positions_dev : nullptr;
        p.loop_step_args.ple_args =
            (use_autonomous_loop && use_ple_gather) ? &rt->dev_payload->ple_args : nullptr;
        p.loop_step_args.loop_continue_flag = &rt->dev_payload->loop_continue_flag;
        p.loop_step_args.error_word = base_args.error_word;
        p.loop_step_args.kv_freelist = nullptr;
        if (use_autonomous_loop && burst->use_kv_freelist && rt->host_kv_freelist != nullptr) {
            const bool bf16 = base_args.kv_dtype == krn::KVCacheDType::BF16;
            const uint32_t kv_pt = bf16 ? base_args.kv_bf16.page_tokens : base_args.rotg4_page_tokens;
            const uint32_t kv_pc = bf16 ? base_args.kv_bf16.num_pages : base_args.rotg4_num_pages;
            auto& fl = *rt->host_kv_freelist;
            fl = mcu::McuMultiReqKvFreeList{};
            const uint32_t fl_cnt = std::min(burst->kv_freelist_count, mcu::kMultiReqKvFreeListCap);
            for (uint32_t i = 0u; i < fl_cnt; ++i) {
                fl.pages[i] = burst->kv_freelist_pages[i];
            }
            for (uint32_t r = 0u; r < rows; ++r) {
                fl.row_block_count[r] = burst->row_initial_blocks[r];
            }
            fl.top = fl_cnt;
            fl.low_watermark = burst->kv_freelist_low_watermark;
            fl.page_tokens = kv_pt;
            fl.page_count = kv_pc;
            fl.block_table_stride = base_args.table.block_table_stride;
            fl.dev_block_tables = const_cast<uint32_t*>(base_args.table.block_tables);
            fl.enabled = (kv_pt > 0u && fl.dev_block_tables != nullptr) ? 1u : 0u;
            p.loop_step_args.kv_freelist = rt->dev_kv_freelist;
        }
        p.loop_step_args.max_unique = max_unique;
        p.loop_step_args.active_rows = rows;
        p.loop_step_args.active_mask = active_mask;
        p.loop_step_args.output_ring_cap = mcu::kMultiReqDefaultOutputRingCap;
        p.loop_step_args.output_ring_slots = mcu::kMultiReqMaxSlots;
        p.loop_step_args.hidden_size = hidden;
        p.loop_step_args.max_steps = eff_steps;
        p.loop_step_args.cur_step = 0u;

        if (use_autonomous_loop) {
            const uint32_t stc = std::min(burst->stop_token_count, mcu::kMultiReqMaxStopTokens);
            p.loop_step_args.stop_token_count = stc;
            for (uint32_t k = 0u; k < stc; ++k) {
                p.loop_step_args.stop_tokens[k] = burst->stop_tokens[k];
            }
        } else {
            p.loop_step_args.stop_token_count = 0u;
        }

        for (uint32_t r = 0u; r < rows; ++r) {
            const uint32_t ring_slot = row_slots[r];
            if (rt->ring_seq_key[ring_slot] != row_seq_ids[r]) {
                rt->ring_seq_key[ring_slot] = row_seq_ids[r];
                rt->ring_cursor[ring_slot] = 0u;
            }
            const uint32_t ring_pos = rt->ring_cursor[ring_slot] % mcu::kMultiReqDefaultOutputRingCap;
            p.loop_step_args.row_slot_index[r] = ring_slot;
            p.loop_step_args.row_ring_slot[r] = ring_slot;
            p.loop_step_args.row_ring_pos[r] = ring_pos;
            if (use_autonomous_loop) {
                p.loop_step_args.row_remaining_tokens[r] = burst->row_remaining_tokens[r];
                p.loop_step_args.row_ignore_eos[r] = burst->row_ignore_eos[r];
                p.loop_step_args.row_kv_steps_left[r] = burst->row_kv_steps_left[r];
            } else {
                p.loop_step_args.row_remaining_tokens[r] = 2u;
                p.loop_step_args.row_ignore_eos[r] = 1u;
                p.loop_step_args.row_kv_steps_left[r] = 2u;
            }
        }
    }

    const uint16_t kv_off =
        base_args.kv_dtype == krn::KVCacheDType::ROTG4 ? 0u
        : (base_args.kv_dtype == krn::KVCacheDType::FP8_E4M3 ? 2u : 1u);
    const uint16_t decode_base = single_grid ? kSingleRowBase : (rows <= 4u ? 0u : 12u);
    const uint16_t decode_var = decode_base + kv_off;
    const uint16_t lm_var = use_int8_wmma ? 15u : 9u;

    const bool need_bind_upload =
        !rt->bindings_uploaded ||
        rt->last_bind_rows != rows ||
        rt->last_bind_var != decode_var ||
        rt->last_bind_lm_var != lm_var ||
        rt->last_bind_mode != tail_mode ||
        rt->last_bind_ple_enabled != use_ple_gather ||
        (use_ple_gather && rt->last_bind_ple_blocks != ple_blocks) ||
        (tail_mode == BatchTailMode::HeadScreenExl3 &&
         (rt->last_bind_vocab != vocab ||
          rt->last_bind_hidden != hidden ||
          rt->last_bind_max_unique != max_unique)) ||
        (tail_mode == BatchTailMode::Int8W32 && rt->last_bind_int8_blocks != int8_blocks);

    std::array<mcu::McuRuntimeNodeBinding, kBatchPlanNodes> h_bind{};
    if (need_bind_upload) {
        for (uint32_t i = 0u; i < kBatchPlanNodes; ++i) {
            h_bind[i].enabled = 1u;
            h_bind[i].variant_override = 0xFFFFFFFFu;
            h_bind[i].workgroup_count_x = 1u;
            h_bind[i].workgroup_count_y = 1u;
            h_bind[i].workgroup_count_z = 1u;
        }
        if (tail_mode == BatchTailMode::HeadScreenExl3) {
            h_bind[0].enabled = use_ple_gather ? 1u : 0u;
            h_bind[0].variant_id = 10u;
            h_bind[0].workgroup_count_x = ple_blocks;
            h_bind[1].variant_id = decode_var;
            h_bind[1].workgroup_count_x = decode_grid;
            h_bind[2].variant_id = (rows <= 4u) ? 4u : 16u;
            h_bind[2].workgroup_count_x = rows;
            h_bind[2].workgroup_count_y = hidden >> 7u;
            h_bind[3].variant_id = (rows <= 4u) ? 5u : 17u;
            h_bind[3].workgroup_count_x = vocab >> 7u;
            h_bind[4].variant_id = 6u;
            h_bind[4].workgroup_count_x = rows;
            h_bind[5].enabled = rows > 1u ? 1u : 0u;
            h_bind[5].variant_id = 7u;
            const uint32_t avail_wgps =
                (mcu::kMultiReqR9700WorkerWgps > rows + 2u)
                    ? (mcu::kMultiReqR9700WorkerWgps - rows - 2u)
                    : 0u;
            const uint32_t refine_limit =
                (rows <= 4u) ? rt->refine_chain_limit : (avail_wgps * rt->refine_occ);
            const bool chain = max_unique <= refine_limit;
            h_bind[6].variant_id = 8u;
            h_bind[6].workgroup_count_x = max_unique;
            h_bind[18] = h_bind[6];
            h_bind[6].enabled = chain;
            h_bind[18].enabled = !chain;
            h_bind[7].variant_id = 11u;
            h_bind[7].workgroup_count_x = 1u;
        } else if (tail_mode == BatchTailMode::Int8W32) {
            h_bind[10].enabled = use_ple_gather ? 1u : 0u;
            h_bind[10].variant_id = 10u;
            h_bind[10].workgroup_count_x = ple_blocks;
            h_bind[11].variant_id = decode_var;
            h_bind[11].workgroup_count_x = decode_grid;
            h_bind[12].variant_id = lm_var;
            h_bind[12].workgroup_count_x = int8_blocks;
            h_bind[13].variant_id = 11u;
            h_bind[13].workgroup_count_x = 1u;
        } else {
            h_bind[16].variant_id = decode_var;
            h_bind[16].workgroup_count_x = decode_grid;
        }
        if (hipMemcpyAsync(rt->bindings, h_bind.data(), sizeof(h_bind),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return Status::hip_error("hipMemcpyAsync(mcu batch bindings)", "upload failed",
                                     __FILE__, __LINE__);
        }
        rt->last_bind_rows = rows;
        rt->last_bind_var = decode_var;
        rt->last_bind_lm_var = lm_var;
        rt->last_bind_vocab = vocab;
        rt->last_bind_hidden = hidden;
        rt->last_bind_max_unique = max_unique;
        rt->last_bind_int8_blocks = int8_blocks;
        rt->last_bind_ple_blocks = ple_blocks;
        rt->last_bind_ple_enabled = use_ple_gather;
        rt->last_bind_mode = tail_mode;
        rt->bindings_uploaded = true;
    }

    if (full_mcu_tail) {
        rt->host_step_out->completed_rows = 0u;
        rt->host_step_out->status_code = 0xFFFFFFFFu;
        rt->host_loop_state->steps_executed = 0u;
        rt->host_loop_state->status_code = 0xFFFFFFFFu;
    }
    if (hipMemcpyAsync(rt->dev_payload, &p, sizeof(p), hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return Status::hip_error("hipMemcpyAsync/Sync(mcu batch decode)", "upload failed",
                                 __FILE__, __LINE__);
    }

    uint32_t start_pc = kBatchBackboneStartPc;
    if (tail_mode == BatchTailMode::HeadScreenExl3) {
        start_pc = kBatchHsStartPc;
    } else if (tail_mode == BatchTailMode::Int8W32) {
        start_pc = kBatchInt8StartPc;
    }

    if (++rt->host_epoch == 0u) ++rt->host_epoch;
    const uint32_t epoch = rt->host_epoch;
    rt->signals_host[3] = rows;
    rt->signals_host[4] = start_pc;
    rt->signals_host[5] = kBatchPlanNodes;
    rt->signals_host[6] = 0u;
    std::atomic_ref<uint32_t>(rt->signals_host[0]).store(epoch, std::memory_order_release);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    while (std::atomic_ref<uint32_t>(rt->signals_host[1]).load(std::memory_order_acquire) != epoch) {
        if (std::chrono::steady_clock::now() >= deadline) {
            rt->initialized = false;
            return Status::invalid_state("mcu batch decode timed out", __FILE__, __LINE__);
        }
    }
    auto sync_kv_freelist_back = [&]() {
        if (!use_autonomous_loop || burst == nullptr || !burst->use_kv_freelist ||
            rt->host_kv_freelist == nullptr) {
            return;
        }
        const auto& fl = *rt->host_kv_freelist;
        const uint32_t rem = std::min(fl.top, mcu::kMultiReqKvFreeListCap);
        const uint32_t ac = std::min(fl.alloc_count, mcu::kMultiReqKvFreeListCap);
        burst->kv_freelist_remaining = rem;
        burst->kv_freelist_low_watermark_hit = fl.low_watermark_hit;
        burst->kv_alloc_count = ac;
        for (uint32_t i = 0u; i < ac; ++i) {
            burst->kv_alloc_log[i] = fl.alloc_log[i];
        }
    };

    const uint32_t rc = std::atomic_ref<uint32_t>(rt->signals_host[2]).load(std::memory_order_acquire);
    if (rc != 0u) {
        sync_kv_freelist_back();
        rt->initialized = false;
        const auto* hs = rt->fsm.host_state();
        std::fprintf(stderr, "MCU_BATCH_FSM_ERR: rc=%u sup=%u fault=%u fpc=%u fvar=%u\n",
                     rc, hs ? hs->supervisor : 0u, hs ? hs->fault_code : 0u,
                     hs ? hs->fault_pc : 0u, hs ? hs->fault_variant : 0u);
        return Status::invalid_state("mcu batch decode fsm returned error", __FILE__, __LINE__);
    }

    uint32_t steps_done = 1u;
    if (full_mcu_tail) {
        sync_kv_freelist_back();
        if (rt->host_step_out->completed_rows != rows ||
            rt->host_step_out->status_code != 0u ||
            rt->host_loop_state->status_code != 0u ||
            rt->host_loop_state->steps_executed == 0u ||
            rt->host_loop_state->steps_executed > eff_steps) {
            return Status::invalid_state("invalid mcu batch decode finalize output", __FILE__, __LINE__);
        }
        steps_done = rt->host_loop_state->steps_executed;
        for (uint32_t r = 0u; r < rows; ++r) {
            const uint32_t ring_slot = row_slots[r];
            rt->ring_cursor[ring_slot] =
                (rt->ring_cursor[ring_slot] + steps_done) % mcu::kMultiReqDefaultOutputRingCap;
        }
        if (use_autonomous_loop && burst != nullptr) {
            burst->executed = true;
            burst->steps_executed = steps_done;
            burst->stop_reason = rt->host_loop_state->stop_reason;
            burst->eos_mask = rt->host_loop_state->eos_mask;
            burst->max_tok_mask = rt->host_loop_state->max_tok_mask;
            burst->active_mask_after = rt->host_loop_state->active_mask_after;
            for (uint32_t s = 0u; s < steps_done; ++s) {
                for (uint32_t r = 0u; r < rows; ++r) {
                    burst->step_tokens[s][r] = rt->host_loop_state->step_tokens[s][r];
                }
            }
        }
    }

    ::shelf::execution::record_physical_launch(steps_done);
    tail_executed = full_mcu_tail;
    return true;
}

}
