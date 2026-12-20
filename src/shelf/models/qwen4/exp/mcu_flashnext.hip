#include "mcu_flashnext.h"

#include <shelf/core/gpu/scoped_device.h>
#include <shelf/inference/scheduling/scheduled_batch.h>
#include <shelf/models/qwen4/model/megakernel_dispatch.h>
#include <shelf/runtime/gpu_mcu/execution/micro_fsm.h>
#include <shelf/runtime/gpu_mcu/execution/multi_req_batch_abi.h>
#include <shelf/runtime/gpu_mcu/execution/persistent_session.h>
#include <shelf/runtime/gpu_mcu/infrastructure/aql.h>
#include <shelf/runtime/gpu_mcu/infrastructure/cu_partition.h>
#include <shelf/runtime/gpu_mcu/infrastructure/worker_image.h>
#include <shelf/runtime/gpu_mcu/mcu_policy.h>
#include <shelf/runtime/logit_bias.h>
#include <shelf/runtime/tp/tp_argmax.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>

namespace shelf::qwen4 {

namespace {

namespace mcu = ::shelf::runtime::gpu_mcu;
namespace krn = ::shelf::kernel;
using ::shelf::execution::HostExecutionContext;
using ::shelf::runtime::ExecutionRole;
using ::shelf::runtime::KernelId;
using ::shelf::runtime::Program;
using ::shelf::runtime::WeightSlot;

constexpr uint32_t kPtrSlots = 10u;
constexpr uint32_t kKernargSlots = 32u;
constexpr std::size_t kKernargSlotStride = 512u;
constexpr uint32_t kDefaultTimeoutMs = 30000u;
constexpr uint32_t kGdnStatesFlashNext = 36u;

inline bool env_flag_set_local(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

inline uint32_t mcu_flashnext_timeout_ms() noexcept {
    const char* env = std::getenv("SHELF_MCU_FLASHNEXT_TIMEOUT_MS");
    if (env == nullptr || env[0] == '\0') return kDefaultTimeoutMs;
    char* end = nullptr;
    const unsigned long val = std::strtoul(env, &end, 10);
    if (end == env || *end != '\0' || val < 100ul || val > 600000ul) {
        return kDefaultTimeoutMs;
    }
    return static_cast<uint32_t>(val);
}

struct alignas(64) McuFlashNextHostArgs {
    krn::Qwen4FlashNextMegakernelArgs mk_args{};
    krn::Qwen4FlashNextMcuLmHeadArgs lm_args{};
    krn::Qwen4FlashNextMcuLmHeadExl3Args lm_exl3_args{};
    krn::Qwen4FlashNextMcuTpArgmaxArgs argmax_args{};
    krn::Qwen4FlashNextMcuArLoopStepArgs ar_loop_args{};
    krn::Qwen4FlashNextMcuBatchRollbackArgs mtp_brb_args{};
    krn::Qwen4FlashNextMcuBatchGdnCommitArgs mtp_bgdn_args{};
    krn::Qwen4FlashNextMcuBatchCopyHiddenArgs mtp_bcopy_args{};
};

struct alignas(64) McuFlashNextBurstDeviceState {
    mcu::McuMultiReqPleGatherArgs ple_args{};
    int32_t decode_tokens_dev[krn::kQwen4FlashNextVerifyMaxM]{};
    uint32_t decode_positions_dev[krn::kQwen4FlashNextVerifyMaxM]{};
    uint32_t decode_rope_positions_dev[krn::kQwen4FlashNextVerifyMaxM]{};
    uint32_t decode_slots_dev[krn::kQwen4FlashNextVerifyMaxM]{};
    uint32_t loop_continue_flag = 0u;
};

struct alignas(64) McuFlashNextBurstHostOut {
    uint32_t steps_executed = 0u;
    int32_t emitted_tokens[mcu::kMultiReqMaxBurstSteps * krn::kQwen4FlashNextVerifyMaxM]{};
};

inline bool greedy_sampling_eligible_flashnext(const HostExecutionContext& ctx) noexcept {
    if (!ctx.sampled_ids_only || ctx.value_trace ||
        ::shelf::runtime::logit_bias_enabled() ||
        ctx.has_presence_penalty ||
        ctx.actual_outputs == 0u ||
        ctx.actual_outputs > krn::kQwen4FlashNextVerifyMaxM ||
        ctx.actual_sampled_outputs != ctx.actual_outputs ||
        ctx.actual_stochastic_outputs != 0u ||
        ctx.staged_requests == nullptr ||
        ctx.staged_request_count == 0u ||
        ctx.external_output_count < 3u ||
        ctx.external_outputs == nullptr ||
        ctx.external_outputs[2] == nullptr) {
        return false;
    }
    uint32_t covered = 0u;
    for (uint32_t i = 0u; i < ctx.staged_request_count; ++i) {
        const auto& req = ctx.staged_requests[i];
        if (req.output_count == 0u ||
            req.output_index != covered ||
            req.output_count > ctx.actual_outputs - covered) {
            return false;
        }
        covered += req.output_count;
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
    return covered == ctx.actual_outputs;
}

}  // namespace

struct McuFlashNextRuntime {
    int device = -1;
    bool initialized = false;
    mcu::GpuMcuPersistentSession session;
    std::array<mcu::GpuMcuAqlCodeObject, 3> modules{};
    uint32_t active_grid = 0u;

    McuFlashNextHostArgs* host_args = nullptr;
    McuFlashNextHostArgs* dev_args = nullptr;

    McuFlashNextBurstDeviceState* dev_burst_state = nullptr;
    McuFlashNextBurstHostOut* host_burst_out = nullptr;
    McuFlashNextBurstHostOut* dev_burst_out = nullptr;

    krn::Qwen4FlashNextCtrl* dev_decode_ctrl = nullptr;
    krn::Qwen4FlashNextCtrl* dev_verify_ctrl = nullptr;
    krn::Qwen4FlashNextVerifyCtrl* dev_verify_state_ctrl = nullptr;
    float* dev_lm_block_val = nullptr;
    int32_t* dev_lm_block_id = nullptr;

    std::array<mcu::McuRuntimeNodeBinding, krn::kQwen4FlashNextMcuPlanNodes> host_bindings{};
    bool bindings_dirty = true;

    bool pending_commit_active = false;
    uint32_t pending_commit_epoch = 0u;
    bool pending_commit_is_batch = false;

    uint64_t epochs = 0u;
    uint64_t burst_epochs = 0u;
    uint64_t burst_total_steps = 0u;
    uint64_t chained_lm_head_epochs = 0u;
    uint64_t mtp_commit_epochs = 0u;
    uint64_t mtp_batch_commit_epochs = 0u;
    uint64_t resident_starts = 0u;
    uint64_t host_doorbell_kicks = 0u;

    Status init(int dev) {
        if (initialized && device == dev) return Status::make_ok();
        if (initialized) {
            const Status st = shutdown();
            if (!st.ok()) return st;
        }
        auto scope = shelf::gpu::ScopedDevice::create(dev);
        if (!scope.ok()) return scope.status();
        device = dev;

        const mcu::GpuMcuWorkerImage img_dec = mcu::gpu_mcu_qwen4_flashnext_decode_image();
        const mcu::GpuMcuWorkerImage img_ver = mcu::gpu_mcu_qwen4_flashnext_verify_image();
        const mcu::GpuMcuWorkerImage img_aux = mcu::gpu_mcu_qwen4_flashnext_aux_image();

        constexpr std::array<const char*, 9> dec_syms{
            mcu::kGpuMcuQwen4FlashNextDecodeBf16Tp1Symbol,
            mcu::kGpuMcuQwen4FlashNextDecodeRotG4Tp1Symbol,
            mcu::kGpuMcuQwen4FlashNextDecodeFp8Tp1Symbol,
            mcu::kGpuMcuQwen4FlashNextDecodeBf16Tp2Symbol,
            mcu::kGpuMcuQwen4FlashNextDecodeRotG4Tp2Symbol,
            mcu::kGpuMcuQwen4FlashNextDecodeFp8Tp2Symbol,
            mcu::kGpuMcuQwen4FlashNextDecodeBf16Tp4Symbol,
            mcu::kGpuMcuQwen4FlashNextDecodeRotG4Tp4Symbol,
            mcu::kGpuMcuQwen4FlashNextDecodeFp8Tp4Symbol,
        };
        constexpr std::array<const char*, 9> ver_syms{
            mcu::kGpuMcuQwen4FlashNextVerifyBf16Tp1Symbol,
            mcu::kGpuMcuQwen4FlashNextVerifyRotG4Tp1Symbol,
            mcu::kGpuMcuQwen4FlashNextVerifyFp8Tp1Symbol,
            mcu::kGpuMcuQwen4FlashNextVerifyBf16Tp2Symbol,
            mcu::kGpuMcuQwen4FlashNextVerifyRotG4Tp2Symbol,
            mcu::kGpuMcuQwen4FlashNextVerifyFp8Tp2Symbol,
            mcu::kGpuMcuQwen4FlashNextVerifyBf16Tp4Symbol,
            mcu::kGpuMcuQwen4FlashNextVerifyRotG4Tp4Symbol,
            mcu::kGpuMcuQwen4FlashNextVerifyFp8Tp4Symbol,
        };

        const std::array<mcu::GpuMcuCoopImageRequirement, 2> coop_reqs{
            mcu::GpuMcuCoopImageRequirement{img_dec, dec_syms},
            mcu::GpuMcuCoopImageRequirement{img_ver, ver_syms},
        };
        if (const Status st = session.init_substrate(
                dev, coop_reqs, 1u, mcu::kGpuMcuQwen4FsmDynamicLdsBytes);
            !st.ok()) {
            (void)shutdown();
            return st;
        }
        active_grid = session.active_grid();
        if (!session.shared_wgp()) {
            uint32_t min_blocks_per_wgp = UINT32_MAX;
            auto scan_min_blocks = [&](const mcu::GpuMcuWorkerImage& img,
                                       std::span<const char* const> syms) -> bool {
                hipModule_t mod = nullptr;
                if (hipModuleLoadData(&mod, img.data) != hipSuccess) return false;
                bool ok = true;
                for (const char* sym : syms) {
                    auto res = mcu::gpu_mcu_query_hsaco_kernel_resource(
                        mod, sym, krn::kQwen4FlashNextThreads);
                    if (!res.ok()) {
                        ok = false;
                        break;
                    }
                    min_blocks_per_wgp =
                        std::min(min_blocks_per_wgp, res.value().max_blocks_per_wgp);
                }
                return hipModuleUnload(mod) == hipSuccess && ok;
            };
            if (!scan_min_blocks(img_dec, dec_syms) || !scan_min_blocks(img_ver, ver_syms) ||
                min_blocks_per_wgp == 0u || min_blocks_per_wgp == UINT32_MAX) {
                (void)shutdown();
                return Status::invalid_state(
                    "flashnext mcu occupancy query failed", __FILE__, __LINE__);
            }
            // RDNA4 (gfx1201, 32 WGPs = 4 SEs x 8 WGPs) round-robins workgroups across
            // the 4 SEs. In isolated mode (1 control WGP on SE0), SE0 has 7 worker WGPs,
            // so the deadlock-free SE-balanced cooperative grid cap is 4 * 7 * blocks/WGP
            // (112 CTAs at 4 blocks/WGP; 124 CTAs when >= 5 blocks/WGP).
            constexpr uint32_t kRdna4SeCount = 4u;
            constexpr uint32_t kRdna4WgpsPerSe = 8u;
            const uint32_t se0_worker_wgps = kRdna4WgpsPerSe - 1u;
            const uint32_t se_balanced_grid =
                kRdna4SeCount * se0_worker_wgps * min_blocks_per_wgp;
            active_grid = std::min(active_grid, se_balanced_grid);
        }
        if (active_grid == 0u || active_grid > krn::kQwen4FlashNextGrid) {
            (void)shutdown();
            return Status::invalid_state("invalid flashnext mcu active_grid", __FILE__, __LINE__);
        }

        auto& queue = session.queue();
        std::array<mcu::GpuAqlKernelMetadata, krn::kQwen4FlashNextMcuVariantCount> kernels{};
        const std::array images{img_dec, img_ver, img_aux};
        const std::array<uint32_t, 3> first{0u, 9u, 18u};
        const std::array<const char*, krn::kQwen4FlashNextMcuVariantCount> symbols{
            dec_syms[0], dec_syms[1], dec_syms[2],
            dec_syms[3], dec_syms[4], dec_syms[5],
            dec_syms[6], dec_syms[7], dec_syms[8],
            ver_syms[0], ver_syms[1], ver_syms[2],
            ver_syms[3], ver_syms[4], ver_syms[5],
            ver_syms[6], ver_syms[7], ver_syms[8],
            mcu::kGpuMcuQwen4FlashNextLmHeadInt8W32Symbol,
            mcu::kGpuMcuQwen4FlashNextTpArgmaxP2pSymbol,
            mcu::kGpuMcuQwen4FlashNextMtpBatchRollbackSymbol,
            mcu::kGpuMcuQwen4FlashNextMtpBatchGdnCommitSymbol,
            mcu::kGpuMcuQwen4FlashNextMtpBatchCopyHiddenSymbol,
            mcu::kGpuMcuQwen4FlashNextLmHeadExl3Symbol,
            mcu::kGpuMcuQwen4FlashNextPleGatherSymbol,
            mcu::kGpuMcuQwen4FlashNextArLoopStepSymbol,
        };
        for (std::size_t i = 0u; i < images.size(); ++i) {
            auto loaded = mcu::GpuMcuAqlCodeObject::load_memory(
                queue, images[i].data, images[i].bytes, symbols[first[i]]);
            if (!loaded.ok()) {
                (void)shutdown();
                return loaded.status();
            }
            modules[i] = loaded.release();
            kernels[first[i]] = modules[i].metadata();
        }
        for (uint32_t i = 0u; i < kernels.size(); ++i) {
            if (std::find(first.begin(), first.end(), i) != first.end()) continue;
            const std::size_t mod_idx = (i < 9u) ? 0u : (i < 18u) ? 1u : 2u;
            auto km = modules[mod_idx].resolve_symbol(session.queue(), symbols[i]);
            if (!km.ok()) {
                (void)shutdown();
                return km.status();
            }
            kernels[i] = km.value();
        }

        const mcu::GpuMcuSessionTableSpec tspec{
            krn::kQwen4FlashNextMcuPlanNodes,
            krn::kQwen4FlashNextMcuVariantCount,
            kPtrSlots,
            kKernargSlots,
            kKernargSlotStride,
            1u,
        };
        if (const Status st = session.allocate_tables(tspec); !st.ok()) {
            (void)shutdown();
            return st;
        }

        const std::size_t lm_buf_elems =
            static_cast<std::size_t>(krn::kQwen4FlashNextVerifyMaxM) *
            krn::kQwen4FlashNextMcuLmHeadBlocks;
        if (hipHostMalloc(reinterpret_cast<void**>(&host_args), sizeof(McuFlashNextHostArgs),
                          hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess ||
            hipHostGetDevicePointer(reinterpret_cast<void**>(&dev_args), host_args, 0u) != hipSuccess ||
            hipHostMalloc(reinterpret_cast<void**>(&host_burst_out), sizeof(McuFlashNextBurstHostOut),
                          hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess ||
            hipHostGetDevicePointer(reinterpret_cast<void**>(&dev_burst_out), host_burst_out, 0u) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&dev_burst_state), sizeof(McuFlashNextBurstDeviceState)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&dev_decode_ctrl), sizeof(krn::Qwen4FlashNextCtrl)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&dev_verify_ctrl), sizeof(krn::Qwen4FlashNextCtrl)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&dev_verify_state_ctrl), sizeof(krn::Qwen4FlashNextVerifyCtrl)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&dev_lm_block_val), lm_buf_elems * sizeof(float)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&dev_lm_block_id), lm_buf_elems * sizeof(int32_t)) != hipSuccess) {
            (void)shutdown();
            return Status::insufficient_memory("flashnext mcu buffer alloc", __FILE__, __LINE__);
        }
        std::memset(host_args, 0, sizeof(McuFlashNextHostArgs));
        std::memset(host_burst_out, 0, sizeof(McuFlashNextBurstHostOut));
        if (hipMemsetAsync(dev_burst_state, 0, sizeof(McuFlashNextBurstDeviceState), session.copy_stream()) != hipSuccess ||
            hipMemsetAsync(dev_decode_ctrl, 0, sizeof(krn::Qwen4FlashNextCtrl), session.copy_stream()) != hipSuccess ||
            hipMemsetAsync(dev_verify_ctrl, 0, sizeof(krn::Qwen4FlashNextCtrl), session.copy_stream()) != hipSuccess ||
            hipMemsetAsync(dev_verify_state_ctrl, 0, sizeof(krn::Qwen4FlashNextVerifyCtrl), session.copy_stream()) != hipSuccess ||
            hipMemsetAsync(dev_lm_block_val, 0, lm_buf_elems * sizeof(float), session.copy_stream()) != hipSuccess ||
            hipMemsetAsync(dev_lm_block_id, 0, lm_buf_elems * sizeof(int32_t), session.copy_stream()) != hipSuccess) {
            (void)shutdown();
            return Status::hip_error("hipMemsetAsync(flashnext mcu)", "zero init failed",
                                     __FILE__, __LINE__);
        }

        std::array<mcu::McuPtrArg, kPtrSlots> h_ptrs{};
        h_ptrs[0].ptr = reinterpret_cast<uint64_t>(&dev_args->mk_args);
        h_ptrs[1].ptr = reinterpret_cast<uint64_t>(&dev_args->lm_args);
        h_ptrs[2].ptr = reinterpret_cast<uint64_t>(&dev_args->lm_exl3_args);
        h_ptrs[3].ptr = reinterpret_cast<uint64_t>(&dev_args->argmax_args);
        h_ptrs[4].ptr = reinterpret_cast<uint64_t>(&dev_burst_state->ple_args);
        h_ptrs[5].ptr = reinterpret_cast<uint64_t>(&dev_args->ar_loop_args);
        h_ptrs[6].ptr = reinterpret_cast<uint64_t>(&dev_burst_state->loop_continue_flag);
        h_ptrs[7].ptr = reinterpret_cast<uint64_t>(&dev_args->mtp_brb_args);
        h_ptrs[8].ptr = reinterpret_cast<uint64_t>(&dev_args->mtp_bgdn_args);
        h_ptrs[9].ptr = reinterpret_cast<uint64_t>(&dev_args->mtp_bcopy_args);

        std::array<mcu::McuPlanNode, krn::kQwen4FlashNextMcuPlanNodes> h_plan{};
        std::array<mcu::McuKernargSourceDesc, krn::kQwen4FlashNextMcuPlanNodes> h_srcs{};

        const uint32_t kHwBar = mcu::kMcuNodeDispatch;
        const uint32_t kHwBarSig =
            mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
            mcu::kMcuNodeForceBarrier | mcu::kMcuNodeChainSignal;
        const uint32_t kChain = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable;
        const uint32_t kChainSig = kChain | mcu::kMcuNodeChainSignal;

        auto def_node = [&](uint32_t pc, uint16_t var_id, uint32_t flags, int32_t ptr_idx,
                            uint32_t gx, uint32_t gy, uint32_t gz, uint16_t next_pc) {
            h_plan[pc].variant_id = var_id;
            h_plan[pc].completion_slot = 0u;
            h_plan[pc].flags = flags;
            h_plan[pc].next = next_pc;
            if (ptr_idx >= 0) {
                h_srcs[pc] = mcu::McuKernargSourceDesc{
                    reinterpret_cast<uint64_t>(session.ptr_args() + static_cast<uint32_t>(ptr_idx)),
                    sizeof(mcu::McuPtrArg),
                    mcu::kMcuKernargSourcePrepared,
                };
            }
            host_bindings[pc].enabled = 1u;
            host_bindings[pc].variant_id = var_id;
            host_bindings[pc].variant_override = 0xFFFFFFFFu;
            host_bindings[pc].workgroup_count_x = gx;
            host_bindings[pc].workgroup_count_y = gy;
            host_bindings[pc].workgroup_count_z = gz;
        };

        // Path 0: Backbone-only
        def_node(0u, 0u, kHwBarSig, 0, active_grid, 1u, 1u, 1u);
        def_node(1u, 0u, mcu::kMcuNodeWaitChain, -1, 1u, 1u, 1u, krn::kQwen4FlashNextMcuEndPc);

        // Path 1: Chained single-step
        def_node(2u, 0u, kHwBar, 0, active_grid, 1u, 1u, 3u);
        def_node(3u, static_cast<uint16_t>(krn::Qwen4FlashNextMcuVariant::LmHeadInt8W32),
                 kHwBar, 1, krn::kQwen4FlashNextMcuLmHeadBlocks, 1u, 1u, 4u);
        def_node(4u, static_cast<uint16_t>(krn::Qwen4FlashNextMcuVariant::LmHeadExl3),
                 kHwBar, 2, krn::kQwen4FlashNextMcuLmHeadBlocks, 1u, 1u, 5u);
        def_node(5u, static_cast<uint16_t>(krn::Qwen4FlashNextMcuVariant::TpArgmaxP2p),
                 kChainSig, 3, 1u, 1u, 1u, 6u);
        def_node(6u, 0u, mcu::kMcuNodeWaitChain, -1, 1u, 1u, 1u, krn::kQwen4FlashNextMcuEndPc);

        // Path 2: Autonomous Multi-Step AR Burst Loop
        def_node(7u, static_cast<uint16_t>(krn::Qwen4FlashNextMcuVariant::PleGather),
                 kHwBar, 4, 4u, 1u, 1u, 8u);
        def_node(8u, 0u, kHwBar, 0, active_grid, 1u, 1u, 9u);
        def_node(9u, static_cast<uint16_t>(krn::Qwen4FlashNextMcuVariant::LmHeadInt8W32),
                 kHwBar, 1, krn::kQwen4FlashNextMcuLmHeadBlocks, 1u, 1u, 10u);
        def_node(10u, static_cast<uint16_t>(krn::Qwen4FlashNextMcuVariant::LmHeadExl3),
                 kHwBar, 2, krn::kQwen4FlashNextMcuLmHeadBlocks, 1u, 1u, 11u);
        def_node(11u, static_cast<uint16_t>(krn::Qwen4FlashNextMcuVariant::TpArgmaxP2p),
                 kChain, 3, 1u, 1u, 1u, 12u);
        def_node(12u, static_cast<uint16_t>(krn::Qwen4FlashNextMcuVariant::ArLoopStep),
                 kChainSig, 5, 1u, 1u, 1u, 13u);
        def_node(13u, 0u, mcu::kMcuNodeWaitChain, -1, 1u, 1u, 1u, 14u);
        def_node(14u, static_cast<uint16_t>(krn::kQwen4FlashNextMcuBurstDecodePc),
                 mcu::kMcuNodeMtpLoopBranch, 6, 1u, 1u, 1u, krn::kQwen4FlashNextMcuEndPc);

        // Path 3: Unified Single & Batch MTP Commit (count = 1..16)
        def_node(15u, static_cast<uint16_t>(krn::Qwen4FlashNextMcuVariant::MtpBatchRollback),
                 kHwBar, 7, 128u, 1u, 1u, 16u);
        def_node(16u, static_cast<uint16_t>(krn::Qwen4FlashNextMcuVariant::MtpBatchGdnCommit),
                 kHwBar, 8, 128u, 1u, kGdnStatesFlashNext, 17u);
        def_node(17u, static_cast<uint16_t>(krn::Qwen4FlashNextMcuVariant::MtpBatchCopyHidden),
                 kHwBarSig, 9, 16u, 1u, 1u, 18u);
        def_node(18u, 0u, mcu::kMcuNodeWaitChain, -1, 1u, 1u, 1u, krn::kQwen4FlashNextMcuEndPc);

        // End sentinel
        h_plan[krn::kQwen4FlashNextMcuEndPc].flags = mcu::kMcuNodeEnd;
        host_bindings[krn::kQwen4FlashNextMcuEndPc].enabled = 1u;
        host_bindings[krn::kQwen4FlashNextMcuEndPc].variant_override = 0xFFFFFFFFu;
        host_bindings[krn::kQwen4FlashNextMcuEndPc].workgroup_count_x = 1u;
        host_bindings[krn::kQwen4FlashNextMcuEndPc].workgroup_count_y = 1u;
        host_bindings[krn::kQwen4FlashNextMcuEndPc].workgroup_count_z = 1u;

        const mcu::AqlMemoryPolicy wp = mcu::kMcuAgentAqlPolicy;
        std::array<mcu::McuKernelVariantDesc, krn::kQwen4FlashNextMcuVariantCount> h_vars{};
        for (uint16_t v = 0u; v < krn::kQwen4FlashNextMcuCoreVariantCount; ++v) {
            h_vars[v] = mcu::make_kernel_variant(
                v, kernels[v], 0u, krn::kQwen4FlashNextThreads, active_grid, wp);
        }
        h_vars[18u] = mcu::make_kernel_variant(18u, kernels[18u], 0u, 256u,
                                               krn::kQwen4FlashNextMcuLmHeadBlocks, wp);
        h_vars[19u] = mcu::make_kernel_variant(19u, kernels[19u], 0u, 256u, 1u, wp);
        h_vars[20u] = mcu::make_kernel_variant(20u, kernels[20u], 0u, 256u, 128u, wp);
        h_vars[21u] = mcu::make_kernel_variant(21u, kernels[21u], 0u, 128u, 128u, wp,
                                               mcu::AqlHiddenArgsPolicy::IfFits,
                                               1u, kGdnStatesFlashNext);
        h_vars[22u] = mcu::make_kernel_variant(22u, kernels[22u], 0u, 256u, 16u, wp);
        h_vars[23u] = mcu::make_kernel_variant(23u, kernels[23u], 0u, 256u,
                                               krn::kQwen4FlashNextMcuLmHeadBlocks, wp);
        h_vars[24u] = mcu::make_kernel_variant(24u, kernels[24u], 0u, 256u, 4u, wp);
        h_vars[25u] = mcu::make_kernel_variant(25u, kernels[25u], 0u, 256u, 1u, wp);

        std::array<mcu::GpuMcuRetainedPacket, krn::kQwen4FlashNextMcuVariantCount> h_ret{};
        for (std::size_t i = 0u; i < h_vars.size(); ++i) h_ret[i] = h_vars[i].packet;

        if (const Status st = session.upload_tables(
                h_ptrs.data(), h_ptrs.size(),
                h_plan.data(), h_plan.size(),
                h_vars.data(), h_vars.size(),
                h_ret.data(), h_ret.size(),
                h_srcs.data(), h_srcs.size(),
                host_bindings.data(), host_bindings.size());
            !st.ok()) {
            (void)shutdown();
            return st;
        }
        bindings_dirty = false;

        mcu::GpuMcuSessionFsmSpec fspec{};
        fspec.plan_id = krn::kQwen4FlashNextMcuPlanId;
        fspec.variant_count = krn::kQwen4FlashNextMcuVariantCount;
        fspec.lds_budget_bytes = mcu::kGpuMcuQwen4FsmDynamicLdsBytes;
        fspec.chain_max_rows = 32u;
        fspec.queue_ahead_depth = 32u;
        fspec.doorbell_batch = 8u;
        if (const Status st = session.create_and_configure_fsm(fspec); !st.ok()) {
            (void)shutdown();
            return st;
        }
        initialized = true;
        return Status::make_ok();
    }

    Status sync_bindings_if_dirty() {
        if (!bindings_dirty) return Status::make_ok();
        if (hipMemcpyAsync(session.bindings(), host_bindings.data(),
                           host_bindings.size() * sizeof(mcu::McuRuntimeNodeBinding),
                           hipMemcpyHostToDevice, session.copy_stream()) != hipSuccess) {
            return Status::hip_error("hipMemcpyAsync(flashnext mcu bindings)",
                                     "upload failed", __FILE__, __LINE__);
        }
        const Status st = session.wait_stream(session.copy_stream(), 10000u);
        if (!st.ok()) return st;
        bindings_dirty = false;
        return Status::make_ok();
    }

    void set_binding(uint32_t pc, uint8_t enabled, uint16_t var_id,
                     uint32_t gx, uint32_t gy = 1u, uint32_t gz = 1u) noexcept {
        auto& b = host_bindings[pc];
        if (b.enabled != enabled || b.variant_id != var_id ||
            b.workgroup_count_x != gx || b.workgroup_count_y != gy ||
            b.workgroup_count_z != gz) {
            b.enabled = enabled;
            b.variant_id = var_id;
            b.variant_override = 0xFFFFFFFFu;
            b.workgroup_count_x = gx;
            b.workgroup_count_y = gy;
            b.workgroup_count_z = gz;
            bindings_dirty = true;
        }
    }

    Status ensure_started(hipStream_t stream) {
        bool started_now = false;
        const Status st = session.ensure_started(stream, &started_now);
        if (st.ok() && started_now) {
            ++resident_starts;
        }
        return st;
    }

    uint32_t submit_epoch(uint32_t entry_pc, uint32_t active_rows) noexcept {
        const uint32_t epoch = session.next_epoch();
        uint32_t* sig = session.signals_host();
        sig[3] = active_rows;
        sig[4] = entry_pc;
        sig[5] = krn::kQwen4FlashNextMcuPlanNodes;
        sig[6] = 0u;
        std::atomic_ref<uint32_t>(sig[0]).store(epoch, std::memory_order_release);
        return epoch;
    }

    Status release() noexcept {
        if (!initialized) return Status::make_ok();
        auto scope = shelf::gpu::ScopedDevice::create(device);
        if (!scope.ok()) return scope.status();
        Status first = Status::make_ok();
        if (pending_commit_active) {
            uint32_t kicks = 0u;
            const Status wst = session.wait_epoch_done(
                pending_commit_epoch, mcu_flashnext_timeout_ms(), &kicks);
            host_doorbell_kicks += kicks;
            pending_commit_active = false;
            pending_commit_epoch = 0u;
            if (!wst.ok()) first = wst;
        }
        const Status rst = session.stop_resident();
        if (first.ok() && !rst.ok()) first = rst;
        return first;
    }

    Status shutdown() noexcept {
        if (initialized && env_flag_set_local("SHELF_MCU_FLASHNEXT_STATS") && epochs > 0u) {
            std::fprintf(stderr,
                         "[shelf][gpu-mcu][flashnext] dev=%d epochs=%llu burst_epochs=%llu "
                         "burst_steps=%llu chained_lm_head=%llu mtp_commit=%llu "
                         "mtp_batch_commit=%llu active_grid=%u shared_wgp=%u "
                         "resident_starts=%llu kicks=%llu\n",
                         device,
                         static_cast<unsigned long long>(epochs),
                         static_cast<unsigned long long>(burst_epochs),
                         static_cast<unsigned long long>(burst_total_steps),
                         static_cast<unsigned long long>(chained_lm_head_epochs),
                         static_cast<unsigned long long>(mtp_commit_epochs),
                         static_cast<unsigned long long>(mtp_batch_commit_epochs),
                         active_grid,
                         session.shared_wgp() ? 1u : 0u,
                         static_cast<unsigned long long>(resident_starts),
                         static_cast<unsigned long long>(host_doorbell_kicks));
        }
        Status first = Status::make_ok();
        auto note = [&](Status s) {
            if (!s.ok() && first.ok()) first = s;
        };
        if (device >= 0) {
            auto scope = shelf::gpu::ScopedDevice::create(device);
            note(release());
            note(session.shutdown());
            for (auto& m : modules) note(m.shutdown());
            auto free_dev = [&](auto*& p, const char* what) {
                if (p != nullptr) {
                    const hipError_t e = hipFree(p);
                    if (e != hipSuccess) {
                        note(Status::hip_error(what, hipGetErrorString(e), __FILE__, __LINE__));
                    }
                    p = nullptr;
                }
            };
            auto free_host = [&](auto*& p, const char* what) {
                if (p != nullptr) {
                    const hipError_t e = hipHostFree(p);
                    if (e != hipSuccess) {
                        note(Status::hip_error(what, hipGetErrorString(e), __FILE__, __LINE__));
                    }
                    p = nullptr;
                }
            };
            free_dev(dev_burst_state, "hipFree(flashnext mcu burst_state)");
            free_dev(dev_decode_ctrl, "hipFree(flashnext mcu decode_ctrl)");
            free_dev(dev_verify_ctrl, "hipFree(flashnext mcu verify_ctrl)");
            free_dev(dev_verify_state_ctrl, "hipFree(flashnext mcu verify_state_ctrl)");
            free_dev(dev_lm_block_val, "hipFree(flashnext mcu lm_block_val)");
            free_dev(dev_lm_block_id, "hipFree(flashnext mcu lm_block_id)");
            free_host(host_args, "hipHostFree(flashnext mcu host_args)");
            dev_args = nullptr;
            free_host(host_burst_out, "hipHostFree(flashnext mcu host_burst_out)");
            dev_burst_out = nullptr;
        }
        initialized = false;
        device = -1;
        return first;
    }

    ~McuFlashNextRuntime() noexcept { (void)shutdown(); }
};

bool mcu_flashnext_enabled(int device) noexcept {
    return mcu::mcu_flashnext_resolved_enabled(device);
}

bool mcu_flashnext_eligible(const HostExecutionContext& ctx) noexcept {
    if (!mcu_flashnext_enabled()) return false;
    if (ctx.capturing_graph || ctx.cvec.valid() || ctx.value_trace ||
        ctx.layer_override_count != 0u || ctx.cpu_moe != nullptr) {
        return false;
    }
    if (ctx.tp_size != 1u && ctx.tp_size != 2u && ctx.tp_size != 4u) return false;
    if (ctx.role != ExecutionRole::Decode && ctx.role != ExecutionRole::Verify) return false;
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0) return false;
    return mcu::gpu_mcu_device_supported(dev);
}

Result<bool> probe_qwen4_flashnext_mcu_plan(
    const Program& program,
    const HostExecutionContext& ctx,
    size_t tail_begin,
    const uint16_t* final_hidden,
    McuFlashNextLmHeadPlan& out_plan) {
    out_plan = McuFlashNextLmHeadPlan{};
    if (final_hidden == nullptr || tail_begin >= program.dispatches.size()) return false;
    if (!greedy_sampling_eligible_flashnext(ctx)) return false;

    const uint32_t max_input_rows = ctx.actual_rows;
    const uint32_t out_rows = ctx.actual_outputs;
    if (max_input_rows == 0u || max_input_rows > krn::kQwen4FlashNextVerifyMaxM ||
        out_rows == 0u || out_rows > max_input_rows) {
        return false;
    }

    uint16_t* gathered_hidden_out = nullptr;
    const uint32_t* out_row_indices = nullptr;
    size_t cur = tail_begin;
    const size_t n = program.dispatches.size();

    if (cur < n && program.dispatches[cur].kernel_id == KernelId::OUTPUT_GATHER) {
        const auto& d = program.dispatches[cur];
        if (d.input_count < 1u || d.output_count < 1u) return false;
        const uint32_t out_slot = d.output_slots[0];
        if (out_slot < program.values.size() &&
            program.values[out_slot].storage == ::shelf::runtime::ValueStorage::EXTERNAL_OUTPUT) {
            auto out_res = ::shelf::execution::resolve_host_value(
                program, ::shelf::runtime::ValueId{out_slot}, ctx);
            if (!out_res.ok()) return false;
            const auto& ov = out_res.value();
            if (ov.ptr == nullptr || ov.dtype != ::shelf::runtime::ValueDType::BF16 ||
                ov.feature_count != krn::kQwen4FlashNextHidden ||
                ov.row_stride != krn::kQwen4FlashNextHidden) {
                return false;
            }
            gathered_hidden_out = static_cast<uint16_t*>(ov.ptr);
        }
        out_row_indices = ctx.device_output_rows;
        ++cur;
    }

    if (cur >= n) return false;
    const auto& lm = program.dispatches[cur];
    if (lm.weight_index >= ctx.weight_count) return false;
    const WeightSlot& w = ctx.weights[lm.weight_index];
    const uint32_t vocab_offset = w.vocab_sharded ? w.vocab_offset : w.output_col_offset;
    if (!krn::qwen4_flashnext_mcu_vocab_valid(vocab_offset, w.rows) ||
        w.cols != krn::kQwen4FlashNextHidden || w.experts != 1u) {
        return false;
    }

    bool is_exl3 = false;
    uint32_t rate_x2 = 0u;
    uint32_t mul_scale_mode = 0u;
    if (lm.kernel_id == KernelId::LINEAR_INT8_W32 &&
        w.format == ::shelf::quantization::WeightFormat::Int8W32) {
        const std::size_t exp_code_stride = w.cols;
        const std::size_t exp_scale_stride = (static_cast<std::size_t>(w.cols) >> 5u) * 2u;
        if (w.k_padded != w.cols || w.payload.block.preshuffled ||
            (w.payload.block.weight_scale_group != 0u &&
             w.payload.block.weight_scale_group != 32u) ||
            w.payload.block.codes == nullptr || w.payload.block.scales == nullptr ||
            (w.payload.block.codes_row_stride_bytes != 0u &&
             w.payload.block.codes_row_stride_bytes != exp_code_stride) ||
            (w.payload.block.scale_row_stride_bytes != 0u &&
             w.payload.block.scale_row_stride_bytes != exp_scale_stride)) {
            return false;
        }
        is_exl3 = false;
    } else if (lm.kernel_id == KernelId::LINEAR_EXL3_INT8 &&
               w.format == ::shelf::quantization::WeightFormat::Exl3Mul24) {
        if ((w.rows % 128u) != 0u || (w.cols % 128u) != 0u ||
            w.payload.exl3.codes == nullptr || w.payload.exl3.suh == nullptr ||
            w.payload.exl3.svh == nullptr || w.payload.exl3.ka > 8u ||
            w.payload.exl3.exl3_mod4_packed != 0u) {
            return false;
        }
        rate_x2 = 2u * w.payload.exl3.ka + static_cast<uint32_t>(w.payload.exl3.half_rate);
        if (rate_x2 == 0u && w.payload.exl3.rate_blocks == nullptr) return false;
        if (rate_x2 != 0u && (rate_x2 < 2u || rate_x2 > 16u)) return false;
        mul_scale_mode = 0u;
        is_exl3 = true;
    } else {
        return false;
    }
    ++cur;

    bool saw_sample = false;
    int32_t* out_tokens = nullptr;
    for (; cur < n; ++cur) {
        const auto& sd = program.dispatches[cur];
        if (sd.kernel_id == KernelId::SAMPLING && sd.output_count >= 1u) {
            auto sres = ::shelf::execution::resolve_host_value(
                program, ::shelf::runtime::ValueId{sd.output_slots[0]}, ctx);
            if (!sres.ok() || sres.value().ptr == nullptr) return false;
            out_tokens = static_cast<int32_t*>(sres.value().ptr);
            saw_sample = true;
        } else {
            return false;
        }
    }
    if (!saw_sample || out_tokens == nullptr) return false;

    out_plan.valid = true;
    out_plan.is_exl3 = is_exl3;
    out_plan.hidden = final_hidden;
    out_plan.output_hidden_out = gathered_hidden_out;
    out_plan.output_row_indices = out_row_indices;
    out_plan.out_tokens = out_tokens;
    out_plan.rows = out_rows;
    out_plan.max_input_rows = max_input_rows;
    out_plan.hidden_size = krn::kQwen4FlashNextHidden;
    out_plan.hidden_row_stride = krn::kQwen4FlashNextHidden;
    out_plan.vocab = w.rows;
    out_plan.vocab_offset = vocab_offset;
    if (is_exl3) {
        out_plan.trellis = static_cast<const uint32_t*>(w.payload.exl3.codes);
        out_plan.suh = static_cast<const uint16_t*>(w.payload.exl3.suh);
        out_plan.svh = static_cast<const uint16_t*>(w.payload.exl3.svh);
        out_plan.rate_blocks = w.payload.exl3.rate_blocks;
        out_plan.rate_x2 = rate_x2;
        out_plan.mul_scale_mode = mul_scale_mode;
        out_plan.nmajor = 1u;
        const uint32_t vblocks = w.rows >> 7u;
        out_plan.num_blocks = std::min(krn::kQwen4FlashNextMcuLmHeadBlocks, std::max(1u, vblocks));
    } else {
        out_plan.codes = static_cast<const uint8_t*>(w.payload.block.codes);
        out_plan.scales = static_cast<const uint16_t*>(w.payload.block.scales);
        const uint32_t vblocks = (w.rows + 7u) >> 3u;
        out_plan.num_blocks = std::min(krn::kQwen4FlashNextMcuLmHeadBlocks, std::max(1u, vblocks));
    }
    return true;
}

Result<bool> try_qwen4_flashnext_mcu_execute(
    McuFlashNextRuntime*& rt,
    const krn::Qwen4FlashNextMegakernelArgs& args,
    bool use_multi,
    bool retain_resident,
    hipStream_t stream,
    const McuFlashNextLmHeadPlan* chained_lm_head,
    bool* out_tail_executed,
    mcu::McuMultiReqBurstContext* burst,
    const HostExecutionContext* burst_ctx,
    bool* out_burst_executed) {
    if (out_tail_executed != nullptr) *out_tail_executed = false;
    if (out_burst_executed != nullptr) *out_burst_executed = false;

    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0) return false;
    if (!mcu_flashnext_enabled(dev) || !mcu::gpu_mcu_device_supported(dev)) return false;
    if (!krn::qwen4_flashnext_mcu_args_valid(args, use_multi)) return false;

    const uint16_t var_id = krn::qwen4_flashnext_mcu_select_variant(
        use_multi, args.kv_dtype, args.tp_size);
    if (var_id == krn::kQwen4FlashNextMcuInvalidVariant) return false;

    if (rt == nullptr) {
        rt = new McuFlashNextRuntime();
    }
    if (!rt->initialized || rt->device != dev) {
        const Status st = rt->init(dev);
        if (!st.ok()) return false;
    }
    if (rt->pending_commit_active) {
        return Status::invalid_state(
            "flashnext mcu previous MTP commit still in flight", __FILE__, __LINE__);
    }

    if (stream != nullptr) {
        const hipError_t sync_err = hipStreamSynchronize(stream);
        if (sync_err != hipSuccess) {
            return Status::hip_error("hipStreamSynchronize(pre-flashnext-mcu)",
                                     hipGetErrorString(sync_err), __FILE__, __LINE__);
        }
    }

    const bool use_chain = (chained_lm_head != nullptr && chained_lm_head->valid);
    bool use_burst = false;
    bool use_burst_ple = false;
    uint32_t ple_blocks = 1u;
    uint32_t burst_steps = 1u;

    const bool burst_has_ctx_slots =
        (burst_ctx != nullptr && burst_ctx->scheduled_requests != nullptr);
    const bool burst_identity_ok =
        (burst_ctx == nullptr)
            ? (chained_lm_head != nullptr &&
               chained_lm_head->output_row_indices == nullptr &&
               chained_lm_head->output_hidden_out == nullptr)
            : (burst_ctx->role == ExecutionRole::Decode &&
               burst_ctx->actual_rows == args.rows &&
               burst_ctx->actual_outputs == args.rows);
    if (use_chain && burst != nullptr &&
        (burst_has_ctx_slots || args.slots != nullptr) &&
        burst->max_burst_steps >= 2u &&
        args.rows == chained_lm_head->rows &&
        burst_identity_ok) {
        const uint32_t rows = args.rows;
        const bool need_ple = (args.ple_external != nullptr);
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
            use_burst = true;
            use_burst_ple = need_ple;
            burst_steps = std::min<uint32_t>(burst->max_burst_steps, mcu::kMultiReqMaxBurstSteps);
            if (use_burst_ple) {
                const uint32_t total_pairs = rows * burst->ple_gather.head_count;
                ple_blocks = std::max(1u, (total_pairs + 63u) >> 6u);
            }
        }
    }

    krn::Qwen4FlashNextMegakernelArgs mcu_args = args;
    mcu_args.ctrl = use_multi ? rt->dev_verify_ctrl : rt->dev_decode_ctrl;
    if (use_multi) {
        mcu_args.verify_ctrl = rt->dev_verify_state_ctrl;
    }

    if (use_burst) {
        McuFlashNextBurstDeviceState bstate{};
        for (uint32_t r = 0u; r < args.rows; ++r) {
            bstate.decode_tokens_dev[r] = burst->initial_tokens[r];
            bstate.decode_positions_dev[r] = burst->initial_positions[r];
            bstate.decode_rope_positions_dev[r] = burst->initial_rope_positions[r];
            if (burst_has_ctx_slots) {
                bstate.decode_slots_dev[r] = burst_ctx->scheduled_requests[r].sequence->slot;
            }
        }
        if (use_burst_ple) {
            bstate.ple_args = burst->ple_gather;
            bstate.ple_args.rows = args.rows;
            bstate.ple_args.current_tokens = rt->dev_burst_state->decode_tokens_dev;
            bstate.ple_args.output = const_cast<uint16_t*>(
                reinterpret_cast<const uint16_t*>(args.ple_external));
        }
        bstate.loop_continue_flag = 0u;
        if (hipMemcpyAsync(rt->dev_burst_state, &bstate, sizeof(bstate),
                           hipMemcpyHostToDevice, rt->session.copy_stream()) != hipSuccess) {
            return Status::hip_error("hipMemcpyAsync(flashnext burst state)",
                                     "upload failed", __FILE__, __LINE__);
        }
        const Status wst = rt->session.wait_stream(rt->session.copy_stream(), 10000u);
        if (!wst.ok()) return wst;

        mcu_args.token_ids = rt->dev_burst_state->decode_tokens_dev;
        mcu_args.positions = rt->dev_burst_state->decode_positions_dev;
        mcu_args.rope_positions =
            (args.rope_positions != nullptr) ? rt->dev_burst_state->decode_rope_positions_dev : nullptr;
        mcu_args.slots = burst_has_ctx_slots ? rt->dev_burst_state->decode_slots_dev : args.slots;

        rt->host_burst_out->steps_executed = 0u;

        auto& la = rt->host_args->ar_loop_args;
        la = krn::Qwen4FlashNextMcuArLoopStepArgs{};
        la.sampled_tokens_in = chained_lm_head->out_tokens;
        la.decode_tokens_dev = rt->dev_burst_state->decode_tokens_dev;
        la.decode_positions_dev = rt->dev_burst_state->decode_positions_dev;
        la.decode_rope_positions_dev =
            (args.rope_positions != nullptr) ? rt->dev_burst_state->decode_rope_positions_dev : nullptr;
        la.emitted_tokens = rt->dev_burst_out->emitted_tokens;
        la.steps_executed_out = &rt->dev_burst_out->steps_executed;
        la.loop_continue_flag = &rt->dev_burst_state->loop_continue_flag;
        la.ple_args = use_burst_ple ? &rt->dev_burst_state->ple_args : nullptr;
        la.error_word = args.error_word;
        la.fg4_aborted = args.fg4_aborted;
        la.rows = args.rows;
        la.max_steps = burst_steps;
        la.stop_token_count =
            std::min<uint32_t>(burst->stop_token_count, mcu::kMultiReqMaxStopTokens);
        la.has_ple = use_burst_ple ? 1u : 0u;
        for (uint32_t k = 0u; k < la.stop_token_count; ++k) {
            la.stop_tokens[k] = burst->stop_tokens[k];
        }
        for (uint32_t r = 0u; r < args.rows; ++r) {
            la.row_remaining_tokens[r] = burst->row_remaining_tokens[r];
            la.row_kv_steps_left[r] = burst->row_kv_steps_left[r];
            la.row_ignore_eos[r] = static_cast<uint8_t>(burst->row_ignore_eos[r] ? 1u : 0u);
        }
    }

    rt->host_args->mk_args = mcu_args;

    uint32_t entry_pc = krn::kQwen4FlashNextMcuBackbonePc;
    if (use_chain) {
        if (chained_lm_head->is_exl3) {
            auto& ex = rt->host_args->lm_exl3_args;
            ex = krn::Qwen4FlashNextMcuLmHeadExl3Args{};
            ex.hidden = chained_lm_head->hidden;
            ex.output_hidden_out = use_burst ? nullptr : chained_lm_head->output_hidden_out;
            ex.output_row_indices = use_burst ? nullptr : chained_lm_head->output_row_indices;
            ex.trellis = chained_lm_head->trellis;
            ex.suh = chained_lm_head->suh;
            ex.svh = chained_lm_head->svh;
            ex.rate_blocks = chained_lm_head->rate_blocks;
            ex.block_max_val = rt->dev_lm_block_val;
            ex.block_max_id = rt->dev_lm_block_id;
            ex.rows = chained_lm_head->rows;
            ex.max_input_rows = chained_lm_head->max_input_rows;
            ex.hidden_size = chained_lm_head->hidden_size;
            ex.hidden_row_stride = chained_lm_head->hidden_row_stride;
            ex.vocab = chained_lm_head->vocab;
            ex.vocab_offset = chained_lm_head->vocab_offset;
            ex.num_blocks = chained_lm_head->num_blocks;
            ex.rate_x2 = chained_lm_head->rate_x2;
            ex.mul_scale_mode = chained_lm_head->mul_scale_mode;
            ex.nmajor = chained_lm_head->nmajor;
        } else {
            auto& lm = rt->host_args->lm_args;
            lm = krn::Qwen4FlashNextMcuLmHeadArgs{};
            lm.hidden = chained_lm_head->hidden;
            lm.output_hidden_out = use_burst ? nullptr : chained_lm_head->output_hidden_out;
            lm.codes = chained_lm_head->codes;
            lm.scales = chained_lm_head->scales;
            lm.output_row_indices = use_burst ? nullptr : chained_lm_head->output_row_indices;
            lm.block_max_val = rt->dev_lm_block_val;
            lm.block_max_id = rt->dev_lm_block_id;
            lm.rows = chained_lm_head->rows;
            lm.max_input_rows = chained_lm_head->max_input_rows;
            lm.hidden_size = chained_lm_head->hidden_size;
            lm.hidden_row_stride = chained_lm_head->hidden_row_stride;
            lm.vocab = chained_lm_head->vocab;
            lm.vocab_offset = chained_lm_head->vocab_offset;
            lm.num_blocks = chained_lm_head->num_blocks;
        }

        auto& am = rt->host_args->argmax_args;
        am = krn::Qwen4FlashNextMcuTpArgmaxArgs{};
        am.block_max_val = rt->dev_lm_block_val;
        am.block_max_id = rt->dev_lm_block_id;
        am.out_tokens = chained_lm_head->out_tokens;
        am.out_tokens_host = chained_lm_head->out_tokens_host;
        for (uint32_t r = 0u; r < 4u; ++r) {
            am.fg4_inbox[r] = args.fg4_inbox[r];
            am.fg4_flags[r] = args.fg4_flags[r];
        }
        am.fg4_seq = args.fg4_seq;
        am.fg4_aborted = args.fg4_aborted;
        am.error_word = args.error_word;
        am.rows = chained_lm_head->rows;
        am.num_blocks = chained_lm_head->num_blocks;
        am.tp_size = args.tp_size;
        am.tp_rank = args.tp_rank;

        if (use_burst) {
            entry_pc = use_burst_ple ? krn::kQwen4FlashNextMcuBurstStartPc
                                     : krn::kQwen4FlashNextMcuBurstDecodePc;
            rt->set_binding(7u, use_burst_ple ? 1u : 0u,
                            static_cast<uint16_t>(krn::Qwen4FlashNextMcuVariant::PleGather),
                            ple_blocks);
            rt->set_binding(8u, 1u, var_id, rt->active_grid);
            rt->set_binding(9u, chained_lm_head->is_exl3 ? 0u : 1u,
                            static_cast<uint16_t>(krn::Qwen4FlashNextMcuVariant::LmHeadInt8W32),
                            chained_lm_head->num_blocks);
            rt->set_binding(10u, chained_lm_head->is_exl3 ? 1u : 0u,
                            static_cast<uint16_t>(krn::Qwen4FlashNextMcuVariant::LmHeadExl3),
                            chained_lm_head->num_blocks);
        } else {
            entry_pc = krn::kQwen4FlashNextMcuChainedPc;
            rt->set_binding(2u, 1u, var_id, rt->active_grid);
            rt->set_binding(3u, chained_lm_head->is_exl3 ? 0u : 1u,
                            static_cast<uint16_t>(krn::Qwen4FlashNextMcuVariant::LmHeadInt8W32),
                            chained_lm_head->num_blocks);
            rt->set_binding(4u, chained_lm_head->is_exl3 ? 1u : 0u,
                            static_cast<uint16_t>(krn::Qwen4FlashNextMcuVariant::LmHeadExl3),
                            chained_lm_head->num_blocks);
        }
    } else {
        entry_pc = krn::kQwen4FlashNextMcuBackbonePc;
        rt->set_binding(0u, 1u, var_id, rt->active_grid);
    }

    if (const Status bst = rt->sync_bindings_if_dirty(); !bst.ok()) return bst;
    if (const Status sst = rt->ensure_started(stream); !sst.ok()) return sst;

    std::atomic_thread_fence(std::memory_order_release);
    const uint32_t epoch = rt->submit_epoch(entry_pc, args.rows);
    uint32_t kicks = 0u;
    const Status wst = rt->session.wait_epoch_done(epoch, mcu_flashnext_timeout_ms(), &kicks);
    rt->host_doorbell_kicks += kicks;
    if (!wst.ok()) {
        const auto* hs = rt->session.fsm().host_state();
        std::fprintf(stderr,
                     "[shelf][gpu-mcu][flashnext] timeout: dev=%d tp=%u rank=%u rows=%u "
                     "var=%u grid=%u shared=%u entry_pc=%u epoch=%u kicks=%u "
                     "wait_pc=%u read=%llu write=%llu sup=%u fault=%u fpc=%u fvar=%u\n",
                     dev, args.tp_size, args.tp_rank, args.rows,
                     static_cast<unsigned>(var_id), rt->active_grid,
                     rt->session.shared_wgp() ? 1u : 0u, entry_pc, epoch, kicks,
                     rt->session.fsm().last_wait_pc(),
                     static_cast<unsigned long long>(rt->session.queue().host_consumed_index()),
                     static_cast<unsigned long long>(rt->session.queue().host_queued_index()),
                     hs ? hs->supervisor : 0u, hs ? hs->fault_code : 0u,
                     hs ? hs->fault_pc : 0u, hs ? hs->fault_variant : 0u);
        std::fflush(stderr);
        rt->initialized = false;
        (void)rt->session.stop_resident();
        return wst;
    }
    const uint32_t rc = std::atomic_ref<uint32_t>(rt->session.signals_host()[2])
                            .load(std::memory_order_acquire);
    if (rc != 0u) {
        const auto* hs = rt->session.fsm().host_state();
        std::fprintf(stderr,
                     "[shelf][gpu-mcu][flashnext] fsm err: dev=%d rc=%u sup=%u fault=%u fpc=%u fvar=%u\n",
                     dev, rc, hs ? hs->supervisor : 0u, hs ? hs->fault_code : 0u,
                     hs ? hs->fault_pc : 0u, hs ? hs->fault_variant : 0u);
        std::fflush(stderr);
        rt->initialized = false;
        (void)rt->session.stop_resident();
        return Status::invalid_state("flashnext mcu fsm returned error", __FILE__, __LINE__);
    }

    ++rt->epochs;
    if (use_chain) ++rt->chained_lm_head_epochs;
    if (use_burst) {
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint32_t steps = std::min<uint32_t>(
            rt->host_burst_out->steps_executed, burst_steps);
        burst->executed = (steps > 0u);
        burst->steps_executed = steps;
        for (uint32_t s = 0u; s < steps; ++s) {
            for (uint32_t r = 0u; r < args.rows; ++r) {
                burst->step_tokens[s][r] =
                    rt->host_burst_out->emitted_tokens[s * args.rows + r];
            }
        }
        ++rt->burst_epochs;
        rt->burst_total_steps += steps;
        if (out_burst_executed != nullptr) *out_burst_executed = burst->executed;
    }

    if (!retain_resident) {
        const Status rst = rt->release();
        if (!rst.ok()) return rst;
    }
    if (out_tail_executed != nullptr) *out_tail_executed = use_chain;
    return true;
}

Result<uint32_t> submit_qwen4_flashnext_mcu_mtp_batch_commit(
    void* cache_opaque,
    const ::shelf::runtime::ExecutorConfig::McuMtpBatchCommitRequest& req) {
    McuFlashNextRuntime* rt = get_qwen4_flashnext_mcu_runtime_from_cache(cache_opaque);
    if (rt == nullptr || !rt->initialized || !rt->session.fsm().valid()) {
        return 0u;
    }
    if (rt->pending_commit_active) {
        return Status::invalid_state(
            "flashnext mcu batch MTP commit already in flight", __FILE__, __LINE__);
    }
    if (req.rollback_count > krn::kQwen4FlashNextMcuBatchMaxEntries ||
        req.gdn_commit_count > krn::kQwen4FlashNextMcuBatchMaxEntries ||
        req.copy_hidden_count > krn::kQwen4FlashNextMcuBatchMaxEntries) {
        return 0u;
    }
    if (req.has_gdn && req.gdn_commit_count > 0u &&
        (req.gdn_head_k != 128u || req.gdn_head_v == 0u ||
         req.gdn_num_v_heads == 0u || req.gdn_num_states != kGdnStatesFlashNext)) {
        return 0u;
    }
    auto scope = shelf::gpu::ScopedDevice::create(rt->device);
    if (!scope.ok()) return scope.status();

    if (req.stream != nullptr) {
        const hipError_t se = hipStreamSynchronize(req.stream);
        if (se != hipSuccess) {
            return Status::hip_error("hipStreamSynchronize(pre-flashnext-mtp-batch-commit)",
                                     hipGetErrorString(se), __FILE__, __LINE__);
        }
    }

    auto& rb = rt->host_args->mtp_brb_args;
    rb = krn::Qwen4FlashNextMcuBatchRollbackArgs{};
    uint32_t rb_gx = 1u;
    uint32_t rb_gy = 1u;
    if (req.rollback_count > 0u) {
        rb.count = req.rollback_count;
        rb.qsa_num_states = req.qsa_num_states;
        rb.qsa_partial_elems = req.qsa_partial_elems;
        rb.ple_num_states = req.ple_num_states;
        rb.ple_history_elems = req.ple_history_elems;
        rb.gdn_conv_base = reinterpret_cast<uint16_t*>(req.gdn_conv_base);
        rb.gdn_hist_conv_base = reinterpret_cast<const uint16_t*>(req.gdn_hist_conv_base);
        rb.gdn_conv_slot_stride = req.gdn_conv_slot_stride;
        rb.gdn_hist_row_stride = req.gdn_hist_row_stride;
        rb.qsa_partial_base = req.qsa_partial_base;
        rb.qsa_hist_partial = req.qsa_hist_partial;
        rb.qsa_pool_count_base = req.qsa_pool_count_base;
        rb.qsa_partial_count_base = req.qsa_partial_count_base;
        rb.qsa_hist_counts = req.qsa_hist_counts;
        rb.qsa_partial_slot_stride = req.qsa_partial_slot_stride;
        rb.qsa_partial_layer_stride = req.qsa_partial_layer_stride;
        rb.qsa_hist_partial_state_stride = req.qsa_hist_partial_state_stride;
        rb.qsa_count_slot_stride = req.qsa_count_slot_stride;
        rb.qsa_count_layer_stride = req.qsa_count_layer_stride;
        rb.qsa_hist_count_state_stride = req.qsa_hist_count_state_stride;
        rb.ple_base = req.ple_base;
        rb.ple_hist_store = req.ple_hist_store;
        rb.ple_slot_stride = req.ple_slot_stride;
        rb.ple_layer_stride = req.ple_layer_stride;
        rb.ple_hist_state_stride = req.ple_hist_state_stride;
        for (uint32_t i = 0u; i < req.rollback_count; ++i) {
            rb.slots[i] = req.rollback_slots[i];
            rb.gdn_conv_rows[i] = req.rollback_gdn_conv_rows[i];
            rb.qsa_rows[i] = req.rollback_qsa_rows[i];
            rb.entry_flags[i] = req.rollback_flags[i];
        }
        rb_gx = 48u + req.qsa_num_states + req.ple_num_states;
        rb_gy = req.rollback_count;
    }

    auto& gdn = rt->host_args->mtp_bgdn_args;
    gdn = krn::Qwen4FlashNextMcuBatchGdnCommitArgs{};
    uint32_t gdn_gx = 1u;
    uint32_t gdn_gy = 1u;
    const bool do_gdn = req.has_gdn && req.gdn_commit_count > 0u;
    if (do_gdn) {
        gdn.count = req.gdn_commit_count;
        gdn.num_v_heads = req.gdn_num_v_heads;
        gdn.head_k = req.gdn_head_k;
        gdn.head_v = req.gdn_head_v;
        gdn.num_gdn_states = req.gdn_num_states;
        gdn.max_sequences = req.gdn_max_sequences;
        gdn.anchor_write = req.anchor_write ? 1u : 0u;
        gdn.recurrent_state = req.gdn_recurrent_base;
        gdn.recurrent_slot_stride = req.gdn_recurrent_slot_stride;
        gdn.recurrent_layer_stride = req.gdn_recurrent_layer_stride;
        gdn.compact_delta = req.gdn_compact_delta;
        gdn.compact_k = req.gdn_compact_k;
        gdn.compact_a = req.gdn_compact_a;
        gdn.compact_delta_layer_stride = req.gdn_compact_delta_layer_stride;
        gdn.compact_k_layer_stride = req.gdn_compact_k_layer_stride;
        gdn.compact_a_layer_stride = req.gdn_compact_a_layer_stride;
        gdn.compact_row_capacity = req.gdn_compact_row_capacity;
        for (uint32_t i = 0u; i < req.gdn_commit_count; ++i) {
            gdn.slots[i] = req.commit_slots[i];
            gdn.row_begins[i] = req.commit_row_begins[i];
            gdn.row_counts[i] = req.commit_row_counts[i];
        }
        gdn_gx = req.gdn_num_v_heads * ((req.gdn_head_v + 31u) / 32u);
        gdn_gy = req.gdn_commit_count;
    }

    auto& cp = rt->host_args->mtp_bcopy_args;
    cp = krn::Qwen4FlashNextMcuBatchCopyHiddenArgs{};
    cp.count = req.copy_hidden_count;
    for (uint32_t i = 0u; i < req.copy_hidden_count; ++i) {
        cp.srcs[i] = req.copy_srcs[i];
        cp.dsts[i] = req.copy_dsts[i];
        cp.bytes[i] = req.copy_bytes[i];
    }

    rt->set_binding(15u, req.rollback_count > 0u ? 1u : 0u,
                    static_cast<uint16_t>(krn::Qwen4FlashNextMcuVariant::MtpBatchRollback),
                    rb_gx, rb_gy, 1u);
    rt->set_binding(16u, do_gdn ? 1u : 0u,
                    static_cast<uint16_t>(krn::Qwen4FlashNextMcuVariant::MtpBatchGdnCommit),
                    gdn_gx, gdn_gy, kGdnStatesFlashNext);
    rt->set_binding(17u, 1u,
                    static_cast<uint16_t>(krn::Qwen4FlashNextMcuVariant::MtpBatchCopyHidden),
                    16u, std::max<uint32_t>(1u, req.copy_hidden_count), 1u);
    if (const Status bst = rt->sync_bindings_if_dirty(); !bst.ok()) return bst;

    const uint32_t entry_pc = (req.rollback_count > 0u)
        ? krn::kQwen4FlashNextMcuMtpBatchCommitPartialPc
        : krn::kQwen4FlashNextMcuMtpBatchCommitFullPc;
    std::atomic_thread_fence(std::memory_order_release);
    const uint32_t epoch = rt->submit_epoch(entry_pc, std::max<uint32_t>(1u, req.gdn_commit_count));
    rt->pending_commit_active = true;
    rt->pending_commit_epoch = epoch;
    rt->pending_commit_is_batch = true;
    return epoch;
}

Status wait_qwen4_flashnext_mcu_mtp_batch_commit(
    void* cache_opaque,
    uint32_t epoch,
    uint32_t timeout_ms) {
    McuFlashNextRuntime* rt = get_qwen4_flashnext_mcu_runtime_from_cache(cache_opaque);
    if (rt == nullptr || !rt->initialized || !rt->pending_commit_active ||
        !rt->pending_commit_is_batch || rt->pending_commit_epoch != epoch) {
        return Status::invalid_state("unexpected flashnext mcu batch MTP commit wait",
                                     __FILE__, __LINE__);
    }
    auto scope = shelf::gpu::ScopedDevice::create(rt->device);
    if (!scope.ok()) return scope.status();
    uint32_t kicks = 0u;
    const Status wst = rt->session.wait_epoch_done(
        epoch, timeout_ms != 0u ? timeout_ms : mcu_flashnext_timeout_ms(), &kicks);
    rt->host_doorbell_kicks += kicks;
    rt->pending_commit_active = false;
    rt->pending_commit_epoch = 0u;
    if (!wst.ok()) {
        (void)rt->release();
        return wst;
    }
    ++rt->epochs;
    ++rt->mtp_batch_commit_epochs;
    return Status::make_ok();
}

Result<uint32_t> submit_qwen4_flashnext_mcu_mtp_commit(
    void* cache_opaque,
    const ::shelf::runtime::ExecutorConfig::McuMtpCommitRequest& req) {
    ::shelf::runtime::ExecutorConfig::McuMtpBatchCommitRequest breq{};
    breq.has_gdn = req.has_gdn;
    breq.gdn_num_v_heads = req.gdn_num_v_heads;
    breq.gdn_head_k = req.gdn_head_k;
    breq.gdn_head_v = req.gdn_head_v;
    breq.gdn_num_states = req.gdn_num_states;
    breq.gdn_max_sequences = req.gdn_max_sequences;
    breq.gdn_conv_base = req.gdn_conv_base;
    breq.gdn_hist_conv_base = req.gdn_hist_conv_base;
    breq.gdn_conv_slot_stride = req.gdn_conv_slot_stride;
    breq.gdn_hist_row_stride = req.gdn_hist_row_stride;
    breq.gdn_recurrent_base = req.gdn_recurrent_base;
    breq.gdn_recurrent_slot_stride = req.gdn_recurrent_slot_stride;
    breq.gdn_recurrent_layer_stride = req.gdn_recurrent_layer_stride;
    breq.gdn_compact_delta = req.gdn_compact_delta;
    breq.gdn_compact_k = req.gdn_compact_k;
    breq.gdn_compact_a = req.gdn_compact_a;
    breq.gdn_compact_delta_layer_stride = req.gdn_compact_delta_layer_stride;
    breq.gdn_compact_k_layer_stride = req.gdn_compact_k_layer_stride;
    breq.gdn_compact_a_layer_stride = req.gdn_compact_a_layer_stride;
    breq.gdn_compact_row_capacity = req.gdn_compact_row_capacity != 0u
        ? req.gdn_compact_row_capacity
        : (static_cast<uint64_t>(req.row_begin) + req.committed);
    breq.qsa_partial_base = req.qsa_partial_base;
    breq.qsa_hist_partial = req.qsa_hist_partial;
    breq.qsa_pool_count_base = req.qsa_pool_count_base;
    breq.qsa_partial_count_base = req.qsa_partial_count_base;
    breq.qsa_hist_counts = req.qsa_hist_counts;
    breq.qsa_partial_slot_stride = req.qsa_partial_slot_stride;
    breq.qsa_partial_layer_stride = req.qsa_partial_layer_stride;
    breq.qsa_hist_partial_state_stride = req.qsa_hist_partial_state_stride;
    breq.qsa_count_slot_stride = req.qsa_count_slot_stride;
    breq.qsa_count_layer_stride = req.qsa_count_layer_stride;
    breq.qsa_hist_count_state_stride = req.qsa_hist_count_state_stride;
    breq.qsa_num_states = req.qsa_num_states;
    breq.qsa_partial_elems = req.qsa_partial_elems;
    breq.ple_base = req.ple_base;
    breq.ple_hist_store = req.ple_hist_store;
    breq.ple_slot_stride = req.ple_slot_stride;
    breq.ple_layer_stride = req.ple_layer_stride;
    breq.ple_hist_state_stride = req.ple_hist_state_stride;
    breq.ple_num_states = req.ple_num_states;
    breq.ple_history_elems = req.ple_history_elems;
    breq.stream = req.stream;
    if (req.partial_accept) {
        breq.rollback_count = 1u;
        breq.rollback_slots[0] = req.slot;
        breq.rollback_gdn_conv_rows[0] = req.gdn_conv_row;
        breq.rollback_qsa_rows[0] = req.qsa_row;
        const uint32_t f_gdn = (req.gdn_conv_base != nullptr && req.gdn_hist_conv_base != nullptr) ? 1u : 0u;
        const uint32_t f_qp = ((req.qsa_partial_base != nullptr && req.qsa_hist_partial != nullptr) ||
                               (req.ple_base != nullptr && req.ple_hist_store != nullptr)) ? 2u : 0u;
        breq.rollback_flags[0] = f_gdn | f_qp;
    }
    if (req.has_gdn && req.committed > 0u) {
        breq.gdn_commit_count = 1u;
        breq.commit_slots[0] = req.slot;
        breq.commit_row_begins[0] = req.row_begin;
        breq.commit_row_counts[0] = req.committed;
    }
    if (req.has_copy_hidden && req.hidden_src != nullptr && req.hidden_dst != nullptr &&
        req.hidden_row_bytes != 0u && req.hidden_rows != 0u) {
        breq.copy_hidden_count = 1u;
        breq.copy_srcs[0] = req.hidden_src;
        breq.copy_dsts[0] = req.hidden_dst;
        breq.copy_bytes[0] = req.hidden_row_bytes * req.hidden_rows;
    }
    auto res = submit_qwen4_flashnext_mcu_mtp_batch_commit(cache_opaque, breq);
    if (res.ok() && res.value() != 0u) {
        McuFlashNextRuntime* rt = get_qwen4_flashnext_mcu_runtime_from_cache(cache_opaque);
        if (rt != nullptr) rt->pending_commit_is_batch = false;
    }
    return res;
}

Status wait_qwen4_flashnext_mcu_mtp_commit(
    void* cache_opaque,
    uint32_t epoch,
    uint32_t timeout_ms) {
    McuFlashNextRuntime* rt = get_qwen4_flashnext_mcu_runtime_from_cache(cache_opaque);
    if (rt == nullptr || !rt->initialized || !rt->pending_commit_active ||
        rt->pending_commit_is_batch || rt->pending_commit_epoch != epoch) {
        return Status::invalid_state("unexpected flashnext mcu single MTP commit wait",
                                     __FILE__, __LINE__);
    }
    auto scope = shelf::gpu::ScopedDevice::create(rt->device);
    if (!scope.ok()) return scope.status();
    uint32_t kicks = 0u;
    const Status wst = rt->session.wait_epoch_done(
        epoch, timeout_ms != 0u ? timeout_ms : mcu_flashnext_timeout_ms(), &kicks);
    rt->host_doorbell_kicks += kicks;
    rt->pending_commit_active = false;
    rt->pending_commit_epoch = 0u;
    if (!wst.ok()) {
        (void)rt->release();
        return wst;
    }
    ++rt->epochs;
    ++rt->mtp_commit_epochs;
    return Status::make_ok();
}

Status release_qwen4_flashnext_mcu_runtime(McuFlashNextRuntime* rt) noexcept {
    if (rt == nullptr) return Status::make_ok();
    return rt->release();
}

Status destroy_qwen4_flashnext_mcu_runtime(McuFlashNextRuntime*& rt) noexcept {
    if (rt == nullptr) return Status::make_ok();
    const Status st = rt->shutdown();
    delete rt;
    rt = nullptr;
    return st;
}

McuFlashNextStats get_qwen4_flashnext_mcu_stats(const McuFlashNextRuntime* rt) noexcept {
    McuFlashNextStats s{};
    if (rt == nullptr) return s;
    s.epochs = rt->epochs;
    s.burst_epochs = rt->burst_epochs;
    s.burst_total_steps = rt->burst_total_steps;
    s.chained_lm_head_epochs = rt->chained_lm_head_epochs;
    s.mtp_commit_epochs = rt->mtp_commit_epochs;
    s.mtp_batch_commit_epochs = rt->mtp_batch_commit_epochs;
    s.resident_starts = rt->resident_starts;
    s.host_doorbell_kicks = rt->host_doorbell_kicks;
    s.decode_grid = rt->active_grid;
    s.verify_grid = rt->active_grid;
    s.shared_wgp = rt->session.shared_wgp();
    s.resident_active = rt->session.fsm().valid();
    return s;
}

Status release_qwen4_flashnext_mcu_opaque(void* cache_opaque) noexcept {
    McuFlashNextRuntime* rt = get_qwen4_flashnext_mcu_runtime_from_cache(cache_opaque);
    return release_qwen4_flashnext_mcu_runtime(rt);
}

}  // namespace shelf::qwen4
