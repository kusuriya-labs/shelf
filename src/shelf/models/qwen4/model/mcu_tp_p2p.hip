#include "mcu_tp_p2p.h"

#include <shelf/core/gpu/scoped_device.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>

namespace shelf::qwen4 {

namespace {

namespace p2p = ::shelf::runtime::gpu_mcu;

float bf16_to_f32_host(uint16_t v) noexcept {
    const uint32_t u = static_cast<uint32_t>(v) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_bf16_host(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return 0x7FC0u;
        return static_cast<uint16_t>(u >> 16u);
    }
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

struct RankOverlapBuffers {
    int device = -1;
    void* partial_init = nullptr;
    void* partial_buf = nullptr;
    void* reduced_buf = nullptr;
    void* local_branch_buf = nullptr;
    void* combined_out = nullptr;
    uint64_t* ticks = nullptr;

    Status allocate(int dev, std::size_t bytes) {
        device = dev;
        auto scope = shelf::gpu::ScopedDevice::create(dev);
        if (!scope.ok()) return scope.status();
        auto alloc = [&](void*& ptr, std::size_t sz) -> Status {
            const hipError_t err = hipMalloc(&ptr, sz);
            if (err != hipSuccess) {
                return Status::hip_error("hipMalloc(mcu_tp_p2p)", hipGetErrorString(err),
                                         __FILE__, __LINE__);
            }
            return Status::make_ok();
        };
        Status st = alloc(partial_init, bytes);
        if (st.ok()) st = alloc(partial_buf, bytes);
        if (st.ok()) st = alloc(reduced_buf, bytes);
        if (st.ok()) st = alloc(local_branch_buf, bytes);
        if (st.ok()) st = alloc(combined_out, bytes);
        if (st.ok()) {
            void* tp = nullptr;
            st = alloc(tp, 3u * sizeof(uint64_t));
            ticks = static_cast<uint64_t*>(tp);
        }
        if (!st.ok()) {
            (void)release();
        }
        return st;
    }

    Status release() noexcept {
        Status first_err = Status::make_ok();
        if (device < 0) return first_err;
        auto scope = shelf::gpu::ScopedDevice::create(device);
        auto free_one = [&](void*& ptr) {
            if (ptr != nullptr) {
                const hipError_t err = hipFree(ptr);
                if (err != hipSuccess && first_err.ok()) {
                    first_err = Status::hip_error("hipFree(mcu_tp_p2p)",
                                                  hipGetErrorString(err), __FILE__, __LINE__);
                }
                ptr = nullptr;
            }
        };
        if (scope.ok()) {
            free_one(partial_init);
            free_one(partial_buf);
            free_one(reduced_buf);
            free_one(local_branch_buf);
            free_one(combined_out);
            void* tp = ticks;
            free_one(tp);
            ticks = nullptr;
        } else if (first_err.ok()) {
            first_err = scope.status();
        }
        device = -1;
        return first_err;
    }

    ~RankOverlapBuffers() noexcept { (void)release(); }
};

}

bool mcu_tp_p2p_enabled() noexcept {
    return p2p::mcu_p2p_tp2_opt_in_enabled();
}

Result<McuTpP2pChainMetrics> run_qwen4_tp2_mcu_overlap_chain(
    const std::vector<int>& devices,
    const McuTpP2pChainConfig& config) {
    if (devices.size() != 2u) {
        return Status::invalid_argument("run_qwen4_tp2_mcu_overlap_chain requires 2 devices",
                                        __FILE__, __LINE__);
    }
    if (config.rows == 0u || config.rows > p2p::kMcuP2pMaxRows ||
        config.hidden == 0u || config.hidden > kQwen4Tp2Hidden || (config.hidden & 7u) != 0u ||
        config.rounds == 0u || config.rounds >= p2p::kMcuP2pGenWrapHalf32 ||
        config.worker_blocks == 0u || config.timeout_poll_limit == 0u ||
        config.dtype != p2p::McuP2pDType::BF16) {
        return Status::invalid_argument("invalid Qwen4 TP=2 MCU chain config",
                                        __FILE__, __LINE__);
    }
    const uint32_t elements = config.rows * config.hidden;
    const std::size_t payload_bytes = static_cast<std::size_t>(elements) * sizeof(uint16_t);

    RankOverlapBuffers bufs[2];
    auto ring_res = p2p::GpuMcuP2pRing::create(devices);
    if (!ring_res.ok()) return ring_res.status();
    p2p::GpuMcuP2pRing ring = ring_res.release();

    Status st = Status::make_ok();
    for (uint32_t r = 0u; r < 2u; ++r) {
        st = bufs[r].allocate(devices[r], payload_bytes);
        if (!st.ok()) return st;
    }

    std::vector<uint16_t> h_init[2];
    for (uint32_t r = 0u; r < 2u; ++r) {
        h_init[r].resize(elements);
        for (uint32_t i = 0u; i < elements; ++i) {
            const float sign = (r == 0u) ? 1.0f : -0.5f;
            const float val = sign * (0.25f + static_cast<float>((i * 17u + r * 31u) % 29u) * 0.03125f);
            h_init[r][i] = f32_to_bf16_host(val);
        }
        auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
        if (!scope.ok()) return scope.status();
        const hipError_t err = hipMemcpy(
            bufs[r].partial_init, h_init[r].data(), payload_bytes, hipMemcpyHostToDevice);
        if (err != hipSuccess) {
            return Status::hip_error("hipMemcpy(partial_init)", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
    }

    McuTpP2pChainMetrics metrics{};
    for (uint32_t r = 0u; r < 2u; ++r) {
        const p2p::McuP2pPlanSpec spec = ring.build_plan_spec(
            r,
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(bufs[r].local_branch_buf)),
            static_cast<uint64_t>(payload_bytes),
            static_cast<uint64_t>(config.rounds),
            config.overlap_enabled,
            config.timeout_poll_limit,
            32u);
        st = p2p::validate_mcu_p2p_plan_spec(spec);
        if (!st.ok()) return st;
        if (r == 0u) {
            metrics.plan_json_rank0 = p2p::mcu_p2p_plan_spec_to_json(spec);
        } else {
            metrics.plan_json_rank1 = p2p::mcu_p2p_plan_spec_to_json(spec);
        }
    }

    for (uint32_t r = 0u; r < 2u; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
        if (!scope.ok()) return scope.status();
        const p2p::McuP2pAllReduceArgs daemon_args = ring.make_allreduce_args(
            r,
            bufs[r].partial_buf,
            bufs[r].reduced_buf,
            elements,
            p2p::McuP2pDType::BF16,
            config.rounds,
            0u,
            config.timeout_poll_limit,
            32u,
            0ull);
        st = p2p::launch_mcu_p2p_persistent_daemon(
            daemon_args, ring.partition(r).control_stream());
        if (!st.ok()) return st;
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t r = 0u; r < 2u; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
        if (!scope.ok()) return scope.status();
        p2p::McuP2pOverlapWorkerArgs wargs{};
        wargs.self_rank = r;
        wargs.element_count = elements;
        wargs.num_rounds = config.rounds;
        wargs.start_epoch32 = 0u;
        wargs.dtype = static_cast<uint32_t>(p2p::McuP2pDType::BF16);
        wargs.branch_iters = config.branch_iters;
        wargs.timeout_poll_limit = config.timeout_poll_limit;
        wargs.overlap_enabled = config.overlap_enabled ? 1u : 0u;
        wargs.partial_init = bufs[r].partial_init;
        wargs.partial_buf = bufs[r].partial_buf;
        wargs.reduced_buf = bufs[r].reduced_buf;
        wargs.local_branch_buf = bufs[r].local_branch_buf;
        wargs.combined_out = bufs[r].combined_out;
        wargs.my_ctrl = ring.ctrl(r);
        wargs.worker_branch_ticks_out = bufs[r].ticks + 0;
        wargs.worker_wait_ticks_out = bufs[r].ticks + 1;
        wargs.worker_total_ticks_out = bufs[r].ticks + 2;
        const uint32_t max_worker_blocks =
            ring.partition(r).worker_wgp_count() * 2u;
        const uint32_t blocks = std::min(config.worker_blocks, max_worker_blocks);
        st = p2p::launch_mcu_p2p_overlap_worker(
            wargs, blocks, ring.partition(r).worker_stream());
        if (!st.ok()) return st;
    }

    for (uint32_t r = 0u; r < 2u; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
        if (!scope.ok()) return scope.status();
        hipError_t err = hipStreamSynchronize(ring.partition(r).worker_stream());
        if (err != hipSuccess) {
            return Status::hip_error("hipStreamSynchronize(worker)", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        err = hipStreamSynchronize(ring.partition(r).control_stream());
        if (err != hipSuccess) {
            return Status::hip_error("hipStreamSynchronize(control)", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    metrics.wall_us =
        std::chrono::duration<double, std::micro>(t1 - t0).count();
    metrics.per_round_us = metrics.wall_us / static_cast<double>(config.rounds);

    std::vector<uint16_t> h_out[2];
    for (uint32_t r = 0u; r < 2u; ++r) {
        auto ctrl_res = ring.read_control(r);
        if (!ctrl_res.ok()) return ctrl_res.status();
        const p2p::McuP2pRankControl ctrl = ctrl_res.value();
        if (ctrl.status != static_cast<uint32_t>(p2p::McuP2pStatus::Ok) ||
            ctrl.abort_flag != 0u || ctrl.rounds_completed != config.rounds) {
            return Status::invalid_state("MCU P2P overlap chain incomplete or aborted",
                                         __FILE__, __LINE__);
        }
        metrics.mcu_comm_ticks[r] = ctrl.total_comm_ticks;
        metrics.mcu_wait_ticks[r] = ctrl.total_wait_ticks;
        metrics.rounds_completed[r] = ctrl.rounds_completed;

        auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
        if (!scope.ok()) return scope.status();
        uint64_t h_ticks[3]{};
        hipError_t err = hipMemcpy(
            h_ticks, bufs[r].ticks, sizeof(h_ticks), hipMemcpyDeviceToHost);
        if (err != hipSuccess) {
            return Status::hip_error("hipMemcpy(ticks)", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        metrics.worker_branch_ticks[r] = h_ticks[0];
        metrics.worker_wait_ticks[r] = h_ticks[1];
        metrics.worker_total_ticks[r] = h_ticks[2];

        h_out[r].resize(elements);
        err = hipMemcpy(h_out[r].data(), bufs[r].combined_out, payload_bytes,
                        hipMemcpyDeviceToHost);
        if (err != hipSuccess) {
            return Status::hip_error("hipMemcpy(combined_out)", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
    }

    const float last_bias = static_cast<float>((config.rounds - 1u) & 7u) * 0.0625f;
    float max_ref_diff = 0.0f;
    float max_peer_diff = 0.0f;
    for (uint32_t i = 0u; i < elements; ++i) {
        const float p0 = bf16_to_f32_host(f32_to_bf16_host(bf16_to_f32_host(h_init[0][i]) + last_bias));
        const float p1 = bf16_to_f32_host(f32_to_bf16_host(bf16_to_f32_host(h_init[1][i]) + last_bias));
        const float red = bf16_to_f32_host(f32_to_bf16_host(p0 + p1));

        float x0 = bf16_to_f32_host(h_init[0][i]) * 0.5f + last_bias;
        float y0 = x0;
        for (uint32_t it = 0u; it < config.branch_iters; ++it) {
            const float g = y0 / (1.0f + std::exp(-y0));
            y0 = std::fma(g, 0.03125f, x0 * 0.96875f);
        }
        const float ref0 = bf16_to_f32_host(f32_to_bf16_host(red + bf16_to_f32_host(f32_to_bf16_host(y0))));
        const float got0 = bf16_to_f32_host(h_out[0][i]);
        max_ref_diff = std::max(max_ref_diff, std::fabs(got0 - ref0));

        float x1 = bf16_to_f32_host(h_init[1][i]) * 0.5f + last_bias;
        float y1 = x1;
        for (uint32_t it = 0u; it < config.branch_iters; ++it) {
            const float g = y1 / (1.0f + std::exp(-y1));
            y1 = std::fma(g, 0.03125f, x1 * 0.96875f);
        }
        const float ref1 = bf16_to_f32_host(f32_to_bf16_host(red + bf16_to_f32_host(f32_to_bf16_host(y1))));
        const float got1 = bf16_to_f32_host(h_out[1][i]);
        if (!std::isfinite(got0) || !std::isfinite(got1)) {
            return Status::invalid_state("non-finite P2P output", __FILE__, __LINE__);
        }
        max_peer_diff = std::max(max_peer_diff, std::fabs(got1 - ref1));
    }
    metrics.max_abs_diff_rank0_vs_ref = max_ref_diff;
    metrics.max_abs_diff_rank1_vs_ref = max_peer_diff;

    st = ring.shutdown();
    for (auto& buf : bufs) {
        const Status released = buf.release();
        if (st.ok()) st = released;
    }
    if (!st.ok()) return st;
    return metrics;
}

}
