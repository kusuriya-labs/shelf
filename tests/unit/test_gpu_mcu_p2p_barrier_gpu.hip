#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/gpu/scoped_device.h>
#include <shelf/components/gpu_mcu/p2p/p2p_allreduce_mcu.h>
#include <shelf/runtime/tp/tp_transports.h>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace p2p = shelf::runtime::gpu_mcu;
namespace rt = shelf::runtime;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

float bf16_to_f32(uint16_t v) noexcept {
    const uint32_t u = static_cast<uint32_t>(v) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return 0x7FC0u;
        return static_cast<uint16_t>(u >> 16u);
    }
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

float fp16_to_f32(uint16_t v) noexcept {
    __half h;
    std::memcpy(&h, &v, sizeof(h));
    return __half2float(h);
}

uint16_t f32_to_fp16(float f) noexcept {
    const __half h = __float2half(f);
    uint16_t out = 0u;
    std::memcpy(&out, &h, sizeof(out));
    return out;
}

void test_plan_spec_validation() {
    p2p::McuP2pPlanSpec valid{};
    valid.tp_ranks = 2u;
    valid.epoch_bits = 32u;
    valid.barrier_epochs = 1000u;
    valid.p2p_buffer_slots = 2u;
    valid.overlap_enabled = true;
    valid.local_branch_buf_base = 0x100000ull;
    valid.local_branch_buf_bytes = 65536ull;
    valid.p2p_comm_buf_base = 0x200000ull;
    valid.p2p_comm_buf_bytes = 65536ull;
    valid.timeout_poll_limit = 1000000u;
    valid.rank_ids[0] = 0u;
    valid.rank_ids[1] = 1u;
    check(p2p::validate_mcu_p2p_plan_spec(valid).ok(), "valid TP=2 plan spec passes");

    auto bad_ranks = valid;
    bad_ranks.tp_ranks = 3u;
    bad_ranks.rank_ids[2] = 2u;
    check(!p2p::validate_mcu_p2p_plan_spec(bad_ranks).ok(), "tp_ranks=3 rejected");

    auto bad_overlap = valid;
    bad_overlap.p2p_comm_buf_base = valid.local_branch_buf_base + 32768ull;
    check(!p2p::validate_mcu_p2p_plan_spec(bad_overlap).ok(), "overlapping buffers rejected");

    auto bad_slots = valid;
    bad_slots.p2p_buffer_slots = 1u;
    check(!p2p::validate_mcu_p2p_plan_spec(bad_slots).ok(), "slots=1 with overlap rejected");

    auto bad_timeout = valid;
    bad_timeout.timeout_poll_limit = 0u;
    check(!p2p::validate_mcu_p2p_plan_spec(bad_timeout).ok(), "timeout=0 rejected");

    auto bad_dup = valid;
    bad_dup.rank_ids[1] = 0u;
    check(!p2p::validate_mcu_p2p_plan_spec(bad_dup).ok(), "duplicate rank_id rejected");

    check(!p2p::mcu_p2p_gen_reached32(0xFFFFFFFFu, 0u), "u32 wrap stale not reached");
    check(p2p::mcu_p2p_gen_reached32(0u, 0xFFFFFFFFu), "u32 wrap current reached");
    check(!p2p::mcu_p2p_gen_reached64(0xFFFFFFFFFFFFFFFFull, 0ull), "u64 wrap stale not reached");
    check(p2p::mcu_p2p_gen_reached64(0ull, 0xFFFFFFFFFFFFFFFFull), "u64 wrap current reached");
}

void run_burst_case(
    p2p::GpuMcuP2pRing& ring,
    const std::vector<int>& devices,
    uint32_t rows,
    uint32_t rounds,
    p2p::McuP2pDType dtype,
    uint32_t epoch_bits,
    uint32_t start_epoch32,
    uint64_t start_epoch64,
    bool iterative_inplace,
    const std::string& label) {
    const uint32_t elements = rows * p2p::kMcuP2pHidden;
    const std::size_t elem_bytes =
        (dtype == p2p::McuP2pDType::F32) ? sizeof(float) : sizeof(uint16_t);
    const std::size_t bytes = static_cast<std::size_t>(elements) * elem_bytes;

    check(ring.reset_controls(start_epoch32, start_epoch64).ok(), label + " reset_controls");

    void* d_src[2] = {nullptr, nullptr};
    void* d_dst[2] = {nullptr, nullptr};
    std::vector<uint16_t> h_src16[2];
    std::vector<float> h_src32[2];

    for (uint32_t r = 0u; r < 2u; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
        check(scope.ok(), label + " set device");
        check(hipMalloc(&d_src[r], bytes) == hipSuccess, label + " malloc src");
        check(hipMalloc(&d_dst[r], bytes) == hipSuccess, label + " malloc dst");
        if (dtype == p2p::McuP2pDType::F32) {
            h_src32[r].resize(elements);
            for (uint32_t i = 0u; i < elements; ++i) {
                h_src32[r][i] = iterative_inplace
                    ? (r == 0u ? 1.0f : 1.0f)
                    : ((r == 0u ? 0.5f : -0.25f) + static_cast<float>(i % 17u) * 0.0625f);
            }
            check(hipMemcpy(d_src[r], h_src32[r].data(), bytes, hipMemcpyHostToDevice) == hipSuccess,
                  label + " copy src f32");
        } else {
            h_src16[r].resize(elements);
            for (uint32_t i = 0u; i < elements; ++i) {
                const float val = iterative_inplace
                    ? 1.0f
                    : ((r == 0u ? 0.5f : -0.25f) + static_cast<float>((i + r * 5u) % 19u) * 0.0625f);
                h_src16[r][i] = (dtype == p2p::McuP2pDType::FP16)
                    ? f32_to_fp16(val)
                    : f32_to_bf16(val);
            }
            check(hipMemcpy(d_src[r], h_src16[r].data(), bytes, hipMemcpyHostToDevice) == hipSuccess,
                  label + " copy src 16");
        }
    }

    for (uint32_t r = 0u; r < 2u; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
        p2p::McuP2pAllReduceArgs args = ring.make_allreduce_args(
            r, d_src[r], d_dst[r], elements, dtype, rounds,
            start_epoch32, p2p::kMcuP2pDefaultTimeoutPolls, epoch_bits, start_epoch64);
        args.iterative_inplace = iterative_inplace ? 1u : 0u;
        check(p2p::launch_mcu_p2p_allreduce_burst(args, ring.partition(r).control_stream()).ok(),
              label + " launch rank " + std::to_string(r));
    }

    for (uint32_t r = 0u; r < 2u; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
        check(hipStreamSynchronize(ring.partition(r).control_stream()) == hipSuccess,
              label + " sync rank " + std::to_string(r));
        auto ctrl = ring.read_control(r);
        check(ctrl.ok(), label + " read ctrl");
        if (ctrl.ok()) {
            check(ctrl.value().status == static_cast<uint32_t>(p2p::McuP2pStatus::Ok),
                  label + " status Ok rank " + std::to_string(r));
            check(ctrl.value().rounds_completed == rounds,
                  label + " rounds_completed rank " + std::to_string(r));
            const uint32_t expected_ep32 = start_epoch32 + rounds;
            const uint64_t expected_ep64 = start_epoch64 + static_cast<uint64_t>(rounds);
            check(ctrl.value().last_epoch32 == expected_ep32,
                  label + " last_epoch32 rank " + std::to_string(r));
            check(ctrl.value().last_epoch64 == expected_ep64,
                  label + " last_epoch64 rank " + std::to_string(r));
        }
    }

    float max_ref = 0.0f;
    float max_peer = 0.0f;
    if (dtype == p2p::McuP2pDType::F32) {
        std::vector<float> h_dst[2];
        for (uint32_t r = 0u; r < 2u; ++r) {
            h_dst[r].resize(elements);
            auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
            check(hipMemcpy(h_dst[r].data(), d_dst[r], bytes, hipMemcpyDeviceToHost) == hipSuccess,
                  label + " copy dst f32");
        }
        const float expected_iter = std::ldexp(1.0f, static_cast<int>(rounds));
        for (uint32_t i = 0u; i < elements; ++i) {
            const float ref = iterative_inplace ? expected_iter : (h_src32[0][i] + h_src32[1][i]);
            if (!std::isfinite(h_dst[0][i]) || !std::isfinite(h_dst[1][i])) {
                check(false, label + " non-finite F32 result");
                break;
            }
            max_ref = std::max(max_ref, std::fabs(h_dst[0][i] - ref));
            max_peer = std::max(max_peer, std::fabs(h_dst[0][i] - h_dst[1][i]));
        }
    } else {
        std::vector<uint16_t> h_dst[2];
        for (uint32_t r = 0u; r < 2u; ++r) {
            h_dst[r].resize(elements);
            auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
            check(hipMemcpy(h_dst[r].data(), d_dst[r], bytes, hipMemcpyDeviceToHost) == hipSuccess,
                  label + " copy dst 16");
        }
        const float expected_iter = std::ldexp(1.0f, static_cast<int>(rounds));
        for (uint32_t i = 0u; i < elements; ++i) {
            const float a = (dtype == p2p::McuP2pDType::FP16) ? fp16_to_f32(h_src16[0][i])
                                                              : bf16_to_f32(h_src16[0][i]);
            const float b = (dtype == p2p::McuP2pDType::FP16) ? fp16_to_f32(h_src16[1][i])
                                                              : bf16_to_f32(h_src16[1][i]);
            const float ref = iterative_inplace
                ? expected_iter
                : ((dtype == p2p::McuP2pDType::FP16)
                       ? fp16_to_f32(f32_to_fp16(a + b))
                       : bf16_to_f32(f32_to_bf16(a + b)));
            const float d0 = (dtype == p2p::McuP2pDType::FP16) ? fp16_to_f32(h_dst[0][i])
                                                               : bf16_to_f32(h_dst[0][i]);
            const float d1 = (dtype == p2p::McuP2pDType::FP16) ? fp16_to_f32(h_dst[1][i])
                                                               : bf16_to_f32(h_dst[1][i]);
            if (!std::isfinite(d0) || !std::isfinite(d1)) {
                check(false, label + " non-finite 16-bit result");
                break;
            }
            max_ref = std::max(max_ref, std::fabs(d0 - ref));
            max_peer = std::max(max_peer, std::fabs(d0 - d1));
        }
    }
    check(max_ref == 0.0f, label + " max_ref_diff=" + std::to_string(max_ref));
    check(max_peer == 0.0f, label + " max_peer_diff=" + std::to_string(max_peer));

    for (uint32_t r = 0u; r < 2u; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
        if (d_src[r] != nullptr) shelf::gpu::discard_cleanup_result(hipFree(d_src[r]));
        if (d_dst[r] != nullptr) shelf::gpu::discard_cleanup_result(hipFree(d_dst[r]));
    }
}

void test_abort_convergence(p2p::GpuMcuP2pRing& ring, const std::vector<int>& devices) {
    const uint32_t elements = p2p::kMcuP2pHidden;
    const std::size_t bytes = elements * sizeof(uint16_t);
    check(ring.reset_controls(0u, 0ull).ok(), "abort test reset_controls");

    void* d_src[2] = {nullptr, nullptr};
    void* d_dst[2] = {nullptr, nullptr};
    for (uint32_t r = 0u; r < 2u; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
        check(hipMalloc(&d_src[r], bytes) == hipSuccess, "abort malloc src");
        check(hipMalloc(&d_dst[r], bytes) == hipSuccess, "abort malloc dst");
        check(hipMemset(d_src[r], 0, bytes) == hipSuccess, "abort memset src");
        check(hipMemset(d_dst[r], 0, bytes) == hipSuccess, "abort memset dst");
    }

    auto good = ring.make_allreduce_args(
        0u, d_src[0], d_dst[0], elements, p2p::McuP2pDType::BF16, 1u);
    const auto reject = [&](const p2p::McuP2pAllReduceArgs& a) {
        check(!p2p::launch_mcu_p2p_allreduce_burst(a, nullptr).ok() &&
              !p2p::launch_mcu_p2p_persistent_daemon(a, nullptr).ok(), "reject malformed collective");
    };
    auto bad = good;
    bad.dtype = 3u;
    reject(bad);
    bad = good;
    bad.element_count = UINT32_MAX;
    reject(bad);
    bad = good;
    bad.peer_ctrl[1] = nullptr;
    reject(bad);
    bad = good;
    bad.epoch_bits = 16u;
    reject(bad);
    bad = good;
    bad.num_rounds = p2p::kMcuP2pGenWrapHalf32;
    reject(bad);
    bad = good;
    bad.buffer_slots = 1u;
    reject(bad);
    check(!p2p::GpuMcuP2pRing::create(devices, SIZE_MAX).ok(), "reject stride overflow");
    check(!p2p::GpuMcuP2pRing::create(devices, 64u, 3u).ok(), "reject wrap slot collision");
    check(!p2p::GpuMcuP2pRing::create({0, 0}).ok(), "reject duplicate device");

    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t r = 0u; r < 2u; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
        p2p::McuP2pAllReduceArgs args = ring.make_allreduce_args(
            r, d_src[r], d_dst[r], elements, p2p::McuP2pDType::BF16,
            80u, 0u, r == 1u ? 4096u : 20000000u, 32u, 0ull);
        if (r == 0u) {
            args.skip_peer_send_rank = 0u;
        }
        check(p2p::launch_mcu_p2p_allreduce_burst(args, ring.partition(r).control_stream()).ok(),
              "abort burst launch rank " + std::to_string(r));
    }
    for (uint32_t r = 0u; r < 2u; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
        check(hipStreamSynchronize(ring.partition(r).control_stream()) == hipSuccess,
              "abort burst sync rank " + std::to_string(r));
    }
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    check(elapsed_ms < 2000.0, "abort converged rapidly: " + std::to_string(elapsed_ms) + " ms");

    auto c0 = ring.read_control(0u);
    auto c1 = ring.read_control(1u);
    check(c0.ok() && c1.ok(), "abort read controls");
    if (c0.ok() && c1.ok()) {
        check(c1.value().abort_flag == 1u, "rank1 timeout set abort_flag");
        check(c1.value().phase == static_cast<uint32_t>(p2p::McuP2pRankPhase::Aborted),
              "rank1 phase Aborted");
        check(c1.value().status == static_cast<uint32_t>(p2p::McuP2pStatus::Timeout),
              "rank1 status Timeout");
        check(c0.value().abort_flag == 1u, "rank0 observed propagated abort_flag");
        check(c0.value().phase == static_cast<uint32_t>(p2p::McuP2pRankPhase::Aborted),
              "rank0 phase Aborted");
        check(c1.value().rounds_completed == 0u && c0.value().rounds_completed == 0u,
              "no reduction before all signals (r0=" + std::to_string(c0.value().rounds_completed) +
                  ", r1=" + std::to_string(c1.value().rounds_completed) + ")");
    }

    check(ring.reset_controls().ok(), "worker timeout reset");
    {
        auto scope = shelf::gpu::ScopedDevice::create(devices[0]);
        p2p::McuP2pOverlapWorkerArgs worker{};
        worker.partial_init = d_src[0];
        worker.partial_buf = d_dst[0];
        worker.reduced_buf = d_src[0];
        worker.combined_out = d_dst[0];
        worker.local_branch_buf = d_dst[0];
        worker.my_ctrl = ring.ctrl(0u);
        worker.overlap_enabled = 0u;
        worker.timeout_poll_limit = 4096u;
        auto stream = ring.partition(0u).worker_stream();
        check(!p2p::launch_mcu_p2p_overlap_worker(worker, 1024u, stream).ok(), "reject excess blocks");
        check(p2p::launch_mcu_p2p_overlap_worker(worker, 62u, stream).ok(), "worker without daemon");
        check(hipStreamSynchronize(stream) == hipSuccess, "worker timeout converged");
        auto ctrl = ring.read_control(0u);
        check(ctrl.ok() && ctrl.value().abort_flag == 1u, "worker timeout sets abort");
    }

    check(ring.reset_controls(0u, 0ull).ok(), "daemon abort reset_controls");
    for (uint32_t r = 0u; r < 2u; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
        p2p::McuP2pAllReduceArgs args = ring.make_allreduce_args(
            r, d_src[r], d_dst[r], elements, p2p::McuP2pDType::BF16,
            0u, 0u, 50000000u, 32u, 0ull);
        check(p2p::launch_mcu_p2p_persistent_daemon(args, ring.partition(r).control_stream()).ok(),
              "daemon abort launch rank " + std::to_string(r));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    check(ring.trigger_host_abort(0u).ok(), "trigger_host_abort(0)");
    for (uint32_t r = 0u; r < 2u; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
        check(hipStreamSynchronize(ring.partition(r).worker_stream()) == hipSuccess,
              "daemon abort worker sync");
        check(hipStreamSynchronize(ring.partition(r).control_stream()) == hipSuccess,
              "daemon abort control sync");
    }
    auto d0 = ring.read_control(0u);
    auto d1 = ring.read_control(1u);
    check(d0.ok() && d1.ok(), "daemon abort read controls");
    if (d0.ok() && d1.ok()) {
        check(d0.value().abort_flag == 1u && d1.value().abort_flag == 1u,
              "daemon abort propagated to both ranks");
        check(d0.value().phase == static_cast<uint32_t>(p2p::McuP2pRankPhase::Aborted) &&
                  d1.value().phase == static_cast<uint32_t>(p2p::McuP2pRankPhase::Aborted),
              "daemon both ranks Aborted");
    }

    for (uint32_t r = 0u; r < 2u; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
        if (d_src[r] != nullptr) shelf::gpu::discard_cleanup_result(hipFree(d_src[r]));
        if (d_dst[r] != nullptr) shelf::gpu::discard_cleanup_result(hipFree(d_dst[r]));
    }
}

struct OverlapStats {
    double wall_us = 0.0;
    uint64_t branch_ticks = 0ull;
    uint64_t wait_ticks = 0ull;
    uint64_t comm_ticks = 0ull;
    std::string plan_json;
};

OverlapStats run_overlap_case(
    p2p::GpuMcuP2pRing& ring,
    const std::vector<int>& devices,
    uint32_t rows,
    uint32_t rounds,
    uint32_t branch_iters,
    bool overlap_enabled,
    const std::string& label) {
    OverlapStats stats{};
    const uint32_t elements = rows * p2p::kMcuP2pHidden;
    const std::size_t bytes = elements * sizeof(uint16_t);
    check(ring.reset_controls(0u, 0ull).ok(), label + " reset");

    void* d_init[2]{};
    void* d_part[2]{};
    void* d_red[2]{};
    void* d_branch[2]{};
    void* d_comb[2]{};
    uint64_t* d_ticks[2]{};
    std::vector<uint16_t> h_init[2];

    for (uint32_t r = 0u; r < 2u; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
        check(hipMalloc(&d_init[r], bytes) == hipSuccess, label + " malloc init");
        check(hipMalloc(&d_part[r], bytes) == hipSuccess, label + " malloc part");
        check(hipMalloc(&d_red[r], bytes) == hipSuccess, label + " malloc red");
        check(hipMalloc(&d_branch[r], bytes) == hipSuccess, label + " malloc branch");
        check(hipMalloc(&d_comb[r], bytes) == hipSuccess, label + " malloc comb");
        check(hipMalloc(reinterpret_cast<void**>(&d_ticks[r]), 3u * sizeof(uint64_t)) == hipSuccess,
              label + " malloc ticks");
        h_init[r].resize(elements);
        for (uint32_t i = 0u; i < elements; ++i) {
            const float v = (r == 0u ? 0.5f : -0.25f) + static_cast<float>((i + r * 3u) % 13u) * 0.0625f;
            h_init[r][i] = f32_to_bf16(v);
        }
        check(hipMemcpy(d_init[r], h_init[r].data(), bytes, hipMemcpyHostToDevice) == hipSuccess,
              label + " copy init");
        const p2p::McuP2pPlanSpec spec = ring.build_plan_spec(
            r,
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_branch[r])),
            static_cast<uint64_t>(bytes),
            static_cast<uint64_t>(rounds),
            overlap_enabled,
            p2p::kMcuP2pDefaultTimeoutPolls,
            32u);
        check(p2p::validate_mcu_p2p_plan_spec(spec).ok(),
              label + " plan spec valid rank " + std::to_string(r));
        if (r == 0u) stats.plan_json = p2p::mcu_p2p_plan_spec_to_json(spec);
    }

    for (uint32_t r = 0u; r < 2u; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
        const p2p::McuP2pAllReduceArgs dargs = ring.make_allreduce_args(
            r, d_part[r], d_red[r], elements, p2p::McuP2pDType::BF16,
            rounds, 0u, p2p::kMcuP2pDefaultTimeoutPolls, 32u, 0ull);
        check(p2p::launch_mcu_p2p_persistent_daemon(dargs, ring.partition(r).control_stream()).ok(),
              label + " daemon launch");
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t r = 0u; r < 2u; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
        p2p::McuP2pOverlapWorkerArgs wargs{};
        wargs.self_rank = r;
        wargs.element_count = elements;
        wargs.num_rounds = rounds;
        wargs.start_epoch32 = 0u;
        wargs.dtype = static_cast<uint32_t>(p2p::McuP2pDType::BF16);
        wargs.branch_iters = branch_iters;
        wargs.timeout_poll_limit = p2p::kMcuP2pDefaultTimeoutPolls;
        wargs.overlap_enabled = overlap_enabled ? 1u : 0u;
        wargs.partial_init = d_init[r];
        wargs.partial_buf = d_part[r];
        wargs.reduced_buf = d_red[r];
        wargs.local_branch_buf = d_branch[r];
        wargs.combined_out = d_comb[r];
        wargs.my_ctrl = ring.ctrl(r);
        wargs.worker_branch_ticks_out = d_ticks[r] + 0;
        wargs.worker_wait_ticks_out = d_ticks[r] + 1;
        wargs.worker_total_ticks_out = d_ticks[r] + 2;
        const uint32_t blocks = std::min<uint32_t>(62u, ring.partition(r).worker_wgp_count() * 2u);
        check(p2p::launch_mcu_p2p_overlap_worker(wargs, blocks, ring.partition(r).worker_stream()).ok(),
              label + " worker launch");
    }
    for (uint32_t r = 0u; r < 2u; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
        check(hipStreamSynchronize(ring.partition(r).worker_stream()) == hipSuccess,
              label + " sync worker");
        check(hipStreamSynchronize(ring.partition(r).control_stream()) == hipSuccess,
              label + " sync control");
    }
    stats.wall_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();

    std::vector<uint16_t> h_comb[2];
    for (uint32_t r = 0u; r < 2u; ++r) {
        auto ctrl = ring.read_control(r);
        check(ctrl.ok() && ctrl.value().status == static_cast<uint32_t>(p2p::McuP2pStatus::Ok) &&
                  ctrl.value().rounds_completed == rounds,
              label + " ctrl ok rank " + std::to_string(r));
        auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
        uint64_t ht[3]{};
        check(hipMemcpy(ht, d_ticks[r], sizeof(ht), hipMemcpyDeviceToHost) == hipSuccess,
              label + " copy ticks");
        if (r == 0u) {
            stats.branch_ticks = ht[0];
            stats.wait_ticks = ht[1];
            stats.comm_ticks = ctrl.ok() ? ctrl.value().total_comm_ticks : 0ull;
        }
        h_comb[r].resize(elements);
        check(hipMemcpy(h_comb[r].data(), d_comb[r], bytes, hipMemcpyDeviceToHost) == hipSuccess,
              label + " copy comb");
    }

    const float last_bias = static_cast<float>((rounds - 1u) & 7u) * 0.0625f;
    float max_diff = 0.0f;
    for (uint32_t i = 0u; i < elements; ++i) {
        const float p0 = bf16_to_f32(f32_to_bf16(bf16_to_f32(h_init[0][i]) + last_bias));
        const float p1 = bf16_to_f32(f32_to_bf16(bf16_to_f32(h_init[1][i]) + last_bias));
        const float red = bf16_to_f32(f32_to_bf16(p0 + p1));
        float x0 = bf16_to_f32(h_init[0][i]) * 0.5f + last_bias;
        float y0 = x0;
        for (uint32_t it = 0u; it < branch_iters; ++it) {
            const float g = y0 / (1.0f + std::exp(-y0));
            y0 = std::fma(g, 0.03125f, x0 * 0.96875f);
        }
        const float ref0 = bf16_to_f32(f32_to_bf16(red + bf16_to_f32(f32_to_bf16(y0))));
        const float got = bf16_to_f32(h_comb[0][i]);
        if (!std::isfinite(got)) {
            check(false, label + " non-finite overlap result");
            break;
        }
        max_diff = std::max(max_diff, std::fabs(got - ref0));
    }
    check(max_diff == 0.0f, label + " max_diff=" + std::to_string(max_diff));

    for (uint32_t r = 0u; r < 2u; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
        shelf::gpu::discard_cleanup_result(hipFree(d_init[r]));
        shelf::gpu::discard_cleanup_result(hipFree(d_part[r]));
        shelf::gpu::discard_cleanup_result(hipFree(d_red[r]));
        shelf::gpu::discard_cleanup_result(hipFree(d_branch[r]));
        shelf::gpu::discard_cleanup_result(hipFree(d_comb[r]));
        shelf::gpu::discard_cleanup_result(hipFree(d_ticks[r]));
    }
    return stats;
}

void run_benchmarks(p2p::GpuMcuP2pRing& ring, const std::vector<int>& devices) {
    constexpr uint32_t kRounds = 80u;
    constexpr uint32_t kBenchRepeats = 20u;
    std::printf("\n=== 80-Round AllReduce Benchmark (2x R9700) ===\n");

    auto transport_res = rt::create_tp_transport(devices);
    check(transport_res.ok(), "create_tp_transport for bench");
    auto transport = transport_res.release().transport;
    check(transport->verify().ok(), "transport verify");
    check(transport->reserve(p2p::kMcuP2pMaxSlotBytes).ok(), "transport reserve");

    for (uint32_t rows : {1u, 2u, 4u}) {
        const uint32_t elements = rows * p2p::kMcuP2pHidden;
        const std::size_t bytes = elements * sizeof(uint16_t);
        void* d_src[2]{};
        void* d_dst[2]{};
        hipStream_t streams[2]{};
        hipEvent_t ready[2]{};
        for (uint32_t r = 0u; r < 2u; ++r) {
            auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
            (void)hipMalloc(&d_src[r], bytes);
            (void)hipMalloc(&d_dst[r], bytes);
            (void)hipMemset(d_src[r], 0, bytes);
            (void)hipMemset(d_dst[r], 0, bytes);
            (void)hipStreamCreateWithFlags(&streams[r], hipStreamNonBlocking);
            (void)hipEventCreateWithFlags(&ready[r], hipEventDisableTiming);
        }

        auto measure_mcu_burst = [&](p2p::McuP2pDType dt) -> double {
            (void)ring.reset_controls(0u, 0ull);
            for (uint32_t w = 0u; w < 3u; ++w) {
                for (uint32_t r = 0u; r < 2u; ++r) {
                    auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
                    auto a = ring.make_allreduce_args(
                        r, d_src[r], d_dst[r], elements, dt, kRounds,
                        w * kRounds, p2p::kMcuP2pDefaultTimeoutPolls, 32u, 0ull);
                    (void)p2p::launch_mcu_p2p_allreduce_burst(a, ring.partition(r).control_stream());
                }
                for (uint32_t r = 0u; r < 2u; ++r) {
                    auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
                    (void)hipStreamSynchronize(ring.partition(r).control_stream());
                }
            }
            const auto t0 = std::chrono::steady_clock::now();
            for (uint32_t rep = 0u; rep < kBenchRepeats; ++rep) {
                const uint32_t base_ep = (3u + rep) * kRounds;
                for (uint32_t r = 0u; r < 2u; ++r) {
                    auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
                    auto a = ring.make_allreduce_args(
                        r, d_src[r], d_dst[r], elements, dt, kRounds,
                        base_ep, p2p::kMcuP2pDefaultTimeoutPolls, 32u, 0ull);
                    (void)p2p::launch_mcu_p2p_allreduce_burst(a, ring.partition(r).control_stream());
                }
                for (uint32_t r = 0u; r < 2u; ++r) {
                    auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
                    (void)hipStreamSynchronize(ring.partition(r).control_stream());
                }
            }
            const double us =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            for (uint32_t r = 0u; r < 2u; ++r) {
                const auto ctrl = ring.read_control(r);
                check(ctrl.ok() && ctrl.value().abort_flag == 0u &&
                      ctrl.value().last_epoch32 == (3u + kBenchRepeats) * kRounds &&
                      ctrl.value().rounds_completed == kRounds, "all benchmark rounds completed");
            }
            return us / static_cast<double>(kBenchRepeats);
        };

        auto measure_host_p2p = [&]() -> double {
            rt::TpSumTarget targets[2]{};
            for (uint32_t r = 0u; r < 2u; ++r) {
                targets[r].ptr = d_dst[r];
                targets[r].rows = rows;
                targets[r].row_stride = p2p::kMcuP2pHidden;
                targets[r].feature_count = p2p::kMcuP2pHidden;
                targets[r].dtype = rt::ValueDType::BF16;
            }
            for (uint32_t w = 0u; w < 5u; ++w) {
                for (uint32_t r = 0u; r < 2u; ++r) {
                    auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
                    (void)hipEventRecord(ready[r], streams[r]);
                }
                rt::TpSumInvocation inv{targets, streams, ready, false, {}};
                (void)transport->sum_hidden(inv);
            }
            for (uint32_t r = 0u; r < 2u; ++r) {
                auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
                (void)hipStreamSynchronize(streams[r]);
            }
            const auto t0 = std::chrono::steady_clock::now();
            for (uint32_t rep = 0u; rep < 5u; ++rep) {
                for (uint32_t k = 0u; k < kRounds; ++k) {
                    for (uint32_t r = 0u; r < 2u; ++r) {
                        auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
                        (void)hipEventRecord(ready[r], streams[r]);
                    }
                    rt::TpSumInvocation inv{targets, streams, ready, false, {}};
                    (void)transport->sum_hidden(inv);
                }
                for (uint32_t r = 0u; r < 2u; ++r) {
                    auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
                    (void)hipStreamSynchronize(streams[r]);
                }
            }
            const double us =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            return us / 5.0;
        };

        auto measure_direct_stream_p2p = [&]() -> double {
            rt::TpSumTarget targets[2]{};
            for (uint32_t r = 0u; r < 2u; ++r) {
                targets[r].ptr = d_dst[r];
                targets[r].rows = rows;
                targets[r].row_stride = p2p::kMcuP2pHidden;
                targets[r].feature_count = p2p::kMcuP2pHidden;
                targets[r].dtype = rt::ValueDType::BF16;
            }
            auto run_once = [&]() {
                std::thread t0_th([&]() {
                    for (uint32_t k = 0u; k < kRounds; ++k) {
                        (void)transport->try_direct_sum(0, targets[0], streams[0], false);
                    }
                });
                std::thread t1_th([&]() {
                    for (uint32_t k = 0u; k < kRounds; ++k) {
                        (void)transport->try_direct_sum(1, targets[1], streams[1], false);
                    }
                });
                t0_th.join();
                t1_th.join();
                for (uint32_t r = 0u; r < 2u; ++r) {
                    auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
                    (void)hipStreamSynchronize(streams[r]);
                }
            };
            run_once();
            const auto t0 = std::chrono::steady_clock::now();
            for (uint32_t rep = 0u; rep < 5u; ++rep) {
                run_once();
            }
            const double us =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            return us / 5.0;
        };

        const double mcu_bf16_us = measure_mcu_burst(p2p::McuP2pDType::BF16);
        const double mcu_fp16_us = measure_mcu_burst(p2p::McuP2pDType::FP16);
        const double host_p2p_us = measure_host_p2p();
        const double direct_p2p_us = measure_direct_stream_p2p();

        std::printf(
            "M=%u H=2048 (%zu KiB) x80 rounds:\n"
            "  0-Host MCU P2P (BF16): %.1f us total (%.2f us/round)\n"
            "  0-Host MCU P2P (FP16): %.1f us total (%.2f us/round)\n"
            "  Host-launched Direct OneShot P2P: %.1f us total (%.2f us/round, speedup=%.2fx)\n"
            "  Host-launched Event P2P (sum_hidden): %.1f us total (%.2f us/round, speedup=%.2fx)\n",
            rows, bytes / 1024u,
            mcu_bf16_us, mcu_bf16_us / kRounds,
            mcu_fp16_us, mcu_fp16_us / kRounds,
            direct_p2p_us, direct_p2p_us / kRounds, direct_p2p_us / mcu_bf16_us,
            host_p2p_us, host_p2p_us / kRounds, host_p2p_us / mcu_bf16_us);

        for (uint32_t r = 0u; r < 2u; ++r) {
            auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
            (void)hipEventDestroy(ready[r]);
            (void)hipStreamDestroy(streams[r]);
            (void)hipFree(d_src[r]);
            (void)hipFree(d_dst[r]);
        }
    }

    const auto ov_off = run_overlap_case(ring, devices, 1u, kRounds, 64u, false, "bench_overlap_off");
    const auto ov_on = run_overlap_case(ring, devices, 1u, kRounds, 64u, true, "bench_overlap_on");
    std::printf(
        "62-CU Worker + 2-CU MCU Overlap (M=1, H=2048, 80 rounds, branch_iters=64):\n"
        "  Overlap OFF: wall=%.1f us (%.2f us/round) branch_ticks=%llu wait_ticks=%llu comm_ticks=%llu\n"
        "  Overlap ON : wall=%.1f us (%.2f us/round) branch_ticks=%llu wait_ticks=%llu comm_ticks=%llu\n"
        "  Wait reduction: %.1f%%, Wall speedup: %.2fx\n",
        ov_off.wall_us, ov_off.wall_us / kRounds,
        static_cast<unsigned long long>(ov_off.branch_ticks),
        static_cast<unsigned long long>(ov_off.wait_ticks),
        static_cast<unsigned long long>(ov_off.comm_ticks),
        ov_on.wall_us, ov_on.wall_us / kRounds,
        static_cast<unsigned long long>(ov_on.branch_ticks),
        static_cast<unsigned long long>(ov_on.wait_ticks),
        static_cast<unsigned long long>(ov_on.comm_ticks),
        ov_off.wait_ticks > 0ull
            ? (100.0 * (static_cast<double>(ov_off.wait_ticks) - static_cast<double>(ov_on.wait_ticks)) /
               static_cast<double>(ov_off.wait_ticks))
            : 0.0,
        ov_on.wall_us > 0.0 ? (ov_off.wall_us / ov_on.wall_us) : 0.0);

    (void)transport->shutdown();
}

}

int main(int argc, char** argv) {
    bool run_bench = false;
    std::string dump_plan_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            run_bench = true;
        } else if (std::strcmp(argv[i], "--dump-plan-json") == 0 && i + 1 < argc) {
            dump_plan_path = argv[++i];
        }
    }

    test_plan_spec_validation();

    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count < 2) {
        std::printf("SKIP: test_gpu_mcu_p2p_barrier_gpu requires >= 2 GPUs (found %d)\n", count);
        return g_fail == 0 ? 77 : 1;
    }

    std::vector<int> devices = {0, 1};
    auto ring_res = p2p::GpuMcuP2pRing::create(
        devices, p2p::kMcuP2pMaxSlotBytes, p2p::kMcuP2pDefaultSlots, 1u);
    check(ring_res.ok(), "GpuMcuP2pRing::create(2 GPUs)");
    if (!ring_res.ok()) {
        std::fprintf(stderr, "Ring create failed: %s\n", ring_res.status().message().c_str());
        return 1;
    }
    p2p::GpuMcuP2pRing ring = ring_res.release();

    run_burst_case(ring, devices, 1u, 1000u, p2p::McuP2pDType::BF16, 32u, 0u, 0ull, false,
                   "burst_1000_m1_bf16");
    run_burst_case(ring, devices, 4u, 1000u, p2p::McuP2pDType::BF16, 32u, 0u, 0ull, false,
                   "burst_1000_m4_bf16");
    run_burst_case(ring, devices, 2u, 160u, p2p::McuP2pDType::FP16, 32u, 0u, 0ull, false,
                   "burst_160_m2_fp16");
    run_burst_case(ring, devices, 1u, 80u, p2p::McuP2pDType::F32, 32u, 0u, 0ull, false,
                   "burst_80_m1_f32");

    run_burst_case(ring, devices, 1u, 32u, p2p::McuP2pDType::BF16, 32u, 0xFFFFFFFCu, 0ull, false,
                   "wraparound_u32_boundary");
    run_burst_case(ring, devices, 1u, 32u, p2p::McuP2pDType::BF16, 64u, 0u,
                   0xFFFFFFFFFFFFFFFCull, false, "wraparound_u64_boundary");

    run_burst_case(ring, devices, 1u, 12u, p2p::McuP2pDType::BF16, 32u, 0u, 0ull, true,
                   "iterative_double_buffer_12_bf16");
    run_burst_case(ring, devices, 1u, 12u, p2p::McuP2pDType::F32, 32u, 0u, 0ull, true,
                   "iterative_double_buffer_12_f32");

    test_abort_convergence(ring, devices);
    run_burst_case(ring, devices, 1u, 12u, p2p::McuP2pDType::BF16, 32u, 0xFFFFFFFCu,
                   0ull, true, "reset_after_abort_wrap_iterative");

    const auto ov_m1 = run_overlap_case(ring, devices, 1u, 80u, 48u, true, "overlap_80_m1_on");
    (void)run_overlap_case(ring, devices, 4u, 80u, 32u, true, "overlap_80_m4_on");
    (void)run_overlap_case(ring, devices, 1u, 80u, 48u, false, "overlap_80_m1_off");

    if (!dump_plan_path.empty()) {
        std::ofstream ofs(dump_plan_path);
        check(ofs.good(), "open dump plan json");
        ofs << ov_m1.plan_json;
        ofs.close();
    }

    if (run_bench) {
        run_benchmarks(ring, devices);
    }

    check(ring.shutdown().ok(), "GpuMcuP2pRing::shutdown");
    check(ring.shutdown().ok() && !ring.valid(), "idempotent shutdown");
    std::printf("test_gpu_mcu_p2p_barrier_gpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
