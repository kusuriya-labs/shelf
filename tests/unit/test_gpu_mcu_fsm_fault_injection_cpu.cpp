#include "support/test_harness.h"

#include <shelf/components/gpu_mcu/execution/micro_fsm.h>
#include <shelf/components/gpu_mcu/execution/persistent_session.h>
#include <shelf/components/gpu_mcu/infrastructure/device_completion.h>
#include <shelf/components/gpu_mcu/infrastructure/retained_packet.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

namespace {

namespace mcu = shelf::runtime::gpu_mcu;

enum class FaultMode : uint32_t {
    None = 0u,
    LaunchSubmitError = 1u,
    StartTimeout = 2u,
    ControlCtaHang = 3u,
    ControlBarrierTimeout = 4u,
    WorkerBarrierTimeout = 5u,
};

constexpr bool generation_is_forward(uint32_t prev, uint32_t next) noexcept {
    if (next == 0u) return false;
    if (prev == 0u) return true;
    const uint32_t delta = next - prev;
    return delta != 0u && delta < 0x80000000u;
}

struct MemoryLivenessTracker {
    std::atomic<bool> state_allocated{false};
    std::atomic<bool> control_queue_alive{false};
    std::atomic<bool> control_cta_alive{false};
    std::atomic<bool> control_barrier_completed{true};
    std::atomic<bool> worker_barrier_completed{true};
    std::atomic<uint32_t> premature_free_violations{0u};
    std::atomic<uint32_t> free_state_calls{0u};
    std::atomic<uint32_t> shutdown_control_calls{0u};
    bool abort_on_violation = false;

    bool record_release_attempt(const char* resource_name) noexcept {
        const bool unsafe =
            control_cta_alive.load(std::memory_order_acquire) ||
            !control_barrier_completed.load(std::memory_order_acquire) ||
            !worker_barrier_completed.load(std::memory_order_acquire);
        if (unsafe) {
            premature_free_violations.fetch_add(1u, std::memory_order_relaxed);
            if (abort_on_violation) {
                std::fprintf(stderr, "FATAL: premature release of %s before quiesce\n",
                             resource_name);
                std::abort();
            }
            return false;
        }
        return true;
    }
};

struct FakeAqlRuntime {
    MemoryLivenessTracker tracker{};
    std::atomic<FaultMode> fault_mode{FaultMode::None};
    std::atomic<bool> force_kill_thread{false};
    std::atomic<bool> start_timeout_allow_stop{false};
    std::atomic<uint32_t> launch_count{0u};
    std::atomic<uint32_t> control_barrier_calls{0u};
    std::atomic<uint32_t> worker_barrier_calls{0u};
    std::atomic<uint32_t> last_committed_generation{0u};
    std::atomic<uint32_t> stale_generation_rejects{0u};
    std::atomic<uint32_t> pending_generation{0u};
    std::atomic<bool> has_pending_generation{false};

    std::unique_ptr<mcu::GpuMcuFsmState> owned_state;
    mcu::GpuMcuAqlQueue dummy_worker_queue;
    std::vector<uint8_t> ring_storage;
    uint32_t signals_host[8]{};
    volatile uint64_t ring_read_idx = 0u;
    volatile uint64_t ring_write_idx = 0u;
    std::vector<mcu::McuPlanNode> plan_nodes;
    std::vector<mcu::McuKernelVariantDesc> variants;
    std::vector<mcu::GpuMcuRetainedPacket> retained;
    std::vector<mcu::GpuMcuDeviceCompletion> completions;
    std::thread mock_cta_thread;

    FakeAqlRuntime() {
        ring_storage.resize(64u * mcu::kAqlPacketBytes, 0u);
        plan_nodes.resize(2u);
        plan_nodes[0].variant_id = 0u;
        plan_nodes[0].next = 1u;
        plan_nodes[0].completion_slot = 0u;
        plan_nodes[0].flags = mcu::kMcuNodeDispatch;
        plan_nodes[1].flags = mcu::kMcuNodeEnd;
        variants.resize(1u);
        variants[0].variant_id = 0u;
        variants[0].kernarg_size = 64u;
        variants[0].hidden_args_policy = static_cast<uint32_t>(mcu::AqlHiddenArgsPolicy::None);
        retained.resize(1u);
        completions.resize(4u);
    }

    ~FakeAqlRuntime() {
        teardown_for_test();
    }

    void teardown_for_test() noexcept {
        force_kill_thread.store(true, std::memory_order_release);
        if (mock_cta_thread.joinable()) {
            mock_cta_thread.join();
        }
        owned_state.reset();
        tracker.state_allocated.store(false, std::memory_order_release);
        tracker.control_queue_alive.store(false, std::memory_order_release);
        tracker.control_cta_alive.store(false, std::memory_order_release);
    }

    mcu::GpuMcuAqlQueue* fake_workers() noexcept {
        return &dummy_worker_queue;
    }

    mcu::GpuMcuFsmConfig make_valid_config() noexcept {
        mcu::GpuMcuFsmConfig cfg{};
        cfg.queue.queue_ptr = this;
        cfg.queue.ring_base = ring_storage.data();
        cfg.queue.size = 64u;
        cfg.queue.read_index = &ring_read_idx;
        cfg.queue.write_index = &ring_write_idx;
        cfg.queue.doorbell_handle = 0x1000ull;
        cfg.queue.owner = mcu::AqlQueueOwner::GpuMcu;
        cfg.plan = plan_nodes.data();
        cfg.node_count = static_cast<uint32_t>(plan_nodes.size());
        cfg.plan_id = 1u;
        cfg.variants = variants.data();
        cfg.variant_count = static_cast<uint32_t>(variants.size());
        cfg.retained = retained.data();
        cfg.retained_count = static_cast<uint32_t>(retained.size());
        cfg.kernarg_base = 0x20000ull;
        cfg.kernarg_slot_stride = 128u;
        cfg.kernarg_slot_count = 16u;
        cfg.completions = completions.data();
        cfg.completion_count = static_cast<uint32_t>(completions.size());
        cfg.lds_budget_bytes = 2048u;
        return cfg;
    }

    shelf::Status submit_generation_checked(uint32_t gen) noexcept {
        const uint32_t prev = last_committed_generation.load(std::memory_order_acquire);
        if (!generation_is_forward(prev, gen)) {
            stale_generation_rejects.fetch_add(1u, std::memory_order_relaxed);
            return shelf::Status::invalid_state("stale or zero generation detected",
                                                __FILE__, __LINE__);
        }
        pending_generation.store(gen, std::memory_order_release);
        has_pending_generation.store(true, std::memory_order_release);
        return shelf::Status::make_ok();
    }

    mcu::GpuMcuFsmHostOps make_ops() noexcept {
        mcu::GpuMcuFsmHostOps ops{};
        ops.user_data = this;
        ops.alloc_state = &FakeAqlRuntime::op_alloc_state;
        ops.free_state = &FakeAqlRuntime::op_free_state;
        ops.read_device_table = &FakeAqlRuntime::op_read_device_table;
        ops.query_shared_mem_per_block = &FakeAqlRuntime::op_query_shared_mem;
        ops.launch_control = &FakeAqlRuntime::op_launch_control;
        ops.drain_control = &FakeAqlRuntime::op_drain_control;
        ops.drain_workers = &FakeAqlRuntime::op_drain_workers;
        ops.shutdown_control = &FakeAqlRuntime::op_shutdown_control;
        return ops;
    }

    static shelf::Result<mcu::GpuMcuFsmState*> op_alloc_state(
        void* ud, mcu::GpuMcuFsmState** dev_out) {
        auto* self = static_cast<FakeAqlRuntime*>(ud);
        self->owned_state = std::make_unique<mcu::GpuMcuFsmState>();
        self->tracker.state_allocated.store(true, std::memory_order_release);
        self->tracker.control_queue_alive.store(true, std::memory_order_release);
        self->tracker.control_barrier_completed.store(true, std::memory_order_release);
        self->tracker.worker_barrier_completed.store(true, std::memory_order_release);
        if (dev_out != nullptr) *dev_out = self->owned_state.get();
        return self->owned_state.get();
    }

    static shelf::Status op_free_state(void* ud, mcu::GpuMcuFsmState* host_state) noexcept {
        auto* self = static_cast<FakeAqlRuntime*>(ud);
        self->tracker.free_state_calls.fetch_add(1u, std::memory_order_relaxed);
        if (!self->tracker.record_release_attempt("fsm_host_state")) {
            return shelf::Status::invalid_state("premature free_state detected",
                                                __FILE__, __LINE__);
        }
        if (self->owned_state.get() == host_state) {
            self->owned_state.reset();
        }
        self->tracker.state_allocated.store(false, std::memory_order_release);
        return shelf::Status::make_ok();
    }

    static shelf::Status op_read_device_table(
        void*, void* dst, const void* src, std::size_t bytes) {
        if (bytes > 0u) {
            std::memcpy(dst, src, bytes);
        }
        return shelf::Status::make_ok();
    }

    static shelf::Result<uint32_t> op_query_shared_mem(void*, int) {
        return 65536u;
    }

    static shelf::Status op_launch_control(
        void* ud, mcu::GpuMcuFsmState* host_state, mcu::GpuMcuFsmState*,
        uint32_t, bool) {
        auto* self = static_cast<FakeAqlRuntime*>(ud);
        if (self->fault_mode.load(std::memory_order_acquire) == FaultMode::LaunchSubmitError) {
            return shelf::Status::invalid_state("injected launch submit error",
                                                __FILE__, __LINE__);
        }
        if (self->mock_cta_thread.joinable()) {
            self->force_kill_thread.store(true, std::memory_order_release);
            self->mock_cta_thread.join();
        }
        self->force_kill_thread.store(false, std::memory_order_release);
        self->tracker.control_cta_alive.store(true, std::memory_order_release);
        self->tracker.control_barrier_completed.store(false, std::memory_order_release);
        self->tracker.worker_barrier_completed.store(false, std::memory_order_release);
        self->launch_count.fetch_add(1u, std::memory_order_relaxed);

        self->mock_cta_thread = std::thread([self, host_state]() {
            const FaultMode init_mode = self->fault_mode.load(std::memory_order_acquire);
            if (init_mode != FaultMode::StartTimeout) {
                std::atomic_ref<uint32_t>(host_state->supervisor).store(
                    static_cast<uint32_t>(mcu::McuSupervisorState::idle),
                    std::memory_order_release);
                std::atomic_ref<uint32_t>(host_state->started).store(
                    1u, std::memory_order_release);
            }
            uint64_t consumed_runs = 0u;
            for (;;) {
                if (self->force_kill_thread.load(std::memory_order_acquire)) {
                    break;
                }
                const uint32_t stop_req =
                    std::atomic_ref<uint32_t>(host_state->stop_requested)
                        .load(std::memory_order_acquire);
                const FaultMode mode = self->fault_mode.load(std::memory_order_acquire);
                if (stop_req != 0u) {
                    if (mode == FaultMode::ControlCtaHang) {
                        std::this_thread::sleep_for(std::chrono::microseconds(200));
                        continue;
                    }
                    if (mode == FaultMode::StartTimeout &&
                        !self->start_timeout_allow_stop.load(std::memory_order_acquire)) {
                        std::this_thread::sleep_for(std::chrono::microseconds(200));
                        continue;
                    }
                    std::atomic_ref<uint32_t>(host_state->supervisor).store(
                        static_cast<uint32_t>(mcu::McuSupervisorState::stopping),
                        std::memory_order_release);
                    std::atomic_ref<uint32_t>(host_state->started).store(
                        0u, std::memory_order_release);
                    break;
                }
                if (init_mode != FaultMode::StartTimeout) {
                    const uint64_t req =
                        std::atomic_ref<uint64_t>(host_state->run_request)
                            .load(std::memory_order_acquire);
                    if (req > consumed_runs) {
                        consumed_runs += 1u;
                        if (self->has_pending_generation.exchange(false, std::memory_order_acq_rel)) {
                            const uint32_t gen =
                                self->pending_generation.load(std::memory_order_acquire);
                            self->last_committed_generation.store(gen, std::memory_order_release);
                            if (!self->completions.empty()) {
                                self->completions[0].generation = gen;
                                self->completions[0].state = 1u;
                            }
                        }
                        self->ring_write_idx = self->ring_write_idx + 1u;
                        self->ring_read_idx = self->ring_write_idx;
                        std::atomic_ref<uint64_t>(host_state->dispatches_committed)
                            .store(consumed_runs, std::memory_order_release);
                        std::atomic_ref<uint64_t>(host_state->completions_observed)
                            .store(consumed_runs, std::memory_order_release);
                        std::atomic_ref<uint64_t>(host_state->plans_started)
                            .store(consumed_runs, std::memory_order_release);
                    }
                    const uint64_t hb =
                        std::atomic_ref<uint64_t>(host_state->heartbeat)
                            .load(std::memory_order_relaxed);
                    std::atomic_ref<uint64_t>(host_state->heartbeat)
                        .store(hb + 1u, std::memory_order_release);
                }
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
            self->tracker.control_cta_alive.store(false, std::memory_order_release);
        });
        return shelf::Status::make_ok();
    }

    static shelf::Status op_drain_control(void* ud, uint32_t timeout_ms, bool) noexcept {
        auto* self = static_cast<FakeAqlRuntime*>(ud);
        self->control_barrier_calls.fetch_add(1u, std::memory_order_relaxed);
        if (self->fault_mode.load(std::memory_order_acquire) == FaultMode::ControlBarrierTimeout) {
            std::this_thread::sleep_for(std::chrono::milliseconds(std::min(timeout_ms, 5u)));
            return shelf::Status::invalid_state("injected control AQL barrier timeout",
                                                __FILE__, __LINE__);
        }
        if (self->mock_cta_thread.joinable()) {
            self->mock_cta_thread.join();
        }
        self->tracker.control_cta_alive.store(false, std::memory_order_release);
        self->tracker.control_barrier_completed.store(true, std::memory_order_release);
        return shelf::Status::make_ok();
    }

    static shelf::Status op_drain_workers(
        void* ud, mcu::GpuMcuAqlQueue*, uint32_t timeout_ms) noexcept {
        auto* self = static_cast<FakeAqlRuntime*>(ud);
        self->worker_barrier_calls.fetch_add(1u, std::memory_order_relaxed);
        if (self->fault_mode.load(std::memory_order_acquire) == FaultMode::WorkerBarrierTimeout) {
            std::this_thread::sleep_for(std::chrono::milliseconds(std::min(timeout_ms, 5u)));
            return shelf::Status::invalid_state("injected worker AQL barrier timeout",
                                                __FILE__, __LINE__);
        }
        self->tracker.worker_barrier_completed.store(true, std::memory_order_release);
        return shelf::Status::make_ok();
    }

    static shelf::Status op_shutdown_control(void* ud, bool) noexcept {
        auto* self = static_cast<FakeAqlRuntime*>(ud);
        self->tracker.shutdown_control_calls.fetch_add(1u, std::memory_order_relaxed);
        if (!self->tracker.record_release_attempt("control_aql_queue")) {
            return shelf::Status::invalid_state("premature control queue shutdown detected",
                                                __FILE__, __LINE__);
        }
        self->tracker.control_queue_alive.store(false, std::memory_order_release);
        return shelf::Status::make_ok();
    }
};

void test_persistent_reuse_cycle(shelf_test::TestContext& ctx) {
    FakeAqlRuntime rt;
    rt.tracker.abort_on_violation = true;
    std::atomic<uint32_t> active_fsms{0u};

    const uint64_t creates_before = mcu::GpuMcuFsm::aql_create_count();
    auto created = mcu::GpuMcuFsm::create_with_ops(0, true, rt.make_ops());
    ctx.check(created.ok(), "reuse: create_with_ops succeeds");
    if (!created.ok()) return;

    mcu::GpuMcuFsmResidentController ctrl;
    ctx.check(ctrl.attach(created.release(), &active_fsms, 1u, rt.fake_workers()).ok(),
              "reuse: attach succeeds");
    ctx.check(ctrl.fsm().configure(rt.make_valid_config()).ok(), "reuse: configure succeeds");
    ctx.check(mcu::GpuMcuFsm::aql_create_count() == creates_before + 1u,
              "reuse: aql_create_count incremented once on init");

    for (uint32_t cycle = 0u; cycle < 3u; ++cycle) {
        ctx.check(ctrl.start_resident().ok(), "reuse: start_resident succeeds");
        ctx.check(active_fsms.load() == 1u, "reuse: active_fsms == 1 while running");
        ctx.check(ctrl.fsm().running(), "reuse: fsm reports running");
        for (uint32_t step = 0u; step < 4u; ++step) {
            const uint32_t gen = ctrl.next_generation();
            ctx.check(rt.submit_generation_checked(gen).ok(), "reuse: monotonic generation accepted");
            ctx.check(ctrl.fsm().request_run().ok(), "reuse: request_run succeeds");
            ctx.check(ctrl.fsm().wait_plans(step + 1u, 500u).ok(), "reuse: wait_plans succeeds");
        }
        ctx.check(ctrl.stop_resident().ok(), "reuse: stop_resident succeeds");
        ctx.check(active_fsms.load() == 0u, "reuse: active_fsms == 0 after stop");
        ctx.check(!ctrl.fsm().launched() && !ctrl.fsm().poisoned(),
                  "reuse: clean non-poisoned stopped state");
        ctx.check(rt.tracker.control_barrier_completed.load() &&
                  rt.tracker.worker_barrier_completed.load(),
                  "reuse: both control and worker barriers completed on stop");
    }

    ctx.check(mcu::GpuMcuFsm::aql_create_count() == creates_before + 1u,
              "reuse: aql_create_count stays 1 across all reuse cycles");
    ctx.check(rt.launch_count.load() == 3u, "reuse: 3 control launches executed");
    ctx.check(rt.control_barrier_calls.load() == 3u && rt.worker_barrier_calls.load() == 3u,
              "reuse: control & worker barriers executed on every stop");

    ctx.check(ctrl.shutdown().ok(), "reuse: shutdown succeeds");
    ctx.check(active_fsms.load() == 0u, "reuse: active_fsms balanced to 0");
    ctx.check(!ctrl.fsm().valid(), "reuse: fsm invalid after shutdown");
    ctx.check(rt.tracker.free_state_calls.load() == 1u &&
              rt.tracker.shutdown_control_calls.load() == 1u,
              "reuse: resources released once after quiesce");
    ctx.check(rt.tracker.premature_free_violations.load() == 0u,
              "reuse: zero premature release violations");
}

void test_control_cta_hang_poison_retention(shelf_test::TestContext& ctx) {
    FakeAqlRuntime rt;
    rt.tracker.abort_on_violation = true;
    std::atomic<uint32_t> active_fsms{0u};

    auto ops = rt.make_ops();
    ops.stop_timeout_ms = 35u;
    auto created = mcu::GpuMcuFsm::create_with_ops(0, true, ops);
    ctx.check(created.ok(), "cta_hang: create_with_ops succeeds");
    if (!created.ok()) return;

    mcu::GpuMcuFsm fsm = created.release();
    ctx.check(fsm.configure(rt.make_valid_config()).ok(), "cta_hang: configure succeeds");
    ctx.check(fsm.start().ok(), "cta_hang: start succeeds");

    rt.fault_mode.store(FaultMode::ControlCtaHang, std::memory_order_release);
    const shelf::Status stop_st = fsm.stop();
    ctx.check(!stop_st.ok(), "cta_hang: stop returns error on hung control CTA");
    ctx.check(fsm.poisoned(), "cta_hang: fsm becomes poisoned");
    ctx.check(fsm.launched() && fsm.valid(), "cta_hang: fsm remains launched & valid");
    ctx.check(rt.tracker.state_allocated.load() && rt.tracker.control_queue_alive.load(),
              "cta_hang: GPU-accessible memory and queue retained while CTA alive");
    ctx.check(rt.tracker.free_state_calls.load() == 0u &&
              rt.tracker.shutdown_control_calls.load() == 0u,
              "cta_hang: zero release calls on hang");

    ctx.check(!fsm.start().ok(), "cta_hang: subsequent start rejected");
    ctx.check(!fsm.configure(rt.make_valid_config()).ok(), "cta_hang: subsequent configure rejected");

    FakeAqlRuntime rt_other;
    auto other_res = mcu::GpuMcuFsm::create_with_ops(0, true, rt_other.make_ops());
    ctx.check(other_res.ok(), "cta_hang: create other fsm succeeds");
    if (other_res.ok()) {
        mcu::GpuMcuFsm other = other_res.release();
        fsm = std::move(other);
        ctx.check(fsm.valid() && fsm.poisoned() && fsm.launched(),
                  "cta_hang: move-assignment refuses to clobber poisoned live fsm");
        ctx.check(other.valid(), "cta_hang: rhs preserved when move-assignment refuses");
        ctx.check(other.shutdown().ok(), "cta_hang: clean rhs shuts down normally");
    }

    ctx.check(!fsm.shutdown().ok(), "cta_hang: shutdown refuses early release");
    ctx.check(fsm.valid() && fsm.poisoned(), "cta_hang: remains valid & poisoned after refused shutdown");
    ctx.check(rt.tracker.state_allocated.load() && rt.tracker.control_queue_alive.load(),
              "cta_hang: memory & queue still retained after refused shutdown");

    {
        mcu::GpuMcuFsm doomed = std::move(fsm);
        ctx.check(doomed.valid() && doomed.poisoned(), "cta_hang: moved into destructor scope");
    }
    ctx.check(rt.tracker.free_state_calls.load() == 0u &&
              rt.tracker.shutdown_control_calls.load() == 0u,
              "cta_hang: destructor refuses to release poisoned live resources");
    ctx.check(rt.tracker.premature_free_violations.load() == 0u,
              "cta_hang: zero premature release violations");
    ctx.check(active_fsms.load() == 0u, "cta_hang: standalone active_fsms untouched");
    rt.teardown_for_test();
}

void test_worker_barrier_timeout_and_liveness_tracker(shelf_test::TestContext& ctx) {
    {
        MemoryLivenessTracker selftest;
        selftest.abort_on_violation = false;
        selftest.control_cta_alive.store(false);
        selftest.control_barrier_completed.store(true);
        selftest.worker_barrier_completed.store(false);
        const bool allowed = selftest.record_release_attempt("selftest_buf");
        ctx.check(!allowed && selftest.premature_free_violations.load() == 1u,
                  "worker_barrier: liveness tracker catches premature free before worker barrier");
    }

    {
        FakeAqlRuntime rt;
        rt.tracker.abort_on_violation = true;
        std::atomic<uint32_t> active_fsms{0u};
        {
            auto created = mcu::GpuMcuFsm::create_with_ops(0, true, rt.make_ops());
            ctx.check(created.ok(), "worker_barrier: create_with_ops succeeds");
            if (!created.ok()) return;

            mcu::GpuMcuFsmResidentController ctrl;
            ctx.check(ctrl.attach(created.release(), &active_fsms, 1u, rt.fake_workers()).ok(),
                      "worker_barrier: attach");
            ctx.check(ctrl.fsm().configure(rt.make_valid_config()).ok(), "worker_barrier: configure");
            ctx.check(ctrl.start_resident().ok(), "worker_barrier: start_resident");
            ctx.check(active_fsms.load() == 1u, "worker_barrier: active_fsms == 1");

            rt.fault_mode.store(FaultMode::WorkerBarrierTimeout, std::memory_order_release);
            const shelf::Status st = ctrl.stop_resident();
            ctx.check(!st.ok(), "worker_barrier: stop_resident fails on worker barrier timeout");
            ctx.check(ctrl.fsm().poisoned(), "worker_barrier: fsm transitioned to poisoned");
            ctx.check(ctrl.fsm().launched() && ctrl.fsm().valid(),
                      "worker_barrier: fsm stays launched & valid");
            ctx.check(active_fsms.load() == 1u && ctrl.counted(),
                      "worker_barrier: active_fsms retained while worker barrier unconfirmed");
            ctx.check(rt.tracker.control_barrier_completed.load() &&
                      !rt.tracker.worker_barrier_completed.load(),
                      "worker_barrier: control barrier done, worker barrier still pending");
            ctx.check(!ctrl.shutdown().ok(), "worker_barrier: shutdown refuses release");
            ctx.check(rt.tracker.state_allocated.load() && rt.tracker.control_queue_alive.load(),
                      "worker_barrier: resources retained");
        }
        ctx.check(rt.tracker.free_state_calls.load() == 0u &&
                  rt.tracker.shutdown_control_calls.load() == 0u,
                  "worker_barrier: destructor retained resources on unconfirmed worker barrier");
        ctx.check(rt.tracker.premature_free_violations.load() == 0u,
                  "worker_barrier: zero premature frees");
        rt.teardown_for_test();
    }

    {
        FakeAqlRuntime rt;
        rt.tracker.abort_on_violation = true;
        {
            auto created = mcu::GpuMcuFsm::create_with_ops(0, true, rt.make_ops());
            ctx.check(created.ok(), "ctrl_barrier: create_with_ops succeeds");
            if (!created.ok()) return;
            mcu::GpuMcuFsm fsm = created.release();
            ctx.check(fsm.configure(rt.make_valid_config()).ok(), "ctrl_barrier: configure");
            ctx.check(fsm.start().ok(), "ctrl_barrier: start");
            rt.fault_mode.store(FaultMode::ControlBarrierTimeout, std::memory_order_release);
            ctx.check(!fsm.stop().ok(), "ctrl_barrier: stop fails on control barrier timeout");
            ctx.check(rt.control_barrier_calls.load() == 1u &&
                          rt.worker_barrier_calls.load() == 0u,
                      "ctrl_barrier: control drain failed before worker drain");
            ctx.check(fsm.poisoned() && fsm.launched(), "ctrl_barrier: poisoned & launched");
            ctx.check(!fsm.shutdown().ok(), "ctrl_barrier: shutdown refuses release");
        }
        ctx.check(rt.tracker.free_state_calls.load() == 0u &&
                  rt.tracker.shutdown_control_calls.load() == 0u,
                  "ctrl_barrier: destructor retained resources on unconfirmed control barrier");
        ctx.check(rt.tracker.premature_free_violations.load() == 0u,
                  "ctrl_barrier: zero premature frees");
        rt.teardown_for_test();
    }
}

void test_generation_wraparound_and_reset_detection(shelf_test::TestContext& ctx) {
    ctx.check(mcu::gpu_mcu_next_nonzero_generation(0u) == 1u, "gen: 0 -> 1");
    ctx.check(mcu::gpu_mcu_next_nonzero_generation(0xFFFFFFFDu) == 0xFFFFFFFEu,
              "gen: 0xFFFFFFFD -> 0xFFFFFFFE");
    ctx.check(mcu::gpu_mcu_next_nonzero_generation(0xFFFFFFFEu) == 0xFFFFFFFFu,
              "gen: 0xFFFFFFFE -> 0xFFFFFFFF");
    ctx.check(mcu::gpu_mcu_next_nonzero_generation(0xFFFFFFFFu) == 1u,
              "gen: 0xFFFFFFFF -> 1 (skips 0)");

    FakeAqlRuntime rt;
    rt.tracker.abort_on_violation = true;
    std::atomic<uint32_t> active_fsms{0u};
    auto created = mcu::GpuMcuFsm::create_with_ops(0, true, rt.make_ops());
    ctx.check(created.ok(), "gen_rt: create_with_ops succeeds");
    if (!created.ok()) return;

    mcu::GpuMcuFsmResidentController ctrl;
    ctx.check(ctrl.attach(created.release(), &active_fsms, 1u, rt.fake_workers()).ok(),
              "gen_rt: attach");
    ctx.check(ctrl.fsm().configure(rt.make_valid_config()).ok(), "gen_rt: configure");
    ctrl.seed_generation(0xFFFFFFFDu);
    rt.last_committed_generation.store(0xFFFFFFFDu, std::memory_order_release);

    ctx.check(ctrl.start_resident().ok(), "gen_rt: start cycle 1");
    const uint32_t g1 = ctrl.next_generation();
    const uint32_t g2 = ctrl.next_generation();
    const uint32_t g3 = ctrl.next_generation();
    ctx.check(g1 == 0xFFFFFFFEu && g2 == 0xFFFFFFFFu && g3 == 1u,
              "gen_rt: wraparound 0xFFFFFFFE -> 0xFFFFFFFF -> 1");
    for (uint32_t g : {g1, g2, g3}) {
        ctx.check(g != 0u, "gen_rt: generation never 0");
        ctx.check(rt.submit_generation_checked(g).ok(), "gen_rt: wraparound accepted as forward");
        ctx.check(ctrl.fsm().request_run().ok(), "gen_rt: request_run");
    }
    ctx.check(ctrl.fsm().wait_plans(3u, 500u).ok(), "gen_rt: wait 3 plans");

    const uint32_t g4 = ctrl.next_generation();
    const uint32_t g5 = ctrl.next_generation();
    ctx.check(g4 == 2u && g5 == 3u, "gen_rt: post-wraparound increments 2 -> 3");
    ctx.check(rt.submit_generation_checked(g4).ok() && ctrl.fsm().request_run().ok(), "gen_rt: g4");
    ctx.check(ctrl.fsm().wait_plans(4u, 500u).ok(), "gen_rt: wait 4 plans");
    ctx.check(rt.submit_generation_checked(g5).ok() && ctrl.fsm().request_run().ok(), "gen_rt: g5");
    ctx.check(ctrl.fsm().wait_plans(5u, 500u).ok(), "gen_rt: wait 5 plans");
    ctx.check(ctrl.stop_resident().ok(), "gen_rt: stop after g5");

    ctx.check(ctrl.start_resident().ok(), "gen_rt: restart after stop");
    const uint32_t g_after_restart = ctrl.next_generation();
    ctx.check(g_after_restart == 4u,
              "gen_rt: controller preserves monotonic generation across stop/start");
    ctx.check(!rt.submit_generation_checked(1u).ok(),
              "gen_rt: 56a1e9d4-style post-stop reset to generation 1 rejected");
    ctx.check(!rt.submit_generation_checked(0u).ok(),
              "gen_rt: zero generation rejected");
    ctx.check(rt.stale_generation_rejects.load() == 2u,
              "gen_rt: both invalid generation resets recorded");
    ctx.check(rt.submit_generation_checked(g_after_restart).ok() &&
                  ctrl.fsm().request_run().ok() &&
                  ctrl.fsm().wait_plans(1u, 500u).ok(),
              "gen_rt: monotonic generation 4 accepted and executed after restart");
    ctx.check(ctrl.shutdown().ok(), "gen_rt: clean shutdown");
}

void test_double_start_double_decrement_and_residency_cap(shelf_test::TestContext& ctx) {
    std::atomic<uint32_t> active_fsms{0u};

    {
        FakeAqlRuntime rt;
        rt.tracker.abort_on_violation = true;
        auto created = mcu::GpuMcuFsm::create_with_ops(0, true, rt.make_ops());
        ctx.check(created.ok(), "excl: create fsm1");
        mcu::GpuMcuFsmResidentController c1;
        ctx.check(c1.attach(created.release(), &active_fsms, 1u, rt.fake_workers()).ok(),
                  "excl: attach c1");
        ctx.check(c1.fsm().configure(rt.make_valid_config()).ok(), "excl: configure c1");

        rt.fault_mode.store(FaultMode::LaunchSubmitError, std::memory_order_release);
        ctx.check(!c1.start_resident().ok(), "excl: launch error fails start_resident");
        ctx.check(active_fsms.load() == 0u && !c1.counted(),
                  "excl: common reclaim restores active_fsms to 0 on launch error");
        ctx.check(!c1.fsm().poisoned(), "excl: synchronous launch error does not poison");

        rt.fault_mode.store(FaultMode::None, std::memory_order_release);
        ctx.check(c1.start_resident().ok(), "excl: c1 start_resident succeeds after recovery");
        ctx.check(active_fsms.load() == 1u && c1.counted(), "excl: active_fsms == 1");
        ctx.check(!c1.start_resident().ok(), "excl: double start rejected");
        ctx.check(active_fsms.load() == 1u, "excl: double start did not double increment");

        FakeAqlRuntime rt2;
        rt2.tracker.abort_on_violation = true;
        auto created2 = mcu::GpuMcuFsm::create_with_ops(0, true, rt2.make_ops());
        ctx.check(created2.ok(), "excl: create fsm2");
        mcu::GpuMcuFsmResidentController c2;
        ctx.check(c2.attach(created2.release(), &active_fsms, 1u, rt2.fake_workers()).ok(),
                  "excl: attach c2");
        ctx.check(c2.fsm().configure(rt2.make_valid_config()).ok(), "excl: configure c2");
        ctx.check(!c2.start_resident().ok(),
                  "excl: second concurrent resident FSM safely rejected at cap=1");
        ctx.check(active_fsms.load() == 1u && !c2.counted() && rt2.launch_count.load() == 0u,
                  "excl: rejected FSM never launched and active_fsms unchanged");

        for (uint32_t i = 0u; i < 5u; ++i) {
            ctx.check(c1.stop_resident().ok(), "excl: repeated stop_resident succeeds");
        }
        ctx.check(active_fsms.load() == 0u && !c1.counted(),
                  "excl: repeated stop_resident decremented active_fsms exactly once");

        ctx.check(c2.start_resident().ok(), "excl: c2 starts cleanly after c1 stopped");
        ctx.check(active_fsms.load() == 1u && c2.counted(), "excl: active_fsms == 1 for c2");
        ctx.check(c2.shutdown().ok(), "excl: c2 shutdown");
        ctx.check(c1.shutdown().ok(), "excl: c1 shutdown");
        ctx.check(active_fsms.load() == 0u, "excl: active_fsms == 0 after both shutdown");
    }

    {
        FakeAqlRuntime rt;
        rt.tracker.abort_on_violation = true;
        rt.fault_mode.store(FaultMode::StartTimeout, std::memory_order_release);
        rt.start_timeout_allow_stop.store(true, std::memory_order_release);
        auto ops = rt.make_ops();
        ops.start_timeout_ms = 40u;
        auto created = mcu::GpuMcuFsm::create_with_ops(0, true, ops);
        ctx.check(created.ok(), "start_to: create");
        mcu::GpuMcuFsmResidentController ctrl;
        ctx.check(ctrl.attach(created.release(), &active_fsms, 1u, rt.fake_workers()).ok(),
                  "start_to: attach");
        ctx.check(ctrl.fsm().configure(rt.make_valid_config()).ok(), "start_to: configure");
        ctx.check(!ctrl.start_resident().ok(), "start_to: start timeout fails");
        ctx.check(ctrl.fsm().poisoned(), "start_to: fsm poisoned after start timeout");
        ctx.check(active_fsms.load() == 0u && !ctrl.counted(),
                  "start_to: common reclaim decrements active_fsms when CTA stops");
        ctx.check(!ctrl.start_resident().ok(), "start_to: poisoned fsm cannot restart");
        ctx.check(ctrl.shutdown().ok(), "start_to: stopped poisoned fsm can cleanly shutdown");
        ctx.check(rt.tracker.premature_free_violations.load() == 0u,
                  "start_to: zero premature frees");
    }
}

void test_historical_7349bbb3_missing_worker_barrier_and_56a1e9d4_epoch_reset(
    shelf_test::TestContext& ctx) {
    {
        FakeAqlRuntime rt;
        rt.tracker.abort_on_violation = false;
        auto created = mcu::GpuMcuFsm::create_with_ops(0, true, rt.make_ops());
        ctx.check(created.ok(), "hist_7349bbb3: create_with_ops succeeds");
        if (!created.ok()) return;

        mcu::GpuMcuFsm fsm = created.release();
        ctx.check(fsm.configure(rt.make_valid_config()).ok(), "hist_7349bbb3: configure");
        ctx.check(fsm.start().ok(), "hist_7349bbb3: start");
        ctx.check(fsm.request_run().ok() && fsm.wait_plans(1u, 500u).ok(),
                  "hist_7349bbb3: run plan on worker queue");

        const shelf::Status bad_sd = fsm.shutdown(nullptr);
        ctx.check(!bad_sd.ok(),
                  "hist_7349bbb3: shutdown(nullptr) without worker barrier fails");
        ctx.check(rt.worker_barrier_calls.load() == 0u,
                  "hist_7349bbb3: worker barrier skipped when workers==nullptr");
        ctx.check(fsm.poisoned() && fsm.stop_failed() && fsm.valid() &&
                  !fsm.shutdown(rt.fake_workers()).ok() && !fsm.request_run().ok(),
                  "hist_7349bbb3: missing worker barrier retains poisoned state");
        ctx.check(rt.tracker.premature_free_violations.load() == 0u &&
                  rt.tracker.free_state_calls.load() == 0u &&
                  rt.tracker.shutdown_control_calls.load() == 0u,
                  "hist_7349bbb3: no release attempted before worker barrier");
        auto incomplete = rt.make_ops();
        incomplete.drain_workers = nullptr;
        ctx.check(!mcu::GpuMcuFsm::create_with_ops(0, true, incomplete).ok(),
                  "hist_7349bbb3: missing worker drain callback rejected");
        rt.teardown_for_test();
    }

    {
        FakeAqlRuntime rt;
        rt.tracker.abort_on_violation = true;
        std::atomic<uint32_t> active_fsms{0u};
        {
            auto created = mcu::GpuMcuFsm::create_with_ops(0, true, rt.make_ops());
            ctx.check(created.ok(), "hist_7349bbb3_fix: create_with_ops succeeds");
            if (!created.ok()) return;

            mcu::GpuMcuFsmResidentController ctrl;
            ctx.check(ctrl.attach(created.release(), &active_fsms, 1u, rt.fake_workers()).ok(),
                      "hist_7349bbb3_fix: attach binds default worker queue");
            ctx.check(ctrl.fsm().configure(rt.make_valid_config()).ok(),
                      "hist_7349bbb3_fix: configure");
            ctx.check(ctrl.start_resident().ok(), "hist_7349bbb3_fix: start_resident");
            ctx.check(ctrl.fsm().request_run().ok() && ctrl.fsm().wait_plans(1u, 500u).ok(),
                      "hist_7349bbb3_fix: run plan");
        }
        ctx.check(rt.worker_barrier_calls.load() == 1u,
                  "hist_7349bbb3_fix: destructor auto-drains bound worker queue before free");
        ctx.check(rt.tracker.premature_free_violations.load() == 0u,
                  "hist_7349bbb3_fix: zero premature frees");
        ctx.check(active_fsms.load() == 0u,
                  "hist_7349bbb3_fix: active_fsms balanced to 0 on destructor");
        rt.teardown_for_test();
    }

    {
        FakeAqlRuntime rt;
        rt.tracker.abort_on_violation = true;
        std::atomic<uint32_t> active_fsms{0u};
        auto created = mcu::GpuMcuFsm::create_with_ops(0, true, rt.make_ops());
        ctx.check(created.ok(), "hist_56a1e9d4: create_with_ops succeeds");
        if (!created.ok()) return;

        mcu::GpuMcuFsmResidentController ctrl;
        ctx.check(ctrl.attach(created.release(), &active_fsms, 1u, rt.fake_workers()).ok(),
                  "hist_56a1e9d4: attach");
        auto cfg = rt.make_valid_config();
        cfg.start_signal = &rt.signals_host[0];
        cfg.done_signal = &rt.signals_host[1];
        cfg.result_code = &rt.signals_host[2];
        ctx.check(ctrl.fsm().configure(cfg).ok(), "hist_56a1e9d4: configure with external signals");
        ctx.check(ctrl.start_resident().ok(), "hist_56a1e9d4: start cycle 1");

        for (uint32_t i = 0u; i < 3u; ++i) {
            const uint32_t g = ctrl.next_generation();
            ctx.check(rt.submit_generation_checked(g).ok(), "hist_56a1e9d4: submit forward gen");
            rt.signals_host[0] = g;
            ctx.check(ctrl.fsm().request_run().ok() && ctrl.fsm().wait_plans(i + 1u, 500u).ok(),
                      "hist_56a1e9d4: execute cycle 1");
            rt.signals_host[1] = g;
        }
        ctx.check(ctrl.stop_resident().ok(), "hist_56a1e9d4: stop cycle 1");
        ctx.check(ctrl.start_resident().ok(), "hist_56a1e9d4: restart reused queue cycle 2");

        ctx.check(!ctrl.verify_monotonic_generation(1u).ok(),
                  "hist_56a1e9d4: controller rejects post-stop epoch reset to 1");
        ctx.check(!ctrl.verify_monotonic_generation(0u).ok(),
                  "hist_56a1e9d4: controller rejects zero epoch");
        ctx.check(!ctrl.verify_monotonic_generation(3u).ok(),
                  "hist_56a1e9d4: controller rejects duplicate epoch 3");
        const uint32_t g4 = ctrl.next_generation();
        ctx.check(g4 == 4u && rt.submit_generation_checked(g4).ok(),
                  "hist_56a1e9d4: monotonic epoch 4 accepted after restart");
        ctx.check(ctrl.fsm().request_run().ok() && ctrl.fsm().wait_plans(1u, 500u).ok(),
                  "hist_56a1e9d4: cycle 2 run succeeds with epoch 4");
        ctx.check(ctrl.shutdown().ok(), "hist_56a1e9d4: clean shutdown");
        ctx.check(rt.tracker.premature_free_violations.load() == 0u,
                  "hist_56a1e9d4: zero premature frees");
    }
}

void test_bounded_stream_wait_fault_injection(shelf_test::TestContext& ctx) {
    struct FakeStreamWait {
        hipError_t create_rc = hipSuccess;
        hipError_t record_rc = hipSuccess;
        hipError_t query_terminal_rc = hipSuccess;
        uint32_t not_ready_count = 0u;
        bool hang_forever = false;
        bool heap_event = false;
        uint32_t create_calls = 0u;
        uint32_t record_calls = 0u;
        uint32_t query_calls = 0u;
        uint32_t destroy_calls = 0u;

        mcu::GpuMcuStreamWaitOps ops() noexcept {
            mcu::GpuMcuStreamWaitOps o{};
            o.user_data = this;
            o.create_event = [](void* ud, hipEvent_t* out) noexcept -> hipError_t {
                auto* s = static_cast<FakeStreamWait*>(ud);
                ++s->create_calls;
                if (s->create_rc != hipSuccess) return s->create_rc;
                *out = s->heap_event ? reinterpret_cast<hipEvent_t>(new uint32_t(1u))
                                     : reinterpret_cast<hipEvent_t>(static_cast<uintptr_t>(0x100u + s->create_calls));
                return hipSuccess;
            };
            o.record_event = [](void* ud, hipEvent_t, hipStream_t) noexcept -> hipError_t {
                auto* s = static_cast<FakeStreamWait*>(ud);
                ++s->record_calls;
                return s->record_rc;
            };
            o.query_event = [](void* ud, hipEvent_t) noexcept -> hipError_t {
                auto* s = static_cast<FakeStreamWait*>(ud);
                const uint32_t n = s->query_calls++;
                if (s->hang_forever) return hipErrorNotReady;
                if (n < s->not_ready_count) return hipErrorNotReady;
                return s->query_terminal_rc;
            };
            o.destroy_event = [](void* ud, hipEvent_t event) noexcept -> hipError_t {
                auto* s = static_cast<FakeStreamWait*>(ud);
                if (s->heap_event) delete reinterpret_cast<uint32_t*>(event);
                ++s->destroy_calls;
                return hipSuccess;
            };
            return o;
        }
    };

    {
        FakeStreamWait fw;
        fw.heap_event = true;
        {
            mcu::GpuMcuStreamWait waiter(fw.ops());
            bool ok = true;
            for (unsigned i = 0u; i < 128u; ++i) ok &= waiter.wait(nullptr, 20u).ok();
            ctx.check(ok && fw.create_calls == 1u && fw.record_calls == 128u &&
                          fw.destroy_calls == 0u, "stream_wait: reuse completed event");
        }
        ctx.check(fw.destroy_calls == 1u, "stream_wait: destroy cached event once");
    }
    {
        FakeStreamWait fw;
        {
            mcu::GpuMcuStreamWait waiter(fw.ops());
            ctx.check(waiter.wait(nullptr, 20u).ok(), "stream_wait: prime cached event");
            fw.hang_forever = true;
            ctx.check(!waiter.wait(nullptr, 0u).ok() && waiter.poisoned(),
                      "stream_wait: zero deadline quarantines in-flight event");
            ctx.check(!waiter.wait(nullptr, 20u).ok() && fw.record_calls == 2u,
                      "stream_wait: no resubmission after timeout");
        }
        ctx.check(fw.destroy_calls == 0u, "stream_wait: no destructor call on hung event");
    }
    {
        mcu::GpuMcuStreamWaitOps bad{};
        ctx.check(!mcu::gpu_mcu_wait_stream_bounded_with_ops(nullptr, 20u, bad).ok(),
                  "stream_wait: rejects null ops");
    }
    {
        FakeStreamWait fw;
        const auto st = mcu::gpu_mcu_wait_stream_bounded_with_ops(nullptr, 100u, fw.ops());
        ctx.check(st.ok(), "stream_wait: immediate ready succeeds");
        ctx.check(fw.create_calls == 1u && fw.record_calls == 1u &&
                      fw.query_calls == 1u && fw.destroy_calls == 1u,
                  "stream_wait: immediate ready creates records queries destroys once");
    }
    {
        FakeStreamWait fw;
        fw.not_ready_count = 3u;
        const auto st = mcu::gpu_mcu_wait_stream_bounded_with_ops(nullptr, 200u, fw.ops());
        ctx.check(st.ok(), "stream_wait: delayed ready succeeds");
        ctx.check(fw.query_calls == 4u && fw.destroy_calls == 1u,
                  "stream_wait: delayed ready polls until ready then destroys");
    }
    {
        FakeStreamWait fw;
        fw.hang_forever = true;
        const auto t0 = std::chrono::steady_clock::now();
        const auto st = mcu::gpu_mcu_wait_stream_bounded_with_ops(nullptr, 25u, fw.ops());
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        ctx.check(!st.ok(), "stream_wait: hung stream times out");
        ctx.check(elapsed_ms < 500, "stream_wait: hung stream escapes within bounded deadline");
        ctx.check(fw.create_calls == 1u && fw.record_calls == 1u &&
                      fw.query_calls >= 1u && fw.destroy_calls == 0u,
                  "stream_wait: hung stream retains event instead of blocking in destroy");
    }
    {
        FakeStreamWait fw;
        fw.create_rc = hipErrorOutOfMemory;
        const auto st = mcu::gpu_mcu_wait_stream_bounded_with_ops(nullptr, 50u, fw.ops());
        ctx.check(!st.ok() && fw.record_calls == 0u && fw.destroy_calls == 0u,
                  "stream_wait: create error aborts cleanly");
    }
    {
        FakeStreamWait fw;
        fw.record_rc = hipErrorInvalidResourceHandle;
        const auto st = mcu::gpu_mcu_wait_stream_bounded_with_ops(nullptr, 50u, fw.ops());
        ctx.check(!st.ok() && fw.destroy_calls == 1u,
                  "stream_wait: record error destroys event and fails");
    }
    {
        FakeStreamWait fw;
        fw.query_terminal_rc = hipErrorLaunchFailure;
        const auto st = mcu::gpu_mcu_wait_stream_bounded_with_ops(nullptr, 50u, fw.ops());
        ctx.check(!st.ok() && fw.destroy_calls == 0u,
                  "stream_wait: fatal query error returns immediately without blocking destroy");
    }
}

void test_pause_restart_ring_wrap_and_wait_pc_telemetry(shelf_test::TestContext& ctx) {
    FakeAqlRuntime env;
    env.ring_storage.resize(mcu::kAqlDefaultQueueSize * mcu::kAqlPacketBytes, 0u);
    auto fsm_res = mcu::GpuMcuFsm::create_with_ops(0, true, env.make_ops());
    ctx.check(fsm_res.ok(), "wrap_restart: create_with_ops");
    if (!fsm_res.ok()) return;
    auto fsm = fsm_res.release();
    auto cfg = env.make_valid_config();
    cfg.queue.size = mcu::kAqlDefaultQueueSize;
    cfg.queue_ahead_depth = 64u;
    cfg.doorbell_batch = 8u;
    ctx.check(fsm.configure(cfg).ok(), "wrap_restart: configure");

    std::atomic<uint32_t> active_fsms{0u};
    mcu::GpuMcuFsmResidentController ctrl;
    ctx.check(ctrl.attach(std::move(fsm), &active_fsms, 1u, env.fake_workers()).ok(),
              "wrap_restart: attach");

    // Simulate 5 pause/restart cycles crossing ring indices 4096, 4251..4274, and 8192.
    const uint64_t seed_indices[] = {0u, 1417u, 2834u, 4251u, 8190u};
    uint32_t expected_epoch = 0u;
    for (uint32_t cycle = 0u; cycle < 5u; ++cycle) {
        env.ring_read_idx = seed_indices[cycle];
        env.ring_write_idx = seed_indices[cycle];
        ctx.check(ctrl.start_resident(env.fake_workers()).ok(), "wrap_restart: start");
        ctx.check(ctrl.fsm().last_wait_pc() == 0u, "wrap_restart: initial last_wait_pc == 0");

        for (uint32_t r = 0u; r < 6u; ++r) {
            const uint32_t gen = ctrl.next_generation();
            ++expected_epoch;
            ctx.check(gen == expected_epoch, "wrap_restart: monotonic generation");
            ctx.check(env.submit_generation_checked(gen).ok(), "wrap_restart: submit gen");
            ctx.check(ctrl.fsm().request_run().ok(), "wrap_restart: request_run");
            ctx.check(ctrl.fsm().wait_plans(r + 1u, 200u).ok(), "wrap_restart: wait_plans");
        }
        // Verify last_wait_pc telemetry reports reserved_ctrl atomically.
        std::atomic_ref<uint32_t>(ctrl.fsm().host_state()->reserved_ctrl)
            .store(36u, std::memory_order_release);
        ctx.check(ctrl.fsm().last_wait_pc() == 36u, "wrap_restart: last_wait_pc reads wait PC 36");

        ctx.check(ctrl.stop_resident(env.fake_workers()).ok(), "wrap_restart: stop_resident");
        ctx.check(env.ring_read_idx == env.ring_write_idx,
                  "wrap_restart: ring drained before restart");
    }

    ctx.check(ctrl.shutdown(env.fake_workers()).ok(), "wrap_restart: shutdown");
    ctx.check(active_fsms.load(std::memory_order_acquire) == 0u, "wrap_restart: active_fsms == 0");
    ctx.check(env.tracker.premature_free_violations.load(std::memory_order_acquire) == 0u,
              "wrap_restart: zero premature free");
}

void test_pending_doorbell_and_epoch_wait_rescue(shelf_test::TestContext& ctx) {
    uint64_t db = 0u;
    ctx.check(!mcu::aql_pending_doorbell_value(0u, 0u, &db), "pending_db: empty 0==0");
    ctx.check(!mcu::aql_pending_doorbell_value(5230u, 5230u, &db), "pending_db: empty post-drain");
    ctx.check(!mcu::aql_pending_doorbell_value(5231u, 5230u, &db), "pending_db: read ahead of write");
    ctx.check(mcu::aql_pending_doorbell_value(5230u, 5253u, &db) && db == 5252u,
              "pending_db: post-drain 23 pending packets");
    ctx.check(mcu::aql_pending_doorbell_value(2711u, 2713u, &db) && db == 2712u,
              "pending_db: post-drain 2 pending packets");
    ctx.check(mcu::aql_pending_doorbell_value(UINT64_MAX, 0u, &db) && db == UINT64_MAX,
              "pending_db: 64-bit wrap write==0");
    ctx.check(mcu::aql_pending_doorbell_value(UINT64_MAX - 2u, 3u, &db) && db == 2u,
              "pending_db: 64-bit wrap multi-packet");
    ctx.check(!mcu::aql_pending_doorbell_value(0u, UINT64_MAX, &db),
              "pending_db: 64-bit wrap read past write");

    {
        struct FastState {
            uint32_t done = 7u;
            uint32_t ring_calls = 0u;
        } st;
        mcu::GpuMcuEpochWaitOps ops{};
        ops.load_done = [](void* p) noexcept { return static_cast<FastState*>(p)->done; };
        ops.load_read_index = [](void*) noexcept { return uint64_t{5230u}; };
        ops.load_write_index = [](void*) noexcept { return uint64_t{5253u}; };
        ops.ring_doorbell = [](void* p, uint64_t) noexcept {
            ++static_cast<FastState*>(p)->ring_calls;
            return true;
        };
        ops.user_data = &st;
        ops.initial_kick_delay_us = 100u;
        ops.retry_kick_interval_us = 100u;
        uint32_t kicks = 99u;
        ctx.check(mcu::gpu_mcu_wait_epoch_done_with_ops(7u, 50u, ops, &kicks).ok(),
                  "epoch_wait: fast path ok");
        ctx.check(kicks == 0u && st.ring_calls == 0u, "epoch_wait: fast path zero kicks");
    }

    {
        struct RescueState {
            uint32_t done = 36u;
            uint64_t read = 5230u;
            uint64_t write = 5253u;
            uint64_t last_db = 0u;
            uint32_t kicks = 0u;
        } st;
        mcu::GpuMcuEpochWaitOps ops{};
        ops.load_done = [](void* p) noexcept { return static_cast<RescueState*>(p)->done; };
        ops.load_read_index = [](void* p) noexcept { return static_cast<RescueState*>(p)->read; };
        ops.load_write_index = [](void* p) noexcept { return static_cast<RescueState*>(p)->write; };
        ops.ring_doorbell = [](void* p, uint64_t val) noexcept {
            auto* s = static_cast<RescueState*>(p);
            s->last_db = val;
            ++s->kicks;
            s->read = s->write;
            s->done = 37u;
            return true;
        };
        ops.user_data = &st;
        ops.initial_kick_delay_us = 100u;
        ops.retry_kick_interval_us = 100u;
        uint32_t kicks = 0u;
        ctx.check(mcu::gpu_mcu_wait_epoch_done_with_ops(37u, 200u, ops, &kicks).ok(),
                  "epoch_wait: post-drain stall rescued");
        ctx.check(kicks == 1u && st.kicks == 1u && st.last_db == 5252u,
                  "epoch_wait: rescued with exact doorbell write-1");
    }

    {
        struct AdvancingState {
            uint32_t done = 19u;
            uint64_t read = 2711u;
            uint64_t write = 2734u;
            uint32_t kicks = 0u;
        } st;
        mcu::GpuMcuEpochWaitOps ops{};
        ops.load_done = [](void* p) noexcept { return static_cast<AdvancingState*>(p)->done; };
        ops.load_read_index = [](void* p) noexcept {
            auto* s = static_cast<AdvancingState*>(p);
            if (s->read < s->write) {
                ++s->read;
                if (s->read == s->write) s->done = 20u;
            }
            return s->read;
        };
        ops.load_write_index = [](void* p) noexcept { return static_cast<AdvancingState*>(p)->write; };
        ops.ring_doorbell = [](void* p, uint64_t) noexcept {
            ++static_cast<AdvancingState*>(p)->kicks;
            return true;
        };
        ops.user_data = &st;
        ops.initial_kick_delay_us = 50u;
        ops.retry_kick_interval_us = 50u;
        ops.mid_epoch_kick_delay_us = 100u;
        uint32_t kicks = 0u;
        ctx.check(mcu::gpu_mcu_wait_epoch_done_with_ops(20u, 200u, ops, &kicks).ok(),
                  "epoch_wait: healthy advancing queue completes");
        ctx.check(kicks == 0u && st.kicks == 0u,
                  "epoch_wait: healthy advancing queue incurs zero kicks");
    }

    {
        uint32_t done = 0u;
        mcu::GpuMcuEpochWaitOps ops{};
        ops.user_data = &done;
        ops.load_done = [](void* p) noexcept { return *static_cast<uint32_t*>(p); };
        ops.load_read_index = [](void*) noexcept { return uint64_t{1u}; };
        ops.load_write_index = [](void*) noexcept { return uint64_t{2u}; };
        ops.ring_doorbell = [](void* p, uint64_t) noexcept {
            *static_cast<uint32_t*>(p) = 1u;
            return false;
        };
        uint32_t kicks = 99u;
        ctx.check(mcu::gpu_mcu_wait_epoch_done_with_ops(1u, 100u, ops, &kicks).ok() &&
                      kicks == 0u, "epoch_wait: recheck skipped notification is not a kick");
    }

    {
        struct StuckState {
            uint32_t kicks = 0u;
            bool complete_on_retry = false;
        } st;
        mcu::GpuMcuEpochWaitOps ops{};
        ops.load_done = [](void* p) noexcept {
            const auto& state = *static_cast<StuckState*>(p);
            return state.complete_on_retry && state.kicks >= 2u ? 1u : 0u;
        };
        ops.load_read_index = [](void*) noexcept { return uint64_t{2711u}; };
        ops.load_write_index = [](void*) noexcept { return uint64_t{2713u}; };
        ops.ring_doorbell = [](void* p, uint64_t) noexcept {
            ++static_cast<StuckState*>(p)->kicks;
            return true;
        };
        ops.user_data = &st;
        ops.initial_kick_delay_us = 200u;
        ops.retry_kick_interval_us = 1000u;
        uint32_t kicks = 0u;
        ctx.check(!mcu::gpu_mcu_wait_epoch_done_with_ops(1u, 15u, ops, &kicks).ok(),
                  "epoch_wait: permanently stuck queue times out boundedly");
        ctx.check(kicks == st.kicks, "epoch_wait: timeout preserves notification count");

        // 実時間の短い期限内にスレッドが再度実行されるとは限らない。
        // 再通知の検査では、2 回目の通知を受けた時点で完了させる。
        st = {.kicks = 0u, .complete_on_retry = true};
        ctx.check(mcu::gpu_mcu_wait_epoch_done_with_ops(1u, 1000u, ops, &kicks).ok() &&
                      kicks == 2u && kicks == st.kicks,
                  "epoch_wait: pending queue completes on the second host notification");
    }

    {
        struct SlowKernelState {
            uint32_t done = 40u;
            uint64_t read = 100u;
            uint64_t write = 120u;
            uint32_t kicks = 0u;
            std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        } st;
        mcu::GpuMcuEpochWaitOps ops{};
        ops.load_done = [](void* p) noexcept {
            auto* s = static_cast<SlowKernelState*>(p);
            const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - s->t0).count();
            if (elapsed_us >= 50u && s->read == 100u) s->read = 101u;
            if (elapsed_us >= 4000u) {
                s->read = s->write;
                s->done = 41u;
            }
            return s->done;
        };
        ops.load_read_index = [](void* p) noexcept { return static_cast<SlowKernelState*>(p)->read; };
        ops.load_write_index = [](void* p) noexcept { return static_cast<SlowKernelState*>(p)->write; };
        ops.ring_doorbell = [](void* p, uint64_t) noexcept {
            ++static_cast<SlowKernelState*>(p)->kicks;
            return true;
        };
        ops.user_data = &st;
        ops.initial_kick_delay_us = 200u;
        ops.retry_kick_interval_us = 500u;
        ops.mid_epoch_kick_delay_us = 50000u;
        uint32_t kicks = 0u;
        ctx.check(mcu::gpu_mcu_wait_epoch_done_with_ops(41u, 200u, ops, &kicks).ok(),
                  "epoch_wait: slow healthy kernel completes");
        ctx.check(kicks == 0u && st.kicks == 0u,
                  "epoch_wait: slow healthy kernel incurs zero false-positive kicks");
    }
}

void test_startup_coresidency_probe_and_retry(shelf_test::TestContext& ctx) {
    {
        mcu::GpuMcuStartupProbeOps bad{};
        ctx.check(!mcu::gpu_mcu_ensure_started_with_probe_ops(bad).ok(),
                  "startup_probe: rejects null ops");
    }

    {
        struct FastProbe {
            uint32_t starts = 0u;
            uint32_t stops = 0u;
            uint32_t kicks = 0u;
            uint64_t read = 11134u;
            uint64_t write = 11134u;
            uint64_t target = 0u;
        } st;
        mcu::GpuMcuStartupProbeOps ops{};
        ops.user_data = &st;
        ops.max_attempts = 4u;
        ops.probe_timeout_ms = 50u;
        ops.kick_delay_us = 10000u;
        ops.retry_backoff_us = 100u;
        ops.start_resident = [](void* p) noexcept -> shelf::Status {
            auto* s = static_cast<FastProbe*>(p);
            ++s->starts;
            s->target = ++s->write;
            s->read = s->target;
            return shelf::Status::make_ok();
        };
        ops.stop_resident = [](void* p) noexcept -> shelf::Status {
            ++static_cast<FastProbe*>(p)->stops;
            return shelf::Status::make_ok();
        };
        ops.probe_submitted = [](void*) noexcept { return true; };
        ops.probe_target = [](void* p) noexcept { return static_cast<FastProbe*>(p)->target; };
        ops.load_read_index = [](void* p) noexcept { return static_cast<FastProbe*>(p)->read; };
        ops.load_write_index = [](void* p) noexcept { return static_cast<FastProbe*>(p)->write; };
        ops.ring_doorbell = [](void* p, uint64_t) noexcept {
            ++static_cast<FastProbe*>(p)->kicks;
            return true;
        };
        uint32_t kicks = 99u;
        uint32_t retries = 99u;
        ctx.check(mcu::gpu_mcu_ensure_started_with_probe_ops(ops, &kicks, &retries).ok(),
                  "startup_probe: fast path succeeds");
        ctx.check(st.starts == 1u && st.stops == 0u && kicks == 0u && retries == 0u,
                  "startup_probe: fast path zero stops zero kicks zero retries");
    }

    {
        struct KickRecovery {
            uint32_t starts = 0u;
            uint32_t stops = 0u;
            uint32_t kicks = 0u;
            uint64_t read = 11134u;
            uint64_t write = 11134u;
            uint64_t target = 0u;
            uint64_t last_db = 0u;
        } st;
        mcu::GpuMcuStartupProbeOps ops{};
        ops.user_data = &st;
        ops.max_attempts = 4u;
        ops.probe_timeout_ms = 200u;
        ops.kick_delay_us = 1000u;
        ops.retry_backoff_us = 100u;
        ops.start_resident = [](void* p) noexcept -> shelf::Status {
            auto* s = static_cast<KickRecovery*>(p);
            ++s->starts;
            s->target = ++s->write;
            return shelf::Status::make_ok();
        };
        ops.stop_resident = [](void* p) noexcept -> shelf::Status {
            ++static_cast<KickRecovery*>(p)->stops;
            return shelf::Status::make_ok();
        };
        ops.probe_submitted = [](void*) noexcept { return true; };
        ops.probe_target = [](void* p) noexcept { return static_cast<KickRecovery*>(p)->target; };
        ops.load_read_index = [](void* p) noexcept { return static_cast<KickRecovery*>(p)->read; };
        ops.load_write_index = [](void* p) noexcept { return static_cast<KickRecovery*>(p)->write; };
        ops.ring_doorbell = [](void* p, uint64_t db) noexcept {
            auto* s = static_cast<KickRecovery*>(p);
            ++s->kicks;
            s->last_db = db;
            s->read = s->target;
            return true;
        };
        uint32_t kicks = 0u;
        uint32_t retries = 0u;
        ctx.check(mcu::gpu_mcu_ensure_started_with_probe_ops(ops, &kicks, &retries).ok(),
                  "startup_probe: doorbell kick rescues stalled probe");
        ctx.check(st.starts == 1u && st.stops == 0u && kicks == 1u && retries == 0u &&
                      st.last_db == 11134u,
                  "startup_probe: doorbell kick uses exact probe slot without restart");
    }

    {
        struct MesWedgeRecovery {
            uint32_t starts = 0u;
            uint32_t stops = 0u;
            uint32_t kicks = 0u;
            uint64_t read = 11134u;
            uint64_t write = 11134u;
            uint64_t target = 0u;
        } st;
        mcu::GpuMcuStartupProbeOps ops{};
        ops.user_data = &st;
        ops.max_attempts = 4u;
        ops.probe_timeout_ms = 12u;
        ops.kick_delay_us = 3000u;
        ops.retry_backoff_us = 500u;
        ops.start_resident = [](void* p) noexcept -> shelf::Status {
            auto* s = static_cast<MesWedgeRecovery*>(p);
            ++s->starts;
            s->target = ++s->write;
            if (s->starts >= 2u) {
                s->read = s->target;
            }
            return shelf::Status::make_ok();
        };
        ops.stop_resident = [](void* p) noexcept -> shelf::Status {
            auto* s = static_cast<MesWedgeRecovery*>(p);
            ++s->stops;
            ++s->write;
            s->read = s->write;
            return shelf::Status::make_ok();
        };
        ops.probe_submitted = [](void*) noexcept { return true; };
        ops.probe_target = [](void* p) noexcept { return static_cast<MesWedgeRecovery*>(p)->target; };
        ops.load_read_index = [](void* p) noexcept { return static_cast<MesWedgeRecovery*>(p)->read; };
        ops.load_write_index = [](void* p) noexcept { return static_cast<MesWedgeRecovery*>(p)->write; };
        ops.ring_doorbell = [](void* p, uint64_t) noexcept {
            ++static_cast<MesWedgeRecovery*>(p)->kicks;
            return true;
        };
        uint32_t kicks = 0u;
        uint32_t retries = 0u;
        ctx.check(mcu::gpu_mcu_ensure_started_with_probe_ops(ops, &kicks, &retries).ok(),
                  "startup_probe: MES 0-consumption wedge recovered via stop and retry");
        ctx.check(st.starts == 2u && st.stops == 1u && retries == 1u && kicks >= 1u &&
                      st.read == st.write,
                  "startup_probe: wedge recovery stopped wedged CTA once and retried cleanly");
    }

    {
        struct UnsubmittedProbe {
            uint32_t starts = 0u;
            uint32_t stops = 0u;
        } st;
        mcu::GpuMcuStartupProbeOps ops{};
        ops.user_data = &st;
        ops.start_resident = [](void* p) noexcept -> shelf::Status {
            ++static_cast<UnsubmittedProbe*>(p)->starts;
            return shelf::Status::make_ok();
        };
        ops.stop_resident = [](void* p) noexcept -> shelf::Status {
            ++static_cast<UnsubmittedProbe*>(p)->stops;
            return shelf::Status::make_ok();
        };
        ops.probe_submitted = [](void*) noexcept { return false; };
        ops.probe_target = [](void*) noexcept { return uint64_t{0u}; };
        ops.load_read_index = [](void*) noexcept { return uint64_t{0u}; };
        ops.load_write_index = [](void*) noexcept { return uint64_t{0u}; };
        ctx.check(!mcu::gpu_mcu_ensure_started_with_probe_ops(ops).ok(),
                  "startup_probe: missing probe submission fails");
        ctx.check(st.starts == 1u && st.stops == 1u,
                  "startup_probe: missing probe submission stops resident immediately");
    }

    {
        struct StopFailProbe {
            uint32_t starts = 0u;
            uint32_t stops = 0u;
        } st;
        mcu::GpuMcuStartupProbeOps ops{};
        ops.user_data = &st;
        ops.max_attempts = 4u;
        ops.probe_timeout_ms = 5u;
        ops.kick_delay_us = 2000u;
        ops.retry_backoff_us = 100u;
        ops.start_resident = [](void* p) noexcept -> shelf::Status {
            ++static_cast<StopFailProbe*>(p)->starts;
            return shelf::Status::make_ok();
        };
        ops.stop_resident = [](void* p) noexcept -> shelf::Status {
            ++static_cast<StopFailProbe*>(p)->stops;
            return shelf::Status::invalid_state("simulated stop timeout", __FILE__, __LINE__);
        };
        ops.probe_submitted = [](void*) noexcept { return true; };
        ops.probe_target = [](void*) noexcept { return uint64_t{1u}; };
        ops.load_read_index = [](void*) noexcept { return uint64_t{0u}; };
        ops.load_write_index = [](void*) noexcept { return uint64_t{1u}; };
        uint32_t retries = 99u;
        ctx.check(!mcu::gpu_mcu_ensure_started_with_probe_ops(ops, nullptr, &retries).ok(),
                  "startup_probe: stop failure aborts retry loop");
        ctx.check(st.starts == 1u && st.stops == 1u && retries == 0u,
                  "startup_probe: stop failure does not retry poisoned FSM");
    }

    {
        struct ExhaustedProbe {
            uint32_t starts = 0u;
            uint32_t stops = 0u;
            uint64_t write = UINT64_MAX;
            uint64_t target = 0u;
        } st;
        mcu::GpuMcuStartupProbeOps ops{};
        ops.user_data = &st;
        ops.max_attempts = 3u;
        ops.probe_timeout_ms = 5u;
        ops.kick_delay_us = 2000u;
        ops.retry_backoff_us = 100u;
        ops.start_resident = [](void* p) noexcept -> shelf::Status {
            auto* s = static_cast<ExhaustedProbe*>(p);
            ++s->starts;
            s->target = ++s->write;
            return shelf::Status::make_ok();
        };
        ops.stop_resident = [](void* p) noexcept -> shelf::Status {
            ++static_cast<ExhaustedProbe*>(p)->stops;
            return shelf::Status::make_ok();
        };
        ops.probe_submitted = [](void*) noexcept { return true; };
        ops.probe_target = [](void* p) noexcept { return static_cast<ExhaustedProbe*>(p)->target; };
        ops.load_read_index = [](void*) noexcept { return UINT64_MAX; };
        ops.load_write_index = [](void* p) noexcept { return static_cast<ExhaustedProbe*>(p)->write; };
        uint32_t retries = 0u;
        ctx.check(!mcu::gpu_mcu_ensure_started_with_probe_ops(ops, nullptr, &retries).ok(),
                  "startup_probe: exhausted retries return error");
        ctx.check(st.starts == 3u && st.stops == 3u && retries == 3u,
                  "startup_probe: exhausted retries leave FSM stopped cleanly");
    }

    {
        struct WrapProbe {
            uint64_t read = UINT64_MAX;
            uint64_t write = UINT64_MAX;
            uint64_t target = 0u;
        } st;
        mcu::GpuMcuStartupProbeOps ops{};
        ops.user_data = &st;
        ops.max_attempts = 2u;
        ops.probe_timeout_ms = 20u;
        ops.start_resident = [](void* p) noexcept -> shelf::Status {
            auto* s = static_cast<WrapProbe*>(p);
            s->target = ++s->write;
            s->read = s->target;
            return shelf::Status::make_ok();
        };
        ops.stop_resident = [](void*) noexcept -> shelf::Status {
            return shelf::Status::make_ok();
        };
        ops.probe_submitted = [](void*) noexcept { return true; };
        ops.probe_target = [](void* p) noexcept { return static_cast<WrapProbe*>(p)->target; };
        ops.load_read_index = [](void* p) noexcept { return static_cast<WrapProbe*>(p)->read; };
        ops.load_write_index = [](void* p) noexcept { return static_cast<WrapProbe*>(p)->write; };
        ctx.check(mcu::gpu_mcu_ensure_started_with_probe_ops(ops).ok() && st.target == 0u,
                  "startup_probe: handles 64-bit write_index wraparound to 0");
    }

    {
        struct WrapKickPastZero {
            uint32_t starts = 0u;
            uint32_t kicks = 0u;
            uint64_t last_db = 0u;
            uint64_t read = UINT64_MAX;
            uint64_t write = UINT64_MAX;
            uint64_t target = 0u;
        } st;
        mcu::GpuMcuStartupProbeOps ops{};
        ops.user_data = &st;
        ops.max_attempts = 2u;
        ops.probe_timeout_ms = 50u;
        ops.kick_delay_us = 1000u;
        ops.start_resident = [](void* p) noexcept -> shelf::Status {
            auto* s = static_cast<WrapKickPastZero*>(p);
            ++s->starts;
            s->target = ++s->write;  // wraps UINT64_MAX -> 0
            return shelf::Status::make_ok();
        };
        ops.stop_resident = [](void*) noexcept -> shelf::Status {
            return shelf::Status::make_ok();
        };
        ops.probe_submitted = [](void*) noexcept { return true; };
        ops.probe_target = [](void* p) noexcept { return static_cast<WrapKickPastZero*>(p)->target; };
        ops.load_read_index = [](void* p) noexcept { return static_cast<WrapKickPastZero*>(p)->read; };
        ops.load_write_index = [](void* p) noexcept { return static_cast<WrapKickPastZero*>(p)->write; };
        ops.ring_doorbell = [](void* p, uint64_t db) noexcept {
            auto* s = static_cast<WrapKickPastZero*>(p);
            ++s->kicks;
            s->last_db = db;
            s->read = 1u;  // advances past wrapped target 0
            return true;
        };
        uint32_t kicks = 0u;
        uint32_t retries = 0u;
        ctx.check(mcu::gpu_mcu_ensure_started_with_probe_ops(ops, &kicks, &retries).ok(),
                  "startup_probe: wraparound kick rescues probe past 0");
        ctx.check(st.starts == 1u && kicks == 1u && retries == 0u &&
                      st.last_db == UINT64_MAX && st.target == 0u,
                  "startup_probe: wraparound doorbell value is UINT64_MAX for slot UINT64_MAX");
    }

    {
        struct RetryStartFail {
            uint32_t starts = 0u;
            uint32_t stops = 0u;
        } st;
        mcu::GpuMcuStartupProbeOps ops{};
        ops.user_data = &st;
        ops.max_attempts = 4u;
        ops.probe_timeout_ms = 5u;
        ops.kick_delay_us = 2000u;
        ops.retry_backoff_us = 100u;
        ops.start_resident = [](void* p) noexcept -> shelf::Status {
            auto* s = static_cast<RetryStartFail*>(p);
            ++s->starts;
            if (s->starts >= 2u) {
                return shelf::Status::invalid_state("simulated retry launch failure", __FILE__, __LINE__);
            }
            return shelf::Status::make_ok();
        };
        ops.stop_resident = [](void* p) noexcept -> shelf::Status {
            ++static_cast<RetryStartFail*>(p)->stops;
            return shelf::Status::make_ok();
        };
        ops.probe_submitted = [](void*) noexcept { return true; };
        ops.probe_target = [](void*) noexcept { return uint64_t{1u}; };
        ops.load_read_index = [](void*) noexcept { return uint64_t{0u}; };
        ops.load_write_index = [](void*) noexcept { return uint64_t{1u}; };
        uint32_t retries = 0u;
        ctx.check(!mcu::gpu_mcu_ensure_started_with_probe_ops(ops, nullptr, &retries).ok(),
                  "startup_probe: start_resident failure on retry aborts loop");
        ctx.check(st.starts == 2u && st.stops == 1u && retries == 1u,
                  "startup_probe: start_resident failure stops without extra retries");
    }

    {
        // Full GpuMcuFsm + GpuMcuFsmResidentController reset & poison fail-closed test
        struct ControllerProbeFixture {
            FakeAqlRuntime rt{};
            std::atomic<uint32_t> active{0u};
            mcu::GpuMcuFsmResidentController ctrl{};
            uint32_t start_count = 0u;
            bool saw_clean_probe_reset_on_retry = false;
            bool saw_epoch_preserved_on_retry = false;
            bool fail_worker_drain = false;
        } fx;

        fx.rt.ring_read_idx = 400u;
        fx.rt.ring_write_idx = 400u;
        mcu::GpuMcuFsmHostOps fops = fx.rt.make_ops();
        fops.user_data = &fx;
        fops.alloc_state = [](void* ud, mcu::GpuMcuFsmState** dev_out) {
            return FakeAqlRuntime::op_alloc_state(&static_cast<ControllerProbeFixture*>(ud)->rt, dev_out);
        };
        fops.free_state = [](void* ud, mcu::GpuMcuFsmState* hs) noexcept {
            return FakeAqlRuntime::op_free_state(&static_cast<ControllerProbeFixture*>(ud)->rt, hs);
        };
        fops.read_device_table = &FakeAqlRuntime::op_read_device_table;
        fops.query_shared_mem_per_block = &FakeAqlRuntime::op_query_shared_mem;
        fops.launch_control = [](void* ud, mcu::GpuMcuFsmState* hs, mcu::GpuMcuFsmState*,
                                 uint32_t, bool) -> shelf::Status {
            auto* f = static_cast<ControllerProbeFixture*>(ud);
            ++f->start_count;
            if (f->start_count == 2u) {
                f->saw_clean_probe_reset_on_retry =
                    (hs->startup_probe_submitted == 0u && hs->startup_probe_target == 0u &&
                     hs->stop_requested == 0u && hs->fault_code == 0u);
                f->saw_epoch_preserved_on_retry = (hs->external_epoch_seen == 42u);
            }
            f->rt.tracker.control_cta_alive.store(true, std::memory_order_release);
            f->rt.tracker.control_barrier_completed.store(false, std::memory_order_release);
            f->rt.tracker.worker_barrier_completed.store(false, std::memory_order_release);
            const uint64_t target = f->rt.ring_write_idx + 1u;
            f->rt.ring_write_idx = target;
            if (f->start_count >= 2u) {
                f->rt.ring_read_idx = target;
            }
            std::atomic_ref<uint64_t>(hs->startup_probe_target).store(target, std::memory_order_release);
            std::atomic_ref<uint32_t>(hs->startup_probe_submitted).store(1u, std::memory_order_release);
            std::atomic_ref<uint32_t>(hs->started).store(1u, std::memory_order_release);
            return shelf::Status::make_ok();
        };
        fops.drain_control = [](void* ud, uint32_t, bool) noexcept -> shelf::Status {
            auto* f = static_cast<ControllerProbeFixture*>(ud);
            f->rt.tracker.control_cta_alive.store(false, std::memory_order_release);
            f->rt.tracker.control_barrier_completed.store(true, std::memory_order_release);
            return shelf::Status::make_ok();
        };
        fops.drain_workers = [](void* ud, mcu::GpuMcuAqlQueue*, uint32_t) noexcept -> shelf::Status {
            auto* f = static_cast<ControllerProbeFixture*>(ud);
            if (f->fail_worker_drain) {
                return shelf::Status::invalid_state("injected worker drain timeout", __FILE__, __LINE__);
            }
            f->rt.ring_write_idx = f->rt.ring_write_idx + 1u;
            f->rt.ring_read_idx = f->rt.ring_write_idx;
            f->rt.tracker.worker_barrier_completed.store(true, std::memory_order_release);
            return shelf::Status::make_ok();
        };
        fops.shutdown_control = [](void* ud, bool use_aql) noexcept {
            return FakeAqlRuntime::op_shutdown_control(&static_cast<ControllerProbeFixture*>(ud)->rt, use_aql);
        };
        fops.start_timeout_ms = 50u;
        fops.stop_timeout_ms = 50u;
        fops.drain_timeout_ms = 50u;

        auto created = mcu::GpuMcuFsm::create_with_ops(0, true, fops);
        ctx.check(created.ok(), "startup_probe_ctrl: create fake fsm");
        if (created.ok()) {
            auto fsm = created.release();
            auto cfg = fx.rt.make_valid_config();
            cfg.startup_probe_enabled = 1u;
            ctx.check(fsm.configure(cfg).ok(), "startup_probe_ctrl: configure fake fsm");
            fsm.host_state()->external_epoch_seen = 42u;
            ctx.check(fx.ctrl.attach(std::move(fsm), &fx.active, 1u, fx.rt.fake_workers()).ok(),
                      "startup_probe_ctrl: attach controller");
            mcu::GpuMcuStartupProbeOps pops{};
            pops.user_data = &fx;
            pops.max_attempts = 4u;
            pops.probe_timeout_ms = 10u;
            pops.kick_delay_us = 3000u;
            pops.retry_backoff_us = 200u;
            pops.start_resident = [](void* p) noexcept -> shelf::Status {
                auto* f = static_cast<ControllerProbeFixture*>(p);
                return f->ctrl.start_resident(f->rt.fake_workers());
            };
            pops.stop_resident = [](void* p) noexcept -> shelf::Status {
                auto* f = static_cast<ControllerProbeFixture*>(p);
                // Simulate CTA observing stop_requested and acknowledging started=0
                auto* hs = f->ctrl.fsm().host_state();
                if (hs != nullptr) {
                    std::atomic_ref<uint32_t>(hs->started).store(0u, std::memory_order_release);
                }
                return f->ctrl.stop_resident(f->rt.fake_workers());
            };
            pops.probe_submitted = [](void* p) noexcept {
                return static_cast<ControllerProbeFixture*>(p)->ctrl.fsm().startup_probe_submitted();
            };
            pops.probe_target = [](void* p) noexcept {
                return static_cast<ControllerProbeFixture*>(p)->ctrl.fsm().startup_probe_target();
            };
            pops.load_read_index = [](void* p) noexcept {
                return static_cast<uint64_t>(static_cast<ControllerProbeFixture*>(p)->rt.ring_read_idx);
            };
            pops.load_write_index = [](void* p) noexcept {
                return static_cast<uint64_t>(static_cast<ControllerProbeFixture*>(p)->rt.ring_write_idx);
            };
            uint32_t retries = 0u;
            ctx.check(mcu::gpu_mcu_ensure_started_with_probe_ops(pops, nullptr, &retries).ok(),
                      "startup_probe_ctrl: retry succeeds end-to-end via GpuMcuFsm");
            ctx.check(retries == 1u && fx.start_count == 2u && fx.active.load() == 1u &&
                          fx.saw_clean_probe_reset_on_retry && fx.saw_epoch_preserved_on_retry,
                      "startup_probe_ctrl: retry resets probe state cleanly and preserves epoch");

            // Now stop cleanly, then inject a worker drain timeout on next probe failure to verify poisoning
            if (auto* hs = fx.ctrl.fsm().host_state(); hs != nullptr) {
                std::atomic_ref<uint32_t>(hs->started).store(0u, std::memory_order_release);
            }
            ctx.check(fx.ctrl.stop_resident(fx.rt.fake_workers()).ok() && fx.active.load() == 0u,
                      "startup_probe_ctrl: clean stop before poison check");
            fx.start_count = 0u;
            fx.fail_worker_drain = true;
            ctx.check(!mcu::gpu_mcu_ensure_started_with_probe_ops(pops, nullptr, &retries).ok(),
                      "startup_probe_ctrl: worker drain failure on probe timeout aborts");
            ctx.check(fx.ctrl.fsm().poisoned() && fx.ctrl.fsm().stop_failed() &&
                          fx.rt.tracker.free_state_calls.load() == 0u,
                      "startup_probe_ctrl: poisoned FSM retains GPU resources");
            ctx.check(!fx.ctrl.start_resident(fx.rt.fake_workers()).ok(),
                      "startup_probe_ctrl: subsequent start_resident fails closed after poison");
            ctx.check(!fx.ctrl.shutdown(fx.rt.fake_workers()).ok() &&
                          fx.rt.tracker.free_state_calls.load() == 0u &&
                          fx.rt.tracker.premature_free_violations.load() == 0u,
                      "startup_probe_ctrl: shutdown refuses to free poisoned FSM state");
        }
    }

    {
        // Verify probe_completed gating: read_index reaching target without shader completion retries
        struct DispatchCompletionGate {
            uint32_t starts = 0u;
            uint32_t stops = 0u;
            uint64_t read = 13132u;
            uint64_t write = 13132u;
            uint64_t target = 0u;
            bool completed = false;
        } st;
        mcu::GpuMcuStartupProbeOps ops{};
        ops.user_data = &st;
        ops.max_attempts = 4u;
        ops.probe_timeout_ms = 10u;
        ops.kick_delay_us = 3000u;
        ops.retry_backoff_us = 200u;
        ops.start_resident = [](void* p) noexcept -> shelf::Status {
            auto* s = static_cast<DispatchCompletionGate*>(p);
            ++s->starts;
            s->write += 2u;  // KERNEL_DISPATCH + BARRIER_AND
            s->target = s->write;
            s->read = s->target;
            s->completed = (s->starts >= 2u);
            return shelf::Status::make_ok();
        };
        ops.stop_resident = [](void* p) noexcept -> shelf::Status {
            auto* s = static_cast<DispatchCompletionGate*>(p);
            ++s->stops;
            ++s->write;
            s->read = s->write;
            return shelf::Status::make_ok();
        };
        ops.probe_submitted = [](void*) noexcept { return true; };
        ops.probe_target = [](void* p) noexcept { return static_cast<DispatchCompletionGate*>(p)->target; };
        ops.probe_completed = [](void* p) noexcept { return static_cast<DispatchCompletionGate*>(p)->completed; };
        ops.load_read_index = [](void* p) noexcept { return static_cast<DispatchCompletionGate*>(p)->read; };
        ops.load_write_index = [](void* p) noexcept { return static_cast<DispatchCompletionGate*>(p)->write; };
        uint32_t retries = 0u;
        ctx.check(mcu::gpu_mcu_ensure_started_with_probe_ops(ops, nullptr, &retries).ok(),
                  "startup_probe: requires shader completion in addition to read_index");
        ctx.check(st.starts == 2u && st.stops == 1u && retries == 1u,
                  "startup_probe: retries when read_index advances without shader completion");
    }
}

}

int main() {
    shelf_test::TestContext ctx;
    test_persistent_reuse_cycle(ctx);
    test_control_cta_hang_poison_retention(ctx);
    test_worker_barrier_timeout_and_liveness_tracker(ctx);
    test_generation_wraparound_and_reset_detection(ctx);
    test_double_start_double_decrement_and_residency_cap(ctx);
    test_historical_7349bbb3_missing_worker_barrier_and_56a1e9d4_epoch_reset(ctx);
    test_bounded_stream_wait_fault_injection(ctx);
    test_pause_restart_ring_wrap_and_wait_pc_telemetry(ctx);
    test_pending_doorbell_and_epoch_wait_rescue(ctx);
    test_startup_coresidency_probe_and_retry(ctx);
    return ctx.finish("test_gpu_mcu_fsm_fault_injection_cpu");
}
