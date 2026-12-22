#include <shelf/components/gpu_mcu/execution/persistent_session.h>

#include <shelf/components/gpu_mcu/infrastructure/mcu_chain.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace shelf::runtime::gpu_mcu {

Status gpu_mcu_wait_epoch_done_with_ops(
    uint32_t epoch,
    uint32_t timeout_ms,
    const GpuMcuEpochWaitOps& ops,
    uint32_t* out_kicks) noexcept {
    if (out_kicks != nullptr) *out_kicks = 0u;
    if (ops.load_done == nullptr) {
        return Status::invalid_argument("invalid GPU-MCU epoch wait ops", __FILE__, __LINE__);
    }
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    const auto deadline = start + std::chrono::milliseconds(timeout_ms);
    const auto initial_delay = std::chrono::microseconds(ops.initial_kick_delay_us);
    const auto retry_interval = std::chrono::microseconds(
        ops.retry_kick_interval_us != 0u ? ops.retry_kick_interval_us : 1000u);
    const auto mid_delay = std::chrono::microseconds(
        ops.mid_epoch_kick_delay_us != 0u ? ops.mid_epoch_kick_delay_us : 100000u);
    auto next_poll_at = start + initial_delay;
    auto stall_since = start;
    const uint64_t initial_read =
        ops.load_read_index != nullptr ? ops.load_read_index(ops.user_data) : 0u;
    uint64_t last_read = initial_read;
    uint32_t kicks = 0u;
    uint32_t spins = 0u;

    for (;;) {
        if (ops.load_done(ops.user_data) == epoch) {
            if (out_kicks != nullptr) *out_kicks = kicks;
            return Status::make_ok();
        }
        if ((++spins & 0xffu) != 0u) {
            continue;
        }
        const auto now = Clock::now();
        if (now >= deadline) {
            if (out_kicks != nullptr) *out_kicks = kicks;
            return Status::invalid_state("GPU-MCU epoch wait timed out", __FILE__, __LINE__);
        }
        if (ops.load_read_index != nullptr && ops.load_write_index != nullptr &&
            ops.ring_doorbell != nullptr && now >= next_poll_at) {
            const uint64_t read = ops.load_read_index(ops.user_data);
            const uint64_t write = ops.load_write_index(ops.user_data);
            uint64_t doorbell = 0u;
            if (read != last_read) {
                last_read = read;
                stall_since = now;
                next_poll_at = now + mid_delay;
            } else if (aql_pending_doorbell_value(read, write, &doorbell)) {
                const auto threshold = (read == initial_read)
                    ? (kicks == 0u ? initial_delay : retry_interval)
                    : mid_delay;
                if (now - stall_since >= threshold) {
                    if (ops.load_done(ops.user_data) != epoch &&
                        ops.ring_doorbell(ops.user_data, doorbell)) {
                        ++kicks;
                    }
                    stall_since = now;
                    next_poll_at = now + ((read == initial_read) ? retry_interval : mid_delay);
                } else {
                    next_poll_at = stall_since + threshold;
                }
            } else {
                stall_since = now;
                next_poll_at = now + ((read == initial_read) ? initial_delay : mid_delay);
            }
        }
    }
}

Status GpuMcuPersistentSession::init_substrate(
    int device,
    std::span<const GpuMcuCoopImageRequirement> coop_images,
    uint32_t control_wgps,
    uint32_t fsm_dynamic_lds_bytes) {
    if (device_ >= 0 || stream_failed_) {
        return Status::invalid_state("GPU-MCU session already initialized or failed",
                                     __FILE__, __LINE__);
    }
    device_ = device;
    host_epoch_ = 0u;
    if (hipStreamCreateWithFlags(&copy_stream_, hipStreamNonBlocking) != hipSuccess) {
        return Status::hip_error("hipStreamCreateWithFlags(mcu session)",
                                 "create failed", __FILE__, __LINE__);
    }
    auto sub = gpu_mcu_create_worker_substrate(
        device, coop_images, control_wgps, fsm_dynamic_lds_bytes);
    if (!sub.ok()) {
        (void)shutdown();
        return sub.status();
    }
    substrate_ = std::move(sub.value());
    return Status::make_ok();
}

Status GpuMcuPersistentSession::init_noncoop_substrate(
    int device,
    uint32_t control_wgps,
    uint32_t queue_size) {
    if (device_ >= 0 || stream_failed_) {
        return Status::invalid_state("GPU-MCU session already initialized or failed",
                                     __FILE__, __LINE__);
    }
    device_ = device;
    host_epoch_ = 0u;
    if (hipStreamCreateWithFlags(&copy_stream_, hipStreamNonBlocking) != hipSuccess) {
        return Status::hip_error("hipStreamCreateWithFlags(mcu noncoop session)",
                                 "create failed", __FILE__, __LINE__);
    }
    auto sub = gpu_mcu_create_noncoop_worker_substrate(device, control_wgps, queue_size);
    if (!sub.ok()) {
        (void)shutdown();
        return sub.status();
    }
    substrate_ = std::move(sub.value());
    return Status::make_ok();
}

Status GpuMcuPersistentSession::allocate_tables(const GpuMcuSessionTableSpec& spec) {
    if (!substrate_.valid() || vram_kernarg_ || stream_failed_ ||
        spec.plan_nodes == 0u || spec.plan_nodes > kMcuMaxNodes ||
        spec.variant_count == 0u || spec.variant_count > kMcuMaxVariants ||
        spec.ptr_slots == 0u || spec.kernarg_slots > kMcuMaxKernargSlots ||
        spec.completion_count > kMcuMaxCompletionSlots ||
        spec.kernarg_slots == 0u || spec.kernarg_slot_stride < kAqlChainedKernargMinBytes ||
        spec.kernarg_slot_stride % 16u != 0u || spec.kernarg_slot_stride > UINT32_MAX ||
        spec.kernarg_slot_stride > SIZE_MAX / spec.kernarg_slots ||
        spec.completion_count == 0u) {
        return Status::invalid_argument("invalid GPU-MCU session table spec",
                                        __FILE__, __LINE__);
    }
    table_spec_ = spec;
    const std::size_t kernarg_bytes = spec.kernarg_slot_stride * spec.kernarg_slots;
    hipError_t alloc_err = hipSuccess;
    if ((alloc_err = hipMalloc(&vram_kernarg_, kernarg_bytes)) != hipSuccess ||
        (alloc_err = hipMalloc(reinterpret_cast<void**>(&output_dummy_), 16u * sizeof(uint32_t))) != hipSuccess ||
        (alloc_err = hipMalloc(reinterpret_cast<void**>(&timestamps_dummy_), 64u * sizeof(uint64_t))) != hipSuccess ||
        (alloc_err = hipMalloc(reinterpret_cast<void**>(&chain_counter_), 2u * sizeof(uint64_t))) != hipSuccess ||
        (alloc_err = hipMalloc(reinterpret_cast<void**>(&completions_),
                  spec.completion_count * sizeof(GpuMcuDeviceCompletion))) != hipSuccess ||
        (alloc_err = hipMalloc(reinterpret_cast<void**>(&plan_), spec.plan_nodes * sizeof(McuPlanNode))) != hipSuccess ||
        (alloc_err = hipMalloc(reinterpret_cast<void**>(&variants_),
                  spec.variant_count * sizeof(McuKernelVariantDesc))) != hipSuccess ||
        (alloc_err = hipMalloc(reinterpret_cast<void**>(&retained_),
                  spec.variant_count * sizeof(GpuMcuRetainedPacket))) != hipSuccess ||
        (alloc_err = hipMalloc(reinterpret_cast<void**>(&sources_),
                  spec.plan_nodes * sizeof(McuKernargSourceDesc))) != hipSuccess ||
        (alloc_err = hipMalloc(reinterpret_cast<void**>(&bindings_),
                  spec.plan_nodes * sizeof(McuRuntimeNodeBinding))) != hipSuccess ||
        (alloc_err = hipMalloc(reinterpret_cast<void**>(&ptr_args_),
                  spec.ptr_slots * sizeof(McuPtrArg))) != hipSuccess ||
        (alloc_err = hipMalloc(reinterpret_cast<void**>(&device_run_ctx_),
                  sizeof(GpuMcuFsmRunContext))) != hipSuccess ||
        (alloc_err = hipHostMalloc(reinterpret_cast<void**>(&signals_host_), 8u * sizeof(uint32_t),
                      hipHostMallocMapped | hipHostMallocCoherent)) != hipSuccess ||
        (alloc_err = hipHostGetDevicePointer(reinterpret_cast<void**>(&signals_dev_),
                                signals_host_, 0u)) != hipSuccess) {
        if (alloc_err == hipErrorOutOfMemory) {
            return Status::insufficient_memory("hipMalloc(mcu session tables)", __FILE__, __LINE__);
        }
        return Status::hip_error("hipMalloc(mcu session tables)", hipGetErrorString(alloc_err),
                                 __FILE__, __LINE__);
    }
    if (hipMemsetAsync(vram_kernarg_, 0, kernarg_bytes, copy_stream_) != hipSuccess ||
        hipMemsetAsync(output_dummy_, 0, 16u * sizeof(uint32_t), copy_stream_) != hipSuccess ||
        hipMemsetAsync(timestamps_dummy_, 0, 64u * sizeof(uint64_t), copy_stream_) != hipSuccess ||
        hipMemsetAsync(chain_counter_, 0, 2u * sizeof(uint64_t), copy_stream_) != hipSuccess ||
        hipMemsetAsync(completions_, 0,
                       spec.completion_count * sizeof(GpuMcuDeviceCompletion),
                       copy_stream_) != hipSuccess ||
        hipMemsetAsync(device_run_ctx_, 0, sizeof(GpuMcuFsmRunContext),
                       copy_stream_) != hipSuccess) {
        return Status::hip_error("hipMemsetAsync(mcu session tables)", "init failed",
                                 __FILE__, __LINE__);
    }
    std::memset(signals_host_, 0, 8u * sizeof(uint32_t));
    return Status::make_ok();
}

Status GpuMcuPersistentSession::upload_tables(
    const McuPtrArg* h_ptrs, std::size_t ptr_count,
    const McuPlanNode* h_plan, std::size_t node_count,
    const McuKernelVariantDesc* h_vars, std::size_t var_count,
    const GpuMcuRetainedPacket* h_ret, std::size_t ret_count,
    const McuKernargSourceDesc* h_srcs, std::size_t src_count,
    const McuRuntimeNodeBinding* h_bind, std::size_t bind_count) {
    if (!h_ptrs || !h_plan || !h_vars || !h_ret || !h_srcs || !h_bind ||
        stream_failed_ || !ptr_args_ || ptr_count != table_spec_.ptr_slots || node_count != table_spec_.plan_nodes ||
        var_count != table_spec_.variant_count || ret_count != var_count ||
        src_count != node_count || bind_count != node_count || controller_.fsm().launched()) {
        return Status::invalid_argument("invalid GPU-MCU session table upload", __FILE__, __LINE__);
    }
    for (std::size_t i = 0u; i < var_count; ++i) {
        const auto& v = h_vars[i];
        if (aql_kernarg_slot_stride(v.kernarg_size) > table_spec_.kernarg_slot_stride ||
            (v.packet.at32.x == 0u && v.packet.at32.y == 0u) ||
            std::memcmp(&v.packet, &h_ret[i], sizeof(v.packet)) != 0) {
            return Status::invalid_argument("invalid GPU-MCU variant or retained packet",
                                            __FILE__, __LINE__);
        }
    }
    for (std::size_t i = 0u; i < node_count; ++i) {
        const auto& n = h_plan[i];
        if ((n.flags & kMcuNodeChainCapable) != 0u && n.variant_id < var_count &&
            aql_kernarg_slot_stride(h_vars[n.variant_id].kernarg_size) > kMcuChainRecOffset) {
            return Status::invalid_argument("invalid GPU-MCU chained variant kernarg size",
                                            __FILE__, __LINE__);
        }
    }
    if (hipMemcpyAsync(ptr_args_, h_ptrs, ptr_count * sizeof(McuPtrArg),
                       hipMemcpyHostToDevice, copy_stream_) != hipSuccess ||
        hipMemcpyAsync(plan_, h_plan, node_count * sizeof(McuPlanNode),
                       hipMemcpyHostToDevice, copy_stream_) != hipSuccess ||
        hipMemcpyAsync(variants_, h_vars, var_count * sizeof(McuKernelVariantDesc),
                       hipMemcpyHostToDevice, copy_stream_) != hipSuccess ||
        hipMemcpyAsync(retained_, h_ret, ret_count * sizeof(GpuMcuRetainedPacket),
                       hipMemcpyHostToDevice, copy_stream_) != hipSuccess ||
        hipMemcpyAsync(sources_, h_srcs, src_count * sizeof(McuKernargSourceDesc),
                       hipMemcpyHostToDevice, copy_stream_) != hipSuccess ||
        hipMemcpyAsync(bindings_, h_bind, bind_count * sizeof(McuRuntimeNodeBinding),
                       hipMemcpyHostToDevice, copy_stream_) != hipSuccess) {
        if (const auto st = wait_stream(copy_stream_, 10000u); !st.ok()) return st;
        return Status::hip_error("hipMemcpyAsync(mcu session tables)", "upload failed",
                                 __FILE__, __LINE__);
    }
    if (const Status wait_st = wait_stream(copy_stream_, 10000u); !wait_st.ok()) {
        return wait_st;
    }
    return Status::make_ok();
}

Status GpuMcuPersistentSession::upload_variant_slot(
    uint32_t variant_id,
    const McuKernelVariantDesc& var,
    const GpuMcuRetainedPacket& ret) {
    if (stream_failed_ || !variants_ || !retained_ || variant_id >= table_spec_.variant_count ||
        aql_kernarg_slot_stride(var.kernarg_size) > table_spec_.kernarg_slot_stride ||
        (var.packet.at32.x == 0u && var.packet.at32.y == 0u) ||
        std::memcmp(&var.packet, &ret, sizeof(var.packet)) != 0) {
        return Status::invalid_argument("invalid GPU-MCU variant slot upload", __FILE__, __LINE__);
    }
    if (hipMemcpyAsync(variants_ + variant_id, &var, sizeof(McuKernelVariantDesc),
                       hipMemcpyHostToDevice, copy_stream_) != hipSuccess ||
        hipMemcpyAsync(retained_ + variant_id, &ret, sizeof(GpuMcuRetainedPacket),
                       hipMemcpyHostToDevice, copy_stream_) != hipSuccess) {
        if (const auto st = wait_stream(copy_stream_, 10000u); !st.ok()) return st;
        return Status::hip_error("hipMemcpyAsync(mcu variant slot)", "upload failed",
                                 __FILE__, __LINE__);
    }
    return wait_stream(copy_stream_, 10000u);
}

Status GpuMcuPersistentSession::upload_plan_slice(
    uint32_t pc_begin,
    const McuPlanNode* h_plan,
    const McuKernargSourceDesc* h_srcs,
    const McuRuntimeNodeBinding* h_bind,
    std::size_t count) {
    if (stream_failed_ || !plan_ || !sources_ || !bindings_ || !h_plan || !h_srcs || !h_bind ||
        count == 0u || pc_begin > table_spec_.plan_nodes ||
        count > table_spec_.plan_nodes - pc_begin) {
        return Status::invalid_argument("invalid GPU-MCU plan slice upload", __FILE__, __LINE__);
    }
    if (hipMemcpyAsync(plan_ + pc_begin, h_plan, count * sizeof(McuPlanNode),
                       hipMemcpyHostToDevice, copy_stream_) != hipSuccess ||
        hipMemcpyAsync(sources_ + pc_begin, h_srcs, count * sizeof(McuKernargSourceDesc),
                       hipMemcpyHostToDevice, copy_stream_) != hipSuccess ||
        hipMemcpyAsync(bindings_ + pc_begin, h_bind, count * sizeof(McuRuntimeNodeBinding),
                       hipMemcpyHostToDevice, copy_stream_) != hipSuccess) {
        if (const auto st = wait_stream(copy_stream_, 10000u); !st.ok()) return st;
        return Status::hip_error("hipMemcpyAsync(mcu plan slice)", "upload failed",
                                 __FILE__, __LINE__);
    }
    return wait_stream(copy_stream_, 10000u);
}

Status GpuMcuPersistentSession::create_and_configure_fsm(const GpuMcuSessionFsmSpec& spec) {
    if (spec.variant_count > table_spec_.variant_count || !variants_ || stream_failed_) {
        return Status::invalid_argument("invalid GPU-MCU session variants", __FILE__, __LINE__);
    }
    auto f = GpuMcuFsm::create_aql(device_, substrate_.partition.hsa_control_cu_mask_view());
    if (!f.ok()) return f.status();

    const uint32_t var_count = spec.variant_count != 0u ? spec.variant_count : table_spec_.variant_count;
    GpuMcuFsmConfig cfg{};
    cfg.queue = substrate_.queue.device_queue_view();
    cfg.plan = plan_;
    cfg.node_count = table_spec_.plan_nodes;
    cfg.plan_id = spec.plan_id;
    cfg.variants = variants_;
    cfg.variant_count = var_count;
    cfg.runtime_node_bindings = bindings_;
    cfg.runtime_node_binding_count = table_spec_.plan_nodes;
    cfg.kernarg_sources = sources_;
    cfg.kernarg_source_count = table_spec_.plan_nodes;
    cfg.retained = retained_;
    cfg.retained_count = var_count;
    cfg.kernarg_base = reinterpret_cast<uint64_t>(vram_kernarg_);
    cfg.kernarg_slot_stride = table_spec_.kernarg_slot_stride;
    cfg.kernarg_slot_count = table_spec_.kernarg_slots;
    cfg.completions = completions_;
    cfg.completion_count = table_spec_.completion_count;
    cfg.output_base = reinterpret_cast<uint64_t>(output_dummy_);
    cfg.timestamps_base = reinterpret_cast<uint64_t>(timestamps_dummy_);
    cfg.template_source = spec.template_source;
    cfg.lds_budget_bytes = spec.lds_budget_bytes;
    cfg.barrier = 1u;
    cfg.prepared_enabled = 1u;
    cfg.idle_sleep = 1u;
    cfg.chain_enabled = 1u;
    cfg.chain_counter = chain_counter_;
    cfg.chain_max_rows = spec.chain_max_rows;
    cfg.active_rows = 1u;
    cfg.queue_ahead_depth = spec.queue_ahead_depth;
    cfg.doorbell_mode = static_cast<uint32_t>(McuDoorbellMode::coalesce);
    cfg.doorbell_batch = spec.doorbell_batch;
    cfg.start_signal = signals_dev_ + 0;
    cfg.done_signal = signals_dev_ + 1;
    cfg.result_code = signals_dev_ + 2;
    cfg.external_active_rows = signals_dev_ + 3;
    cfg.external_pc_range = signals_dev_ + 4;
    cfg.device_run_ctx = device_run_ctx_;
    cfg.external_signal_agent_scope = 0u;

    GpuMcuFsm created = f.release();
    if (const Status st = created.configure(cfg); !st.ok()) {
        (void)created.shutdown(&substrate_.queue);
        return st;
    }
    std::atomic<uint32_t>* counter = spec.active_fsms != nullptr ? spec.active_fsms : &local_active_fsms_;
    if (const Status st = controller_.attach(
            std::move(created), counter, spec.max_resident_fsms, &substrate_.queue);
        !st.ok()) {
        return st;
    }
    return Status::make_ok();
}

Status GpuMcuPersistentSession::ensure_started(hipStream_t reset_stream, bool* started_now) {
    if (started_now != nullptr) *started_now = false;
    auto& f = controller_.fsm();
    if (stream_failed_ || substrate_.worker_stop_failed || !f.valid() || f.poisoned() || f.stop_failed()) {
        return Status::invalid_state("GPU-MCU persistent session unavailable",
                                     __FILE__, __LINE__);
    }
    if (controller_.counted()) {
        if (f.running()) return Status::make_ok();
        return Status::invalid_state("GPU-MCU persistent FSM is not running",
                                     __FILE__, __LINE__);
    }
    if (f.launched()) {
        return Status::invalid_state("GPU-MCU persistent FSM already launched",
                                     __FILE__, __LINE__);
    }
    if (f.external_epoch_seen() != host_epoch_) {
        return Status::invalid_state("GPU-MCU persistent FSM external epoch diverged",
                                     __FILE__, __LINE__);
    }
    std::atomic_ref<uint32_t>(signals_host_[0]).store(host_epoch_, std::memory_order_relaxed);
    std::atomic_ref<uint32_t>(signals_host_[1]).store(host_epoch_, std::memory_order_relaxed);
    for (uint32_t i = 2u; i < 8u; ++i) {
        std::atomic_ref<uint32_t>(signals_host_[i]).store(0u, std::memory_order_relaxed);
    }
    std::atomic_thread_fence(std::memory_order_release);

    hipStream_t st_stream = reset_stream != nullptr ? reset_stream : copy_stream_;
    if (hipMemsetAsync(chain_counter_, 0, 2u * sizeof(uint64_t), st_stream) != hipSuccess ||
        hipMemsetAsync(completions_, 0,
                       table_spec_.completion_count * sizeof(GpuMcuDeviceCompletion),
                       st_stream) != hipSuccess ||
        hipMemsetAsync(device_run_ctx_, 0, sizeof(GpuMcuFsmRunContext), st_stream) != hipSuccess) {
        if (const auto st = wait_stream(st_stream, 10000u); !st.ok()) return st;
        return Status::hip_error("hipMemsetAsync(mcu session reset)", "reset failed",
                                 __FILE__, __LINE__);
    }
    if (const Status wait_st = wait_stream(st_stream, 10000u); !wait_st.ok()) {
        return wait_st;
    }
    // 停止したワーカーキューを再利用する前に、制御 CTA が常駐していない
    // 状態でシステムバリアの完了と退役を確認する。未完了のまま世代を進めない。
    if (host_epoch_ != 0u || needs_post_start_kick_) {
        if (const Status ready = substrate_.queue.drain_after_producer_stop(1000u); !ready.ok()) {
            substrate_.worker_stop_failed = true;
            return ready;
        }
    }
    const Status st = controller_.start_resident(&substrate_.queue);
    if (!st.ok()) return st;
    needs_post_start_kick_ = true;
    if (started_now != nullptr) *started_now = true;
    return Status::make_ok();
}

Status GpuMcuPersistentSession::wait_epoch_done(
    uint32_t epoch,
    uint32_t timeout_ms,
    uint32_t* out_kicks) noexcept {
    if (signals_host_ == nullptr) {
        return Status::invalid_state("GPU-MCU persistent session signals uninitialized",
                                     __FILE__, __LINE__);
    }
    struct WaitCtx {
        uint32_t* done_ptr;
        GpuMcuAqlQueue* queue;
    } ctx{signals_host_ + 1u, &substrate_.queue};
    GpuMcuEpochWaitOps ops{};
    ops.load_done = [](void* p) noexcept -> uint32_t {
        auto* c = static_cast<WaitCtx*>(p);
        return std::atomic_ref<uint32_t>(*c->done_ptr).load(std::memory_order_acquire);
    };
    ops.load_read_index = [](void* p) noexcept -> uint64_t {
        return static_cast<WaitCtx*>(p)->queue->host_consumed_index();
    };
    ops.load_write_index = [](void* p) noexcept -> uint64_t {
        return static_cast<WaitCtx*>(p)->queue->host_queued_index();
    };
    ops.ring_doorbell = [](void* p, uint64_t expected) noexcept {
        return static_cast<WaitCtx*>(p)->queue->ring_host_doorbell_if_pending(expected);
    };
    ops.user_data = &ctx;
    ops.initial_kick_delay_us = 250000u;
    ops.retry_kick_interval_us = 250000u;
    ops.mid_epoch_kick_delay_us = 250000u;
    uint32_t kicks = 0u;
    const Status st = gpu_mcu_wait_epoch_done_with_ops(epoch, timeout_ms, ops, &kicks);
    host_doorbell_kicks_ += kicks;
    if (out_kicks != nullptr) *out_kicks = kicks;
    if (st.ok()) {
        needs_post_start_kick_ = false;
    }
    return st;
}

Status GpuMcuPersistentSession::stop_resident() noexcept {
    if (substrate_.worker_stop_failed) {
        return Status::invalid_state("GPU-MCU workers previously failed to stop",
                                     __FILE__, __LINE__);
    }
    return controller_.stop_resident(&substrate_.queue);
}

uint32_t GpuMcuPersistentSession::next_epoch() noexcept {
    host_epoch_ = gpu_mcu_next_nonzero_generation(host_epoch_);
    controller_.seed_generation(host_epoch_);
    return host_epoch_;
}

Status GpuMcuPersistentSession::stop_and_drain_for_shutdown() noexcept {
    Status first = Status::make_ok();
    auto note = [&](Status s) {
        if (!s.ok() && first.ok()) first = s;
    };
    if (controller_.fsm().valid()) {
        note(controller_.shutdown(&substrate_.queue));
        if (controller_.fsm().valid()) return first;
    }
    note(substrate_.drain_and_shutdown_queue());
    if (stream_failed_) {
        note(Status::invalid_state("GPU-MCU transfer completion unknown; retaining buffers",
                                   __FILE__, __LINE__));
    }
    return first;
}

Status GpuMcuPersistentSession::release_resources() noexcept {
    if (!safe_to_free()) {
        return Status::invalid_state("GPU-MCU session stop failed; retaining GPU resources",
                                     __FILE__, __LINE__);
    }
    Status first = Status::make_ok();
    auto note = [&](Status s) {
        if (!s.ok() && first.ok()) first = s;
    };
    note(stream_wait_.reset());
    if (copy_stream_ != nullptr) {
        if (hipStreamDestroy(copy_stream_) != hipSuccess) {
            note(Status::hip_error("hipStreamDestroy(mcu session)", "destroy failed",
                                   __FILE__, __LINE__));
        }
        copy_stream_ = nullptr;
    }
    auto free_dev = [&](auto*& p) {
        if (p != nullptr) {
            if (hipFree(p) != hipSuccess) {
                note(Status::hip_error("hipFree(mcu session)", "free failed",
                                       __FILE__, __LINE__));
            }
            p = nullptr;
        }
    };
    free_dev(vram_kernarg_);
    free_dev(output_dummy_);
    free_dev(timestamps_dummy_);
    free_dev(chain_counter_);
    free_dev(completions_);
    free_dev(plan_);
    free_dev(variants_);
    free_dev(retained_);
    free_dev(sources_);
    free_dev(bindings_);
    free_dev(ptr_args_);
    free_dev(device_run_ctx_);
    if (signals_host_ != nullptr) {
        if (hipHostFree(signals_host_) != hipSuccess) {
            note(Status::hip_error("hipHostFree(mcu session signals)", "free failed",
                                   __FILE__, __LINE__));
        }
        signals_host_ = nullptr;
        signals_dev_ = nullptr;
    }
    note(substrate_.partition.shutdown());
    substrate_.selection = GpuMcuWorkerSelection{};
    host_epoch_ = 0u;
    needs_post_start_kick_ = false;
    host_doorbell_kicks_ = 0u;
    device_ = -1;
    return first;
}

Status GpuMcuPersistentSession::shutdown() noexcept {
    Status first = stop_and_drain_for_shutdown();
    if (!safe_to_free()) return first;
    const Status rel = release_resources();
    return first.ok() ? rel : first;
}

}
