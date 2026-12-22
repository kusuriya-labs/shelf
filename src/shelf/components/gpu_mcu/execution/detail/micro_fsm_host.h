namespace {
std::atomic<uint64_t> g_gpu_mcu_fsm_aql_create_count{0u};
}

uint64_t GpuMcuFsm::aql_create_count() noexcept {
    return g_gpu_mcu_fsm_aql_create_count.load(std::memory_order_relaxed);
}

GpuMcuFsm::~GpuMcuFsm() noexcept {
    if (!shutdown().ok() && launched_) {
        control_queue_.impl_ = nullptr;
        control_code_.impl_ = nullptr;
    }
}

GpuMcuFsm::GpuMcuFsm(GpuMcuFsm&& other) noexcept { move_from(other); }

GpuMcuFsm& GpuMcuFsm::operator=(GpuMcuFsm&& other) noexcept {
    if (this != &other) {
        if (!shutdown().ok() && valid()) return *this;
        move_from(other);
    }
    return *this;
}

void GpuMcuFsm::move_from(GpuMcuFsm& other) noexcept {
    device_ = other.device_;
    host_allocation_ = other.host_allocation_;
    host_state_ = other.host_state_;
    device_state_ = other.device_state_;
    control_stream_ = other.control_stream_;
    control_queue_ = std::move(other.control_queue_);
    control_code_ = std::move(other.control_code_);
    control_kernarg_ = other.control_kernarg_;
    use_aql_launch_ = other.use_aql_launch_;
    lds_bytes_ = other.lds_bytes_;
    requested_runs_ = other.requested_runs_;
    launched_ = other.launched_;
    poisoned_ = other.poisoned_;
    host_ops_ = other.host_ops_;
    has_host_ops_ = other.has_host_ops_;
    stop_failed_ = other.stop_failed_;
    other.device_ = -1;
    other.host_allocation_ = nullptr;
    other.host_state_ = nullptr;
    other.device_state_ = nullptr;
    other.control_stream_ = nullptr;
    other.control_kernarg_ = GpuMcuKernargRegion{};
    other.use_aql_launch_ = false;
    other.lds_bytes_ = 0;
    other.requested_runs_ = 0;
    other.launched_ = false;
    other.poisoned_ = false;
    other.host_ops_ = GpuMcuFsmHostOps{};
    other.has_host_ops_ = false;
    other.stop_failed_ = false;
}

Result<std::size_t> GpuMcuFsm::kernel_local_bytes() {
    hipFuncAttributes attr{};
    const hipError_t err =
        hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(gpu_mcu_fsm_kernel));
    if (err != hipSuccess) {
        return Status::hip_error("hipFuncGetAttributes(gpu_mcu_fsm_kernel)",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    return attr.localSizeBytes;
}

Result<GpuMcuFsm> GpuMcuFsm::create(int device, hipStream_t control_stream) {
    if (device < 0) {
        return Status::invalid_argument("device must be >= 0", __FILE__, __LINE__);
    }
    if (control_stream == nullptr) {
        return Status::invalid_argument("control stream must not be null",
                                        __FILE__, __LINE__);
    }
    void* host = nullptr;
    if (hipHostMalloc(&host, sizeof(GpuMcuFsmState),
                      hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess) {
        return Status::hip_error("hipHostMalloc(fsm state)", "allocation failed",
                                 __FILE__, __LINE__);
    }
    void* dev = nullptr;
    if (hipHostGetDevicePointer(&dev, host, 0) != hipSuccess) {
        (void)hipFreeHost(host);
        return Status::hip_error("hipHostGetDevicePointer(fsm state)",
                                 "mapping failed", __FILE__, __LINE__);
    }
    auto* host_state = static_cast<GpuMcuFsmState*>(host);
    *host_state = GpuMcuFsmState{};

    GpuMcuFsm out;
    out.device_ = device;
    out.host_allocation_ = host;
    out.host_state_ = host_state;
    out.device_state_ = static_cast<GpuMcuFsmState*>(dev);
    out.control_stream_ = control_stream;
    out.use_aql_launch_ = false;
    return out;
}

Result<GpuMcuFsm> GpuMcuFsm::create_aql(int device, AqlCuMaskView control_cu_mask) {
    if (device < 0) {
        return Status::invalid_argument("device must be >= 0", __FILE__, __LINE__);
    }
    auto q_res = GpuMcuAqlQueue::create_with_mask(
        device, AqlQueueOwner::Host, 64u, control_cu_mask, AqlQueuePriority::High);
    if (!q_res.ok()) return q_res.status();
    auto q = q_res.release();

    const GpuMcuWorkerImage img = gpu_mcu_fsm_kernel_image();
    auto c_res = GpuMcuAqlCodeObject::load_memory(
        q, img.data, img.bytes, kGpuMcuFsmKernelSymbol);
    if (!c_res.ok()) return c_res.status();
    auto code = c_res.release();

    const std::size_t ka_bytes = std::max<std::size_t>(
        aql_kernarg_slot_stride(code.metadata().kernarg_segment_size), 64u);
    auto ka_res = q.allocate_kernarg(ka_bytes, 1u);
    if (!ka_res.ok()) return ka_res.status();
    const GpuMcuKernargRegion ka = ka_res.release();

    void* host = nullptr;
    if (hipHostMalloc(&host, sizeof(GpuMcuFsmState),
                      hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess) {
        return Status::hip_error("hipHostMalloc(fsm state)", "allocation failed",
                                 __FILE__, __LINE__);
    }
    void* dev = nullptr;
    if (hipHostGetDevicePointer(&dev, host, 0) != hipSuccess) {
        (void)hipFreeHost(host);
        return Status::hip_error("hipHostGetDevicePointer(fsm state)",
                                 "mapping failed", __FILE__, __LINE__);
    }
    auto* host_state = static_cast<GpuMcuFsmState*>(host);
    *host_state = GpuMcuFsmState{};

    GpuMcuFsm out;
    out.device_ = device;
    out.host_allocation_ = host;
    out.host_state_ = host_state;
    out.device_state_ = static_cast<GpuMcuFsmState*>(dev);
    out.control_stream_ = nullptr;
    out.control_queue_ = std::move(q);
    out.control_code_ = std::move(code);
    out.control_kernarg_ = ka;
    out.use_aql_launch_ = true;
    g_gpu_mcu_fsm_aql_create_count.fetch_add(1u, std::memory_order_relaxed);
    return out;
}

Result<GpuMcuFsm> GpuMcuFsm::create_with_ops(int device, bool use_aql_launch,
                                             const GpuMcuFsmHostOps& ops) {
    if (device < 0) {
        return Status::invalid_argument("device must be >= 0", __FILE__, __LINE__);
    }
    if (ops.alloc_state == nullptr || ops.free_state == nullptr ||
        ops.read_device_table == nullptr || ops.query_shared_mem_per_block == nullptr ||
        ops.launch_control == nullptr || ops.drain_control == nullptr ||
        ops.shutdown_control == nullptr) {
        return Status::invalid_argument("incomplete fsm host ops", __FILE__, __LINE__);
    }
    GpuMcuFsmState* dev = nullptr;
    auto alloc_res = ops.alloc_state(ops.user_data, &dev);
    if (!alloc_res.ok()) return alloc_res.status();
    GpuMcuFsmState* host_state = alloc_res.release();
    if (host_state == nullptr) {
        return Status::invalid_state("null host state from ops", __FILE__, __LINE__);
    }
    *host_state = GpuMcuFsmState{};

    GpuMcuFsm out;
    out.device_ = device;
    out.host_allocation_ = host_state;
    out.host_state_ = host_state;
    out.device_state_ = dev != nullptr ? dev : host_state;
    out.control_stream_ = nullptr;
    out.use_aql_launch_ = use_aql_launch;
    out.host_ops_ = ops;
    out.has_host_ops_ = true;
    if (use_aql_launch) {
        g_gpu_mcu_fsm_aql_create_count.fetch_add(1u, std::memory_order_relaxed);
    }
    return out;
}

Status GpuMcuFsm::configure(const GpuMcuFsmConfig& config) {
    if (host_state_ == nullptr) {
        return Status::invalid_state("fsm not created", __FILE__, __LINE__);
    }
    if (launched_) {
        return Status::invalid_state("fsm already started", __FILE__, __LINE__);
    }
    if (poisoned_) {
        return Status::invalid_state("fsm is poisoned", __FILE__, __LINE__);
    }
    if (config.node_count == 0u || config.node_count > kMcuMaxNodes) {
        return Status::invalid_argument("invalid node count", __FILE__, __LINE__);
    }
    if (config.variant_count == 0u || config.variant_count > kMcuMaxVariants) {
        return Status::invalid_argument("invalid variant count", __FILE__, __LINE__);
    }
    if (config.completion_count == 0u ||
        config.completion_count > kMcuMaxCompletionSlots) {
        return Status::invalid_argument("invalid completion count", __FILE__,
                                        __LINE__);
    }
    if (config.kernarg_slot_count == 0u ||
        config.kernarg_slot_count > kMcuMaxKernargSlots) {
        return Status::invalid_argument("invalid kernarg slot count", __FILE__,
                                        __LINE__);
    }
    if (config.timing_count > kMcuMaxTiming) {
        return Status::invalid_argument("invalid timing count", __FILE__, __LINE__);
    }
    if (config.debug_record_count > kMcuMaxDebugRecords) {
        return Status::invalid_argument("invalid debug record count", __FILE__,
                                        __LINE__);
    }
    if (config.queue.size == 0u || config.queue.ring_base == nullptr ||
        config.queue.read_index == nullptr || config.queue.write_index == nullptr ||
        (config.queue.doorbell_handle == 0u && config.queue.hw_doorbell_addr == 0u) ||
        config.queue_ahead_depth > config.queue.size) {
        return Status::invalid_argument("invalid MCU queue or depth", __FILE__, __LINE__);
    }
    if (config.doorbell_mode >
        static_cast<uint32_t>(McuDoorbellMode::first_only)) {
        return Status::invalid_argument("invalid doorbell mode", __FILE__,
                                        __LINE__);
    }
    if (config.plan == nullptr || config.variants == nullptr ||
        config.retained == nullptr || config.completions == nullptr) {
        return Status::invalid_argument("null fsm table", __FILE__, __LINE__);
    }
    if (config.kernarg_source_count > kMcuMaxNodes) {
        return Status::invalid_argument("invalid kernarg source count", __FILE__,
                                        __LINE__);
    }
    if (config.kernarg_source_count != 0u &&
        config.kernarg_sources == nullptr) {
        return Status::invalid_argument("null kernarg source table", __FILE__,
                                        __LINE__);
    }
    if (config.moe_rule_count != 0u) {
        if (config.moe_rules == nullptr) {
            return Status::invalid_argument("null moe dynamic rule table", __FILE__,
                                            __LINE__);
        }
        if (config.runtime_node_bindings == nullptr ||
            config.runtime_node_binding_count == 0u) {
            return Status::invalid_argument(
                "moe dynamic rules require runtime_node_bindings", __FILE__,
                __LINE__);
        }
    }
    std::vector<McuKernargSourceDesc> sources(config.kernarg_source_count);
    std::vector<McuKernelVariantDesc> variants(config.variant_count);
    std::vector<McuPlanNode> nodes(config.node_count);
    const auto read_table = [this](auto& host, const auto* device) {
        if (host.empty()) return true;
        if (has_host_ops_) {
            return host_ops_.read_device_table(
                host_ops_.user_data, host.data(), device,
                host.size() * sizeof(*device)).ok();
        }
        return hipMemcpy(host.data(), device, host.size() * sizeof(*device),
                         hipMemcpyDefault) == hipSuccess;
    };
    if (!read_table(sources, config.kernarg_sources) || !read_table(variants, config.variants) ||
        !read_table(nodes, config.plan)) {
        return Status::hip_error("hipMemcpy(MCU tables)", "readback failed", __FILE__, __LINE__);
    }
    for (uint32_t i = 0; i < config.kernarg_source_count; ++i) {
        const McuKernargSourceDesc& source = sources[i];
        if ((source.flags & ~(kMcuKernargSourcePrepared |
                              kMcuKernargSourceSupervisorProbe)) != 0u) {
            return Status::invalid_argument("unknown kernarg source flags",
                                            __FILE__, __LINE__);
        }
        if ((source.flags & kMcuKernargSourcePrepared) != 0u &&
            (source.source == 0ull || source.explicit_args_bytes == 0u)) {
            return Status::invalid_argument("incomplete prepared kernarg source",
                                            __FILE__, __LINE__);
        }
        if ((source.flags & kMcuKernargSourceSupervisorProbe) != 0u &&
            source.source != 0ull) {
            return Status::invalid_argument("supervisor probe source must be empty",
                                            __FILE__, __LINE__);
        }
    }

    for (uint32_t i = 0; i < config.variant_count; ++i) {
        const McuKernelVariantDesc& v = variants[i];
        if (v.hidden_args_policy >
            static_cast<uint32_t>(AqlHiddenArgsPolicy::Required)) {
            return Status::invalid_argument("invalid hidden args policy", __FILE__,
                                            __LINE__);
        }
        if (config.kernarg_slot_stride != 0u &&
            config.kernarg_slot_stride <
                aql_kernarg_slot_stride(v.kernarg_size)) {
            return Status::invalid_state(
                "kernarg slot stride does not cover a variant segment", __FILE__,
                __LINE__);
        }
        if (config.chain_enabled != 0u &&
            aql_kernarg_slot_stride(v.kernarg_size) > kMcuChainRecOffset) {
            return Status::invalid_state(
                "variant kernarg+metadata overlaps kMcuChainRecOffset",
                __FILE__, __LINE__);
        }
    }
    if (config.chain_enabled != 0u) {
        if (config.chain_counter == nullptr) {
            return Status::invalid_argument(
                "chain_enabled requires non-null chain_counter", __FILE__,
                __LINE__);
        }
        if (config.kernarg_slot_stride <
            static_cast<uint64_t>(kMcuChainRecOffset) + sizeof(McuChainRec)) {
            return Status::invalid_state(
                "kernarg slot stride does not cover McuChainRec tail",
                __FILE__, __LINE__);
        }
    }
    for (uint32_t i = 0; i < config.node_count; ++i) {
        const McuPlanNode& node = nodes[i];
        if ((node.flags & (kMcuNodeSyncChain | kMcuNodeInWgpRouter)) != 0u &&
            node.input_slot >= config.moe_rule_count) {
            return Status::invalid_argument(
                "sync chain node rule index exceeds moe_rule_count", __FILE__,
                __LINE__);
        }
        if (node.variant_id >= config.variant_count) continue;
        const McuKernelVariantDesc& v = variants[node.variant_id];
        if (static_cast<AqlHiddenArgsPolicy>(v.hidden_args_policy) !=
            AqlHiddenArgsPolicy::Required) {
            continue;
        }
        const McuKernargSourceDesc* source =
            config.kernarg_sources != nullptr && i < config.kernarg_source_count
                ? &sources[i]
                : nullptr;
        const std::size_t explicit_bytes =
            source != nullptr ? source->explicit_args_bytes : 0u;
        if (explicit_bytes == 0u ||
            !aql_hidden_args_fits(explicit_bytes, v.kernarg_size)) {
            return Status::invalid_state(
                "kernarg source does not cover the required hidden args",
                __FILE__, __LINE__);
        }
    }
    if (config.retained_count < config.variant_count) {
        return Status::invalid_argument("retained table smaller than variants",
                                        __FILE__, __LINE__);
    }
    if (config.template_source != 0u) {
        const uint64_t needed =
            static_cast<uint64_t>(config.retained_count) *
            sizeof(GpuMcuRetainedPacket);
        if (needed > config.lds_budget_bytes) {
            return Status::invalid_state(
                "retained templates exceed the LDS budget", __FILE__, __LINE__);
        }
    }
    std::size_t shared_mem_per_block = 0u;
    if (has_host_ops_) {
        auto shmem_res = host_ops_.query_shared_mem_per_block(host_ops_.user_data, device_);
        if (!shmem_res.ok()) return shmem_res.status();
        shared_mem_per_block = shmem_res.value();
    } else {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, device_) != hipSuccess) {
            return Status::hip_error("hipGetDeviceProperties", "query failed",
                                     __FILE__, __LINE__);
        }
        shared_mem_per_block = prop.sharedMemPerBlock;
    }
    if (config.lds_budget_bytes > shared_mem_per_block) {
        return Status::invalid_argument("LDS budget exceeds device limit",
                                        __FILE__, __LINE__);
    }

    auto* s = host_state_;
    s->queue = config.queue;
    s->plan = config.plan;
    s->node_count = config.node_count;
    s->plan_id = config.plan_id;
    s->variants = config.variants;
    s->variant_count = config.variant_count;
    s->runtime_node_bindings = config.runtime_node_bindings;
    s->runtime_node_binding_count = config.runtime_node_binding_count;
    s->attention_paths = config.attention_paths;
    s->attention_path_count = config.attention_path_count;
    s->kernarg_sources = config.kernarg_sources;
    s->kernarg_source_count = config.kernarg_source_count;
    s->moe_rules = config.moe_rules;
    s->moe_rule_count = config.moe_rule_count;
    s->external_start_signal = config.start_signal;
    s->external_done_signal = config.done_signal;
    s->external_result_code = config.result_code;
    s->external_active_rows = config.external_active_rows;
    s->external_pc_range = config.external_pc_range;
    s->layer_schedule = config.layer_schedule;
    s->layer_schedule_count = config.layer_schedule_count;
    s->external_layer_count = config.external_layer_count;
    s->device_run_ctx = config.device_run_ctx;
    s->external_signal_agent_scope = config.external_signal_agent_scope;
    s->log_base = config.log_base;
    s->log_head = 0u;
    s->log_enabled = config.log_base != 0ull ? 1u : 0u;
    s->kernarg_base = config.kernarg_base;
    s->kernarg_slot_stride = config.kernarg_slot_stride;
    s->kernarg_slot_count = config.kernarg_slot_count != 0u
                                ? config.kernarg_slot_count
                                : config.node_count;
    s->completions = config.completions;
    s->completion_count = config.completion_count;
    s->output_base = config.output_base;
    s->timestamps_base = config.timestamps_base;
    s->retained_vram = const_cast<GpuMcuRetainedPacket*>(config.retained);
    s->retained_count = config.retained_count;
    s->template_source = config.template_source;
    s->copy_lanes = config.copy_lanes;
    s->lds_budget_bytes = config.lds_budget_bytes;
    s->barrier = config.barrier;
    s->prepared_enabled = config.prepared_enabled;
    s->idle_sleep = config.idle_sleep;
    s->chain_enabled = config.chain_enabled;
    s->chain_counter = config.chain_counter;
    s->chain_max_rows = config.chain_max_rows != 0u ? config.chain_max_rows
                                                    : kMcuChainDefaultMaxRows;
    s->active_rows = config.active_rows != 0u ? config.active_rows : 1u;
    s->timing = config.timing;
    s->timing_count = config.timing_count;
    s->queue_ahead_depth = config.queue_ahead_depth;
    s->doorbell_batch = config.doorbell_batch != 0u ? config.doorbell_batch : 1u;
    s->doorbell_mode = config.doorbell_mode;
    s->issue_wait_running = config.issue_wait_running;
    s->debug_records = config.debug_records;
    s->debug_record_count = config.debug_record_count;
    lds_bytes_ = config.template_source != 0u ? config.lds_budget_bytes : 0u;
    return Status::make_ok();
}

Status GpuMcuFsm::start() {
    using verified::FsmPhase;
    const auto phase = host_state_ == nullptr ? FsmPhase::uninitialized
                     : launched_ ? FsmPhase::running
                     : poisoned_ ? FsmPhase::poisoned : FsmPhase::initialized_idle;
    FsmPhase next{};
    if (!verified::fsmPhaseStep(phase, verified::FsmAction::begin_start, next) ||
        next != FsmPhase::starting) {
        const char* reason = host_state_ == nullptr ? "fsm not created"
                           : launched_ ? "fsm already started" : "fsm is poisoned";
        return Status::invalid_state(reason, __FILE__, __LINE__);
    }
    auto* s = host_state_;
    std::atomic_ref<uint32_t>(s->stop_requested).store(0u, std::memory_order_relaxed);
    std::atomic_ref<uint32_t>(s->started).store(0u, std::memory_order_relaxed);
    s->supervisor = static_cast<uint32_t>(McuSupervisorState::boot);
    s->reserved_ctrl = 0u;
    s->run_request = 0u;
    s->heartbeat = 0u;
    s->iterations = 0u;
    s->plans_started = 0u;
    s->dispatches_committed = 0u;
    s->completions_observed = 0u;
    s->fault_code = 0u;
    s->fault_pc = 0u;
    s->fault_variant = 0u;
    s->fault_generation = 0u;
    s->region_start_ts = 0u;
    s->region_end_ts = 0u;
    s->sync_wait_ticks = 0u;
    s->append_ahead_count = 0u;
    s->queue_empty_count = 0u;
    s->mid_region_queue_empty_count = 0u;
    s->backpressure_wait_count = 0u;
    s->refill_count = 0u;
    s->doorbell_count = 0u;
    s->max_ahead = 0u;
    s->wrap_count = 0u;
    s->log_head = 0u;
    s->run_ctx = GpuMcuFsmRunContext{};
    host_state_->stop_barrier_signal_handle = 0u;
    host_state_->stop_barrier_target = 0u;
    host_state_->stop_barrier_submitted = 0u;
    requested_runs_ = 0u;
    std::atomic_thread_fence(std::memory_order_release);
    if (has_host_ops_) {
        constexpr uint32_t kLaunchPending = 2u;
        std::atomic_ref<uint32_t> started(host_state_->started);
        if (use_aql_launch_) {
            started.store(kLaunchPending, std::memory_order_release);
        }
        const Status sub = host_ops_.launch_control(
            host_ops_.user_data, host_state_, device_state_, lds_bytes_,
            use_aql_launch_);
        if (!sub.ok()) {
            if (use_aql_launch_) {
                started.store(0u, std::memory_order_release);
            }
            return sub;
        }
    } else if (use_aql_launch_) {
        const GpuAqlKernelMetadata& meta = control_code_.metadata();
        unsigned char* slot = control_kernarg_.slot(0);
        std::memset(slot, 0, control_kernarg_.slot_stride);
        std::memcpy(slot, &device_state_, sizeof(device_state_));
        GpuAqlDispatchDesc desc{};
        desc.kernel_object = meta.kernel_object;
        desc.global_work_items_x = 256u;
        desc.global_work_items_y = 1u;
        desc.global_work_items_z = 1u;
        desc.workgroup_size_x = 256u;
        desc.workgroup_size_y = 1u;
        desc.workgroup_size_z = 1u;
        desc.private_segment_size = meta.private_segment_size;
        desc.group_segment_size = meta.static_group_segment_size + lds_bytes_;
        desc.kernarg_address = slot;
        desc.completion_signal = 0ull;
        auto pkt_res = prepare_and_build_aql_packet(
            meta, desc, kMcuSystemAqlPolicy, control_kernarg_.slot_stride,
            sizeof(device_state_), AqlHiddenArgsPolicy::IfFits, false);
        if (!pkt_res.ok()) {
            return pkt_res.status();
        }
        build_aql_launch_metadata(slot, meta.kernarg_segment_size, 1u, 1u, 1u, 256u);
        const GpuAqlPacketTemplate pkt = pkt_res.value();
        constexpr uint32_t kLaunchPending = 2u;
        std::atomic_ref<uint32_t> started(host_state_->started);
        started.store(kLaunchPending, std::memory_order_release);
        const Status sub = control_queue_.submit_host(&pkt, 1u);
        if (!sub.ok()) {
            started.store(0u, std::memory_order_release);
            return sub;
        }
    } else {
        (void)hipGetLastError();
        gpu_mcu_fsm_kernel<<<1, 256, lds_bytes_, control_stream_>>>(device_state_);
        if (hipGetLastError() != hipSuccess) {
            return Status::hip_error("fsm launch", "launch failed", __FILE__, __LINE__);
        }
    }
    launched_ = true;
    const uint32_t start_timeout_ms = has_host_ops_ ? host_ops_.start_timeout_ms : 2000u;
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(start_timeout_ms);
    const auto spin_end = std::chrono::steady_clock::now() + std::chrono::microseconds(50);
    while (!running()) {
        if (std::chrono::steady_clock::now() >= deadline) {
            poisoned_ = true;
            return Status::invalid_state("fsm did not start", __FILE__, __LINE__);
        }
        if (std::chrono::steady_clock::now() >= spin_end) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
    return Status::make_ok();
}

Status GpuMcuFsm::request_run() {
    if (host_state_ == nullptr) {
        return Status::invalid_state("fsm not created", __FILE__, __LINE__);
    }
    requested_runs_ += 1;
    store_u64(&host_state_->run_request, requested_runs_);
    return Status::make_ok();
}

Status GpuMcuFsm::wait_plans(uint64_t count, uint32_t timeout_ms) const {
    if (host_state_ == nullptr) {
        return Status::invalid_state("fsm not created", __FILE__, __LINE__);
    }
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        if (load_u32(&host_state_->fault_code) != 0u) {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "fsm fault code %u at pc %u",
                          load_u32(&host_state_->fault_code),
                          load_u32(&host_state_->fault_pc));
            return Status::invalid_state(buf, __FILE__, __LINE__);
        }
        if (load_u64(&host_state_->plans_started) >= count) {
            return Status::make_ok();
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            return Status::invalid_state("fsm plan wait timed out", __FILE__,
                                         __LINE__);
        }
        std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
}

bool GpuMcuFsm::running() const noexcept {
    return host_state_ != nullptr && load_u32(&host_state_->started) == 1u;
}

McuSupervisorState GpuMcuFsm::supervisor() const noexcept {
    if (host_state_ == nullptr) return McuSupervisorState::boot;
    return static_cast<McuSupervisorState>(load_u32(&host_state_->supervisor));
}

McuFaultCode GpuMcuFsm::fault_code() const noexcept {
    if (host_state_ == nullptr) return McuFaultCode::none;
    return static_cast<McuFaultCode>(load_u32(&host_state_->fault_code));
}

uint32_t GpuMcuFsm::fault_pc() const noexcept {
    if (host_state_ == nullptr) return 0;
    return load_u32(&host_state_->fault_pc);
}

uint32_t GpuMcuFsm::last_wait_pc() const noexcept {
    if (host_state_ == nullptr) return 0;
    return load_u32(&host_state_->reserved_ctrl);
}

uint32_t GpuMcuFsm::log_head() const noexcept {
    if (host_state_ == nullptr) return 0u;
    return load_u32(&host_state_->log_head);
}

const McuLogRecord* GpuMcuFsm::log_record(uint32_t slot) const noexcept {
    if (host_state_ == nullptr || host_state_->log_base == 0ull) return nullptr;
    if (slot >= kMcuLogLineCount) return nullptr;
    return reinterpret_cast<const McuLogRecord*>(
        host_state_->log_base +
        static_cast<uint64_t>(slot) * kMcuLogLineBytes);
}

uint64_t GpuMcuFsm::plans_started() const noexcept {
    if (host_state_ == nullptr) return 0;
    return load_u64(&host_state_->plans_started);
}

uint64_t GpuMcuFsm::dispatches() const noexcept {
    if (host_state_ == nullptr) return 0;
    return load_u64(&host_state_->dispatches_committed);
}

uint64_t GpuMcuFsm::completions_observed() const noexcept {
    if (host_state_ == nullptr) return 0;
    return load_u64(&host_state_->completions_observed);
}

uint64_t GpuMcuFsm::heartbeat() const noexcept {
    if (host_state_ == nullptr) return 0;
    return load_u64(&host_state_->heartbeat);
}

uint64_t GpuMcuFsm::append_ahead_count() const noexcept {
    if (host_state_ == nullptr) return 0;
    return load_u64(&host_state_->append_ahead_count);
}

uint64_t GpuMcuFsm::queue_empty_count() const noexcept {
    if (host_state_ == nullptr) return 0;
    return load_u64(&host_state_->queue_empty_count);
}

uint64_t GpuMcuFsm::mid_region_queue_empty_count() const noexcept {
    if (host_state_ == nullptr) return 0;
    return load_u64(&host_state_->mid_region_queue_empty_count);
}

uint64_t GpuMcuFsm::backpressure_wait_count() const noexcept {
    if (host_state_ == nullptr) return 0;
    return load_u64(&host_state_->backpressure_wait_count);
}

uint64_t GpuMcuFsm::refill_count() const noexcept {
    if (host_state_ == nullptr) return 0;
    return load_u64(&host_state_->refill_count);
}

uint64_t GpuMcuFsm::doorbell_count() const noexcept {
    if (host_state_ == nullptr) return 0;
    return load_u64(&host_state_->doorbell_count);
}

uint64_t GpuMcuFsm::max_ahead() const noexcept {
    if (host_state_ == nullptr) return 0;
    return load_u64(&host_state_->max_ahead);
}

uint32_t GpuMcuFsm::external_epoch_seen() const noexcept {
    if (host_state_ == nullptr) return 0;
    return std::atomic_ref<uint32_t>(host_state_->external_epoch_seen)
        .load(std::memory_order_acquire);
}

uint64_t GpuMcuFsm::wrap_count() const noexcept {
    if (host_state_ == nullptr) return 0;
    return load_u64(&host_state_->wrap_count);
}

uint64_t GpuMcuFsm::region_start_ts() const noexcept {
    if (host_state_ == nullptr) return 0;
    return load_u64(&host_state_->region_start_ts);
}

uint64_t GpuMcuFsm::region_end_ts() const noexcept {
    if (host_state_ == nullptr) return 0;
    return load_u64(&host_state_->region_end_ts);
}

uint64_t GpuMcuFsm::sync_wait_ticks() const noexcept {
    if (host_state_ == nullptr) return 0;
    return load_u64(&host_state_->sync_wait_ticks);
}

Status GpuMcuFsm::request_stop() {
    if (host_state_ == nullptr) {
        return Status::invalid_state("fsm not created", __FILE__, __LINE__);
    }
    verified::sync::host_publish_stop_request(&host_state_->stop_requested);
    return Status::make_ok();
}

Status GpuMcuFsm::wait_stopped(uint32_t timeout_ms) {
    if (host_state_ == nullptr) {
        return Status::invalid_state("fsm not created", __FILE__, __LINE__);
    }
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    const auto spin_end = std::chrono::steady_clock::now() + std::chrono::microseconds(50);
    while (!verified::sync::host_observe_cta_stopped(&host_state_->started)) {
        if (std::chrono::steady_clock::now() >= deadline) {
            return Status::invalid_state("fsm did not stop", __FILE__, __LINE__);
        }
        if (std::chrono::steady_clock::now() >= spin_end) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
    return Status::make_ok();
}

Status GpuMcuFsm::stop(GpuMcuAqlQueue* workers) noexcept {
    if (host_state_ == nullptr) return Status::make_ok();
    if (stop_failed_) {
        return Status::invalid_state(
            "mcu fsm stop/barrier previously failed; retaining GPU resources",
            __FILE__, __LINE__);
    }
    if (!launched_) return Status::make_ok();
    Status first = Status::make_ok();
    auto note = [&](Status s) {
        if (!s.ok() && first.ok()) first = s;
    };
    verified::FsmPhase phase = verified::FsmPhase::running;
    const uint32_t stop_timeout_ms = has_host_ops_ ? host_ops_.stop_timeout_ms : 5000u;
    const uint32_t drain_timeout_ms = has_host_ops_ ? host_ops_.drain_timeout_ms : 5000u;
    uint64_t gpu_drain_sig = 0u;
    if (!has_host_ops_ && workers != nullptr && workers->valid()) {
        auto sig_res = workers->create_drain_signal();
        if (sig_res.ok()) {
            gpu_drain_sig = sig_res.value();
        } else {
            note(sig_res.status());
        }
        verified::sync::host_arm_stop_barrier(
            &host_state_->stop_barrier_signal_handle,
            &host_state_->stop_barrier_target,
            &host_state_->stop_barrier_submitted,
            gpu_drain_sig);
    }
    (void)verified::sync::host_shutdown_step(phase, verified::FsmAction::request_stop);
    note(request_stop());
    Status stopped = wait_stopped(stop_timeout_ms);
    if (!stopped.ok()) {
        poisoned_ = true;
        note(request_stop());
        stopped = wait_stopped(stop_timeout_ms);
    }
    if (!stopped.ok()) {
        (void)verified::sync::host_shutdown_step(phase, verified::FsmAction::stop_timeout);
        stop_failed_ = true;
        return Status::invalid_state(
            "mcu fsm did not stop; refusing to release resources while the "
            "device loop is alive",
            __FILE__, __LINE__);
    }
    (void)verified::sync::host_shutdown_step(phase, verified::FsmAction::cta_stopped_ack);
    if (has_host_ops_) {
        const auto drained = host_ops_.drain_control(
            host_ops_.user_data, drain_timeout_ms, use_aql_launch_);
        if (!drained.ok()) {
            (void)verified::sync::host_shutdown_step(
                phase, verified::FsmAction::ctrl_barrier_timeout);
            poisoned_ = true;
            stop_failed_ = true;
            return drained;
        }
        (void)verified::sync::host_shutdown_step(
            phase, verified::FsmAction::ctrl_barrier_complete);
        if (workers != nullptr && host_ops_.drain_workers != nullptr) {
            const auto w_drained = host_ops_.drain_workers(
                host_ops_.user_data, workers, drain_timeout_ms);
            if (!w_drained.ok()) {
                (void)verified::sync::host_shutdown_step(
                    phase, verified::FsmAction::worker_barrier_timeout);
                poisoned_ = true;
                stop_failed_ = true;
                return w_drained;
            }
        }
        (void)verified::sync::host_shutdown_step(
            phase, verified::FsmAction::worker_barrier_complete);
    } else {
        if (use_aql_launch_) {
            const auto drained = control_queue_.drain_after_producer_stop(5000u);
            if (!drained.ok()) {
                (void)verified::sync::host_shutdown_step(
                    phase, verified::FsmAction::ctrl_barrier_timeout);
                poisoned_ = true;
                stop_failed_ = true;
                return drained;
            }
        } else {
            const auto drained = gpu_mcu_wait_stream_bounded(control_stream_, drain_timeout_ms);
            if (!drained.ok()) {
                (void)verified::sync::host_shutdown_step(
                    phase, verified::FsmAction::ctrl_barrier_timeout);
                poisoned_ = true;
                stop_failed_ = true;
                return drained;
            }
        }
        (void)verified::sync::host_shutdown_step(
            phase, verified::FsmAction::ctrl_barrier_complete);
        if (workers != nullptr) {
            Status drained = Status::make_ok();
            if (gpu_drain_sig != 0u &&
                verified::sync::host_stop_barrier_submitted(&host_state_->stop_barrier_submitted)) {
                const uint64_t drain_target =
                    verified::sync::host_load_u64_acquire(&host_state_->stop_barrier_target);
                drained = workers->wait_gpu_drain_signal(gpu_drain_sig, drain_target, drain_timeout_ms);
            } else {
                if (gpu_drain_sig != 0u) {
                    drained = workers->destroy_drain_signal(gpu_drain_sig);
                }
                if (drained.ok()) drained = workers->drain_after_producer_stop(drain_timeout_ms);
            }
            verified::sync::host_clear_stop_barrier(
                &host_state_->stop_barrier_signal_handle,
                &host_state_->stop_barrier_submitted);
            if (!drained.ok()) {
                (void)verified::sync::host_shutdown_step(
                    phase, verified::FsmAction::worker_barrier_timeout);
                poisoned_ = true;
                stop_failed_ = true;
                return drained;
            }
        }
        (void)verified::sync::host_shutdown_step(
            phase, verified::FsmAction::worker_barrier_complete);
    }
    if (!verified::sync::host_shutdown_step(phase, verified::FsmAction::finish_stop_reuse) ||
        phase != verified::FsmPhase::initialized_idle) {
        poisoned_ = true;
        stop_failed_ = true;
        return Status::invalid_state(
            "mcu fsm shutdown bridge did not reach initialized_idle", __FILE__, __LINE__);
    }
    launched_ = false;
    return first;
}

Status GpuMcuFsm::shutdown(GpuMcuAqlQueue* workers) noexcept {
    if (host_state_ == nullptr) return Status::make_ok();
    if (stop_failed_) {
        return Status::invalid_state(
            "mcu fsm stop/barrier previously failed; refusing to free GPU resources",
            __FILE__, __LINE__);
    }
    Status first = Status::make_ok();
    auto note = [&](Status s) {
        if (!s.ok() && first.ok()) first = s;
    };
    if (launched_) {
        const Status stopped = stop(workers);
        if (!stopped.ok()) return stopped;
    }
    const verified::FsmPhase cur_phase = stop_failed_
        ? verified::FsmPhase::poisoned
        : (launched_ ? verified::FsmPhase::running : verified::FsmPhase::initialized_idle);
    if (!verified::sync::host_can_free_gpu_resources(cur_phase)) {
        return Status::invalid_state(
            "mcu fsm phase forbids freeing GPU resources", __FILE__, __LINE__);
    }
    void* host = host_allocation_;
    host_allocation_ = nullptr;
    host_state_ = nullptr;
    device_state_ = nullptr;
    if (has_host_ops_) {
        const auto ops = host_ops_;
        const bool was_aql = use_aql_launch_;
        host_ops_ = GpuMcuFsmHostOps{};
        has_host_ops_ = false;
        use_aql_launch_ = false;
        control_kernarg_ = GpuMcuKernargRegion{};
        if (host != nullptr) {
            note(ops.free_state(ops.user_data, static_cast<GpuMcuFsmState*>(host)));
        }
        note(ops.shutdown_control(ops.user_data, was_aql));
    } else {
        if (host != nullptr && hipFreeHost(host) != hipSuccess) {
            note(Status::hip_error("hipFreeHost(fsm state)", "free failed", __FILE__,
                                   __LINE__));
        }
        if (use_aql_launch_) {
            note(control_code_.shutdown());
            note(control_queue_.shutdown());
            control_kernarg_ = GpuMcuKernargRegion{};
            use_aql_launch_ = false;
        }
    }
    poisoned_ = false;
    stop_failed_ = false;
    return first;
}

GpuMcuFsmResidentController::~GpuMcuFsmResidentController() noexcept {
    (void)shutdown();
}

Status GpuMcuFsmResidentController::attach(GpuMcuFsm&& fsm,
                                           std::atomic<uint32_t>* active_fsms,
                                           uint32_t max_resident_fsms,
                                           GpuMcuAqlQueue* default_workers) {
    if (!fsm.valid() || active_fsms == nullptr || max_resident_fsms == 0u) {
        return Status::invalid_argument("invalid resident controller attach args",
                                        __FILE__, __LINE__);
    }
    if (fsm_.valid()) {
        return Status::invalid_state("resident controller already attached",
                                     __FILE__, __LINE__);
    }
    fsm_ = std::move(fsm);
    active_fsms_ = active_fsms;
    default_workers_ = default_workers;
    max_resident_fsms_ = max_resident_fsms;
    counted_ = false;
    generation_ = 0u;
    return Status::make_ok();
}

Status GpuMcuFsmResidentController::start_resident(GpuMcuAqlQueue* workers) {
    if (!fsm_.valid() || active_fsms_ == nullptr) {
        return Status::invalid_state("resident controller not attached",
                                     __FILE__, __LINE__);
    }
    if (fsm_.poisoned()) {
        return Status::invalid_state("resident fsm is poisoned", __FILE__, __LINE__);
    }
    if (counted_ || fsm_.launched()) {
        return Status::invalid_state("resident fsm already started", __FILE__, __LINE__);
    }
    uint32_t cur = active_fsms_->load(std::memory_order_acquire);
    for (;;) {
        if (cur >= max_resident_fsms_) {
            return Status::invalid_state("resident fsm cap exceeded", __FILE__, __LINE__);
        }
        if (active_fsms_->compare_exchange_weak(
                cur, cur + 1u, std::memory_order_acq_rel,
                std::memory_order_acquire)) {
            break;
        }
    }
    counted_ = true;
    const Status st = fsm_.start();
    if (!st.ok()) {
        const Status rel = stop_resident(workers != nullptr ? workers : default_workers_);
        return rel.ok() ? st : rel;
    }
    return Status::make_ok();
}

Status GpuMcuFsmResidentController::stop_resident(GpuMcuAqlQueue* workers) noexcept {
    if (!fsm_.valid()) return Status::make_ok();
    GpuMcuAqlQueue* eff_workers = workers != nullptr ? workers : default_workers_;
    const Status st = fsm_.stop(eff_workers);
    if (!st.ok()) {
        return st;
    }
    if (counted_) {
        counted_ = false;
        if (active_fsms_ != nullptr) {
            active_fsms_->fetch_sub(1u, std::memory_order_release);
        }
    }
    return Status::make_ok();
}

Status GpuMcuFsmResidentController::shutdown(GpuMcuAqlQueue* workers) noexcept {
    if (!fsm_.valid()) return Status::make_ok();
    GpuMcuAqlQueue* eff_workers = workers != nullptr ? workers : default_workers_;
    const Status st = stop_resident(eff_workers);
    if (!st.ok()) return st;
    return fsm_.shutdown(eff_workers);
}

uint32_t GpuMcuFsmResidentController::next_generation() noexcept {
    generation_ = gpu_mcu_next_nonzero_generation(generation_);
    return generation_;
}

Status GpuMcuFsmResidentController::verify_monotonic_generation(
    uint32_t candidate_generation) const noexcept {
    if (candidate_generation == 0u) {
        return Status::invalid_state("zero generation rejected", __FILE__, __LINE__);
    }
    if (generation_ == 0u) {
        return Status::make_ok();
    }
    const uint32_t delta = candidate_generation - generation_;
    if (delta == 0u || !verified::p2pGenReached32(candidate_generation, generation_)) {
        return Status::invalid_state("non-monotonic or reset generation rejected",
                                     __FILE__, __LINE__);
    }
    return Status::make_ok();
}
