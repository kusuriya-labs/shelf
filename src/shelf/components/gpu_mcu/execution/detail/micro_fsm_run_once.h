template <int kPrio>
__device__ __forceinline__ void mcu_set_wave_prio() {
    __builtin_amdgcn_s_setprio(kPrio);
}

__device__ __noinline__ bool mcu_apply_chain_record(
    const GpuMcuFsmState* state,
    GpuMcuFsmRunContext* ctx,
    uint16_t variant_id,
    uint32_t node_flags,
    uint32_t kernarg_slot,
    uint32_t grid_override_x,
    uint32_t grid_override_y,
    uint32_t grid_override_z) {
    if (state->chain_enabled == 0u || state->chain_counter == nullptr) {
        ctx->chain_prev_was_chained = 0u;
        return false;
    }
    const McuKernelVariantDesc& var = state->variants[variant_id];
    if (aql_kernarg_slot_stride(var.kernarg_size) > kMcuChainRecOffset) {
        ctx->chain_prev_was_chained = 0u;
        return false;
    }
    auto* rec = reinterpret_cast<McuChainRec*>(
        mcu_kernarg_slot(state, kernarg_slot) + kMcuChainRecOffset);
    const uint32_t active_rows =
        state->external_active_rows != nullptr ? *state->external_active_rows
                                               : state->active_rows;
    const bool sync_needs_counter =
        (node_flags & (kMcuNodeSyncChain | kMcuNodeChainSignal)) != 0u &&
        (node_flags & kMcuNodeChainCapable) != 0u;
    const bool eligible =
        active_rows <= state->chain_max_rows &&
        (node_flags & kMcuNodeChainCapable) != 0u &&
        (node_flags & kMcuNodeForceBarrier) == 0u;
    if (!eligible && !sync_needs_counter) {
        rec->magic = 0ull;
        ctx->chain_prev_was_chained = 0u;
        return false;
    }
    const uint64_t gx =
        grid_override_x != 0u ? grid_override_x : var.workgroup_count_x;
    const uint64_t gy =
        grid_override_y != 0u ? grid_override_y : var.workgroup_count_y;
    const uint64_t gz =
        grid_override_z != 0u ? grid_override_z : var.workgroup_count_z;
    const uint64_t blocks = gx * gy * gz;

    const bool lane1 = (node_flags & kMcuNodeChainLane1) != 0u;
    uint64_t* const ctr =
        lane1 ? (state->chain_counter + 1) : state->chain_counter;
    uint64_t& issued =
        lane1 ? ctx->chain_issued_blocks_aux : ctx->chain_issued_blocks;
    uint32_t& prev =
        lane1 ? ctx->chain_prev_was_chained_aux : ctx->chain_prev_was_chained;

    const bool use_barrier_zero =
        eligible &&
        (ctx->chain_prev_was_chained != 0u ||
         ctx->chain_prev_was_chained_aux != 0u || lane1);
    const uint64_t target = issued;

    rec->magic = kMcuChainMagic;
    rec->target = target;
    rec->ctr = ctr;
    rec->check = mcu_chain_compute_check(kMcuChainMagic, target, ctr);

    issued = target + blocks;
    prev = eligible ? 1u : 0u;
    return use_barrier_zero;
}

__device__ __noinline__ uint32_t mcu_resolve_moe_dynamic_rule(
    GpuMcuFsmState* host_state,
    const GpuMcuFsmState* state,
    GpuMcuFsmRunContext* ctx,
    uint32_t pc,
    uint32_t node_flags,
    uint16_t rule_idx,
    uint16_t completion_slot,
    uint32_t generation) {
    const uint64_t wait_start = wall_clock64();
    mcu_set_wave_prio<0>();
    if (state->chain_enabled != 0u && state->chain_counter != nullptr &&
        (node_flags & kMcuNodeChainCapable) != 0u) {
        const uint64_t target = ctx->chain_issued_blocks;
        uint64_t spins = 0u;
        while (mcu_chain_pending(__hip_atomic_load(state->chain_counter, __ATOMIC_RELAXED,
                                 __HIP_MEMORY_SCOPE_AGENT), target)) {
            if ((spins & kMcuCompletionStopCheckMask) == 0u) {
                if (__scoped_atomic_load_n(&host_state->stop_requested,
                                           __ATOMIC_ACQUIRE,
                                           __MEMORY_SCOPE_SYSTEM) != 0u) {
                    mcu_set_wave_prio<3>();
                    return 2u;
                }
            }
            if (++spins >= kMcuCompletionSpinLimit) {
                mcu_set_wave_prio<3>();
                mcu_fault(host_state, McuFaultCode::completion_generation_mismatch,
                          pc, rule_idx, generation);
                return 1u;
            }
            __builtin_amdgcn_s_sleep(1);
        }
    } else {
        GpuMcuDeviceCompletion* completions = state->completions;
        if (completions == nullptr || completion_slot >= state->completion_count) {
            mcu_set_wave_prio<3>();
            mcu_fault(host_state, McuFaultCode::invalid_node, pc, rule_idx, generation);
            return 1u;
        }
        uint64_t spins = 0u;
        while (!gpu_mcu_device_completion_matches(completions + completion_slot,
                                                  generation)) {
            if ((spins & kMcuCompletionStopCheckMask) == 0u) {
                if (__scoped_atomic_load_n(&host_state->stop_requested,
                                           __ATOMIC_ACQUIRE,
                                           __MEMORY_SCOPE_SYSTEM) != 0u) {
                    mcu_set_wave_prio<3>();
                    return 2u;
                }
            }
            if (++spins >= kMcuCompletionSpinLimit) {
                mcu_set_wave_prio<3>();
                mcu_fault(host_state, McuFaultCode::completion_generation_mismatch,
                          pc, rule_idx, generation);
                return 1u;
            }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    mcu_set_wave_prio<3>();
    ctx->sync_wait_ticks_total += (wall_clock64() - wait_start);

    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    verified::sync::inv_scalar_cache_gfx12();

    if (state->moe_rules == nullptr || rule_idx >= state->moe_rule_count ||
        state->runtime_node_bindings == nullptr) {
        mcu_fault(host_state, McuFaultCode::invalid_node, pc, rule_idx, generation);
        return 1u;
    }
    const McuMoEDynamicRule& rule = state->moe_rules[rule_idx];
    if (rule.hit_count_ptr == nullptr) {
        mcu_fault(host_state, McuFaultCode::invalid_node, pc, rule_idx, generation);
        return 1u;
    }

    uint32_t active_groups = *rule.hit_count_ptr;
    if (active_groups > rule.group_capacity) {
#if !defined(NDEBUG)
        mcu_fault(host_state, McuFaultCode::invalid_node, pc, rule_idx, active_groups);
        return 1u;
#else
        mcu_log_fault(host_state, McuFaultCode::invalid_node, pc, rule_idx, active_groups);
        active_groups = rule.group_capacity;
#endif
    }

    uint32_t max_rows = 0u;
    if (active_groups != 0u && rule.hit_rows_ptr != nullptr) {
        for (uint32_t g = 0u; g < active_groups; ++g) {
            const uint32_t r = rule.hit_rows_ptr[g];
            if (r > max_rows) max_rows = r;
        }
    }
    const bool use_dense = (max_rows >= rule.dense_row_threshold);

    const uint32_t target_count = rule.target_count <= 4u ? rule.target_count : 4u;
    for (uint32_t i = 0u; i < target_count; ++i) {
        const uint32_t tpc = rule.target_pc[i];
        if (tpc >= state->runtime_node_binding_count) continue;
        McuRuntimeNodeBinding& b = state->runtime_node_bindings[tpc];
        if (active_groups == 0u) {
            b.enabled = 0u;
        } else {
            b.enabled = 1u;
            b.workgroup_count_z = active_groups;
            const uint16_t chosen =
                use_dense ? rule.dense_variant[i] : rule.sparse_variant[i];
            if (chosen != 0xFFFFu) {
                b.variant_override = static_cast<uint32_t>(chosen);
            }
        }
    }
    return 0u;
}

__device__ __noinline__ uint32_t mcu_apply_moe_dynamic_bindings(
    GpuMcuFsmState* host_state,
    const GpuMcuFsmState* state,
    uint32_t pc,
    uint32_t rule_idx,
    uint32_t active_groups,
    uint32_t max_rows) {
    if (state->moe_rules == nullptr || rule_idx >= state->moe_rule_count ||
        state->runtime_node_bindings == nullptr) {
        mcu_fault(host_state, McuFaultCode::invalid_node, pc, rule_idx, active_groups);
        return 1u;
    }
    const McuMoEDynamicRule& rule = state->moe_rules[rule_idx];
    if (active_groups > rule.group_capacity) {
#if !defined(NDEBUG)
        mcu_fault(host_state, McuFaultCode::invalid_node, pc, rule_idx, active_groups);
        return 1u;
#else
        mcu_log_fault(host_state, McuFaultCode::invalid_node, pc, rule_idx, active_groups);
        active_groups = rule.group_capacity;
#endif
    }
    const bool use_dense = (max_rows >= rule.dense_row_threshold);
    const uint32_t target_count = rule.target_count <= 4u ? rule.target_count : 4u;
    for (uint32_t i = 0u; i < target_count; ++i) {
        const uint32_t tpc = rule.target_pc[i];
        if (tpc >= state->runtime_node_binding_count) continue;
        McuRuntimeNodeBinding& b = state->runtime_node_bindings[tpc];
        if (active_groups == 0u) {
            b.enabled = 0u;
        } else {
            b.enabled = 1u;
            b.workgroup_count_z = active_groups;
            const uint16_t chosen =
                use_dense ? rule.dense_variant[i] : rule.sparse_variant[i];
            if (chosen != 0xFFFFu) {
                b.variant_override = static_cast<uint32_t>(chosen);
            }
        }
    }
    return 0u;
}

__device__ __noinline__ uint32_t mcu_wait_chain_counter(
    GpuMcuFsmState* host_state,
    const GpuMcuFsmState* state,
    const GpuMcuFsmRunContext* ctx,
    uint32_t pc,
    uint32_t node_flags,
    uint32_t* wait_ema) {
    if (state->chain_enabled == 0u || state->chain_counter == nullptr) {
        return 0u;
    }
    const bool lane1 = (node_flags & kMcuNodeChainLane1) != 0u;
    uint64_t* const ctr =
        lane1 ? (state->chain_counter + 1) : state->chain_counter;
    const uint64_t target =
        lane1 ? ctx->chain_issued_blocks_aux : ctx->chain_issued_blocks;
    if (!mcu_chain_pending(__hip_atomic_load(ctr, __ATOMIC_RELAXED,
                                             __HIP_MEMORY_SCOPE_AGENT), target)) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        return 0u;
    }
    const uint32_t t0 = static_cast<uint32_t>(wall_clock64());
    const uint32_t slot = pc & 63u;
    const uint32_t ema = wait_ema != nullptr ? wait_ema[slot] : 0u;
    const uint32_t coarse_end = ema - (ema >> 3u);
    const uint32_t fine_end = ema + (ema >> 1u) + 512u;
    uint64_t spins = 0u;
    mcu_set_wave_prio<0>();
    uint64_t wait_last_read =
        state->queue.read_index != nullptr ? mcu_read_index(state->queue) : 0ull;
    while (mcu_chain_pending(__hip_atomic_load(ctr, __ATOMIC_RELAXED,
                             __HIP_MEMORY_SCOPE_AGENT), target)) {
        ++spins;
        if (spins == 1024u) {
            mcu_publish_counter(&host_state->dispatches_committed,
                                ctx->dispatches_committed);
            mcu_publish_counter(&host_state->completions_observed,
                                ctx->completions_observed);
            __scoped_atomic_store_n(&host_state->reserved_ctrl, pc,
                                    __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        }
        if (spins >= 1024u && (spins & 0xfffu) == 0u) {
            if (spins >= 4096u && state->queue.read_index != nullptr &&
                state->queue.write_index != nullptr) {
                const uint64_t cur_read = mcu_read_index(state->queue);
                const uint64_t cur_write = mcu_write_index(state->queue);
                uint64_t doorbell = 0u;
                if (cur_read != wait_last_read) {
                    wait_last_read = cur_read;
                } else if (aql_pending_doorbell_value(cur_read, cur_write, &doorbell)) {
                    ring_aql_doorbell(state->queue, doorbell);
                }
            }
            if (__scoped_atomic_load_n(&host_state->stop_requested,
                                       __ATOMIC_ACQUIRE,
                                       __MEMORY_SCOPE_SYSTEM) != 0u) {
                mcu_set_wave_prio<3>();
                return 2u;
            }
        }
        if (spins >= kMcuCompletionSpinLimit) {
            mcu_set_wave_prio<3>();
            mcu_fault(host_state, McuFaultCode::completion_generation_mismatch,
                      pc, 0u, static_cast<uint32_t>(target));
            return 1u;
        }
        if (ema >= 64u) {
            const uint32_t dt = static_cast<uint32_t>(wall_clock64()) - t0;
            if (dt < coarse_end) {
                const uint32_t rem = coarse_end - dt;
                if (rem > 4000u) {
                    __builtin_amdgcn_s_sleep(127);
                    __builtin_amdgcn_s_sleep(127);
                } else if (rem > 1000u) {
                    __builtin_amdgcn_s_sleep(64);
                } else if (rem > 250u) {
                    __builtin_amdgcn_s_sleep(16);
                } else {
                    __builtin_amdgcn_s_sleep(2);
                }
            } else if (dt < fine_end) {
                __builtin_amdgcn_s_sleep(1);
            } else {
                __builtin_amdgcn_s_sleep(32);
            }
        } else if (spins < 32u) {
            __builtin_amdgcn_s_sleep(2);
        } else if (spins < 128u) {
            __builtin_amdgcn_s_sleep(16);
        } else {
            __builtin_amdgcn_s_sleep(127);
            __builtin_amdgcn_s_sleep(127);
        }
    }
    mcu_set_wave_prio<3>();
    if (wait_ema != nullptr) {
        const uint32_t elapsed = static_cast<uint32_t>(wall_clock64()) - t0;
        const uint32_t cur = elapsed > 0x0FFFFFFFu
            ? 0x0FFFFFFFu
            : (elapsed == 0u ? 1u : elapsed);
        wait_ema[slot] = (ema == 0u) ? cur : (ema - (ema >> 2u) + (cur >> 2u));
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    return 0u;
}

__device__ __forceinline__ void mcu_flush_doorbell(
    GpuMcuFsmState* host_state,
    bool log_enabled,
    const DeviceAqlQueueView& queue,
    uint32_t pc,
    uint64_t last_published_slot,
    uint32_t& pending_doorbell,
    uint64_t& run_doorbell,
    McuDispatchRecord* debug_records,
    uint32_t debug_record_count,
    uint64_t dispatch_seq) {
    if (pending_doorbell == 0u) return;
    ring_aql_doorbell(queue, last_published_slot);
    if (log_enabled) {
        if (log_enabled) mcu_log_event(host_state, McuLogEvent::DispatchDoorbell, pc, 0u, 0u, 0u,
                      last_published_slot, pending_doorbell);
    }
    if (debug_records != nullptr && debug_record_count != 0u &&
        dispatch_seq != 0u) {
        McuDispatchRecord& rec =
            debug_records[(dispatch_seq - 1u) % debug_record_count];
        rec.doorbell_ts = wall_clock64();
        rec.flags |= kMcuRecordDoorbell;
    }
    ++run_doorbell;
    pending_doorbell = 0u;
}

__device__ __forceinline__ bool mcu_control_predicate(bool value) {
    return __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(value)) != 0u;
}

__device__ __noinline__ const GpuMcuRetainedPacket* mcu_fetch_retained_packet(
    const GpuMcuFsmState* state,
    GpuMcuRetainedPacket* lds,
    uint16_t vid,
    GpuMcuFsmRunContext* ctx) {
    const uint32_t ts = state->template_source;
    if (ts == 1u) return &lds[vid];
    if (ts == 2u && vid < 128u) {
        if (vid < 64u) {
            const uint64_t bit = 1ull << vid;
            if ((ctx->lds_valid_lo & bit) == 0ull) {
                lds[vid] = state->retained_vram[vid];
                ctx->lds_valid_lo |= bit;
            }
        } else {
            const uint64_t bit = 1ull << (vid - 64u);
            if ((ctx->lds_valid_hi & bit) == 0ull) {
                lds[vid] = state->retained_vram[vid];
                ctx->lds_valid_hi |= bit;
            }
        }
        return &lds[vid];
    }
    return &state->retained_vram[vid];
}

__device__ __forceinline__ uint64_t mcu_prepare_dispatch_kernarg(
    GpuMcuFsmState* host_state,
    const GpuMcuFsmState* state,
    GpuMcuFsmRunContext* ctx,
    uint32_t pc,
    uint32_t bind_pc,
    uint32_t generation,
    uint32_t active_generation,
    uint32_t crossed_wait) {
    McuPlanNode node = state->plan[pc];
    uint32_t grid_x = 0u;
    uint32_t grid_y = 0u;
    uint32_t grid_z = 0u;
    if (state->runtime_node_bindings != nullptr &&
        bind_pc < state->runtime_node_binding_count) {
        const McuRuntimeNodeBinding binding = state->runtime_node_bindings[bind_pc];
        node.variant_id = binding.variant_id;
        node.invocation_index = binding.invocation_index;
        if (binding.variant_override != 0xFFFFFFFFu) {
            node.variant_id = static_cast<uint16_t>(binding.variant_override);
        }
        grid_x = binding.workgroup_count_x;
        grid_y = binding.workgroup_count_y;
        grid_z = binding.workgroup_count_z;
    }
    const uint64_t src_off = static_cast<uint64_t>(ctx->active_ptr_args_offset);
    const bool log_enabled = state->log_enabled != 0u;
    const McuKernargSourceDesc* disp_src = mcu_kernarg_source(state, pc);
    if (disp_src != nullptr &&
        (disp_src->flags & kMcuKernargSourceDirect) != 0u &&
        (node.flags & kMcuNodeChainCapable) == 0u) {
        ctx->chain_prev_was_chained = 0u;
        ctx->lds_cache_pad = 0u;
        if (log_enabled) {
            mcu_log_event(host_state, McuLogEvent::DispatchPrepare, pc,
                          node.variant_id, node.completion_slot, generation,
                          0u, 0u);
        }
        return disp_src->source + src_off;
    }
    uint32_t kernarg_slot = 0u;
    if (!mcu_reserve_kernarg_slot(state, ctx->region_seq, &kernarg_slot)) {
        mcu_fault(host_state, McuFaultCode::kernarg_region_exhausted,
                  pc, node.variant_id, active_generation);
        return 0ull;
    }
    ++ctx->region_seq;
    if (!mcu_build_kernarg(state, node, pc, kernarg_slot, generation, src_off)) {
        mcu_fault(host_state, McuFaultCode::kernarg_build_failed, pc,
                  node.variant_id, active_generation);
        return 0ull;
    }
    if (log_enabled) {
        mcu_log_event(host_state, McuLogEvent::DispatchPrepare, pc,
                      node.variant_id, node.completion_slot, generation,
                      kernarg_slot, 0u);
    }
    if (grid_x != 0u || grid_y != 0u || grid_z != 0u) {
        if (!mcu_override_geometry(state, node.variant_id, pc, kernarg_slot,
                                   grid_x, grid_y, grid_z)) {
            mcu_fault(host_state, McuFaultCode::kernarg_build_failed, pc,
                      node.variant_id, active_generation);
            return 0ull;
        }
    }
    if (crossed_wait != 0u) {
        ctx->chain_prev_was_chained = 0u;
    }
    ctx->lds_cache_pad = mcu_apply_chain_record(
        state, ctx, node.variant_id, node.flags, kernarg_slot,
        grid_x, grid_y, grid_z) ? 1u : 0u;
    return state->kernarg_base +
        static_cast<uint64_t>(kernarg_slot) * state->kernarg_slot_stride;
}

__device__ __forceinline__ uint32_t mcu_run_once(
    GpuMcuFsmState* host_state,
    GpuMcuFsmState* state,
    GpuMcuFsmRunContext* lds_ctx,
    GpuMcuRetainedPacket* lds,
    McuWgpMailbox* mb) {
    GpuMcuFsmRunContext& ctx = *lds_ctx;
    const bool fast_agent = state->external_signal_agent_scope != 0u;
    const bool log_enabled = state->log_enabled != 0u;
    const bool publish_host_telemetry =
        !fast_agent || state->debug_records != nullptr || state->timing != nullptr;
    const DeviceAqlQueueView queue = state->queue;
    const McuPlanNode* plan = state->plan;
    const uint32_t node_count = state->node_count;
    const uint32_t variant_count = state->variant_count;
    const uint32_t kernarg_slot_count = state->kernarg_slot_count;
    GpuMcuDeviceCompletion* completions = state->completions;
    const uint32_t completion_count = state->completion_count;
    const uint32_t retained_count = state->retained_count;
    const McuRuntimeNodeBinding* runtime_bindings =
        state->runtime_node_bindings;
    const uint32_t runtime_binding_count = state->runtime_node_binding_count;
    const uint32_t barrier = state->barrier;
    const uint32_t prepared_enabled = state->prepared_enabled;
    McuDispatchTiming* timing = state->timing;
    const uint32_t timing_count = state->timing_count;
    const uint32_t queue_ahead_depth = state->queue_ahead_depth;
    const uint32_t doorbell_batch =
        state->doorbell_batch != 0u ? state->doorbell_batch : 1u;
    const McuDoorbellMode doorbell_mode =
        static_cast<McuDoorbellMode>(state->doorbell_mode);
    const uint32_t issue_wait_running = state->issue_wait_running;
    McuDispatchRecord* debug_records = state->debug_records;
    const uint32_t debug_record_count = state->debug_record_count;
    uint32_t* const start_signal = state->external_start_signal;

    McuSupervisorState supervisor =
        static_cast<McuSupervisorState>(ctx.supervisor);
    if (mcu_control_predicate(supervisor == McuSupervisorState::boot)) {
        supervisor = McuSupervisorState::idle;
    }
    if (mcu_control_predicate(publish_host_telemetry)) {
        __scoped_atomic_store_n(&host_state->supervisor,
                                static_cast<uint32_t>(supervisor), __ATOMIC_RELEASE,
                                __MEMORY_SCOPE_SYSTEM);
    }
    if (!fast_agent &&
        __scoped_atomic_load_n(&host_state->stop_requested, __ATOMIC_ACQUIRE,
                               __MEMORY_SCOPE_SYSTEM) != 0u) {
        ctx.supervisor = static_cast<uint32_t>(McuSupervisorState::stopping);
        return 1u;
    }

    bool faulted = false;
    uint32_t pc = 0;
    uint32_t stop_pc = node_count;

    if (mcu_control_predicate(ctx.resume_active != 0u)) {
        ctx.resume_active = 0u;
        pc = ctx.resume_pc;
        stop_pc = ctx.active_stop_pc != 0u ? ctx.active_stop_pc : node_count;
        supervisor = McuSupervisorState::running;
        if (ctx.resume_rule_idx != 0xFFFFFFFFu && mb != nullptr &&
            mcu_apply_moe_dynamic_bindings(host_state, state, pc,
                                           ctx.resume_rule_idx,
                                           mb->out_active_groups,
                                           mb->out_max_rows) != 0u) {
            faulted = true;
            supervisor = McuSupervisorState::fault;
        }
    } else if (mcu_control_predicate(supervisor == McuSupervisorState::idle)) {
        uint64_t request = 0;
        if (mcu_control_predicate(start_signal != nullptr)) {
            if (mcu_control_predicate(fast_agent)) {
                request = static_cast<uint64_t>(__scoped_atomic_load_n(
                    start_signal, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE));
            } else {
                request = static_cast<uint64_t>(__scoped_atomic_load_n(
                    start_signal, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM));
                __scoped_atomic_store_n(
                    &host_state->external_epoch_seen,
                    static_cast<uint32_t>(request), __ATOMIC_RELEASE,
                    __MEMORY_SCOPE_SYSTEM);
            }
        } else {
            request = __scoped_atomic_load_n(&host_state->run_request,
                                             __ATOMIC_ACQUIRE,
                                             __MEMORY_SCOPE_SYSTEM);
        }
        if (mcu_control_predicate(start_signal != nullptr ? request == ctx.run_consumed : request <= ctx.run_consumed)) {
            return 0u;
        }
        if (mcu_control_predicate(!fast_agent)) {
            state->active_rows = host_state->active_rows;
            state->batch_input = host_state->batch_input;
        }
        if (mcu_control_predicate(plan == nullptr || node_count == 0u || node_count > kMcuMaxNodes)) {
            mcu_fault(host_state, McuFaultCode::invalid_plan, 0u, 0u, 0u);
            mcu_publish_done(state, request,
                             static_cast<uint32_t>(McuFaultCode::invalid_plan));
            supervisor = McuSupervisorState::fault;
            ctx.supervisor = static_cast<uint32_t>(supervisor);
            return 0u;
        }
        if (mcu_control_predicate(start_signal != nullptr)) {
            ctx.run_consumed = request;
        } else {
            ctx.run_consumed += 1u;
        }
        ctx.region_seq = 0u;
        ctx.chain_prev_was_chained = 0u;
        ctx.chain_prev_was_chained_aux = 0u;
        ctx.active_layer_idx = 0u;
        ctx.active_layer_count = 0u;
        ctx.active_entry_pc = 0u;
        ctx.active_ptr_args_offset = 0u;
        ctx.active_bindings_offset = 0u;
        ctx.active_rule_idx = 0xFFFFFFFFu;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        verified::sync::inv_scalar_cache_gfx12();
        if (mcu_control_predicate(state->template_source == 2u)) {
            const uint32_t vg = __scoped_atomic_load_n(
                &host_state->reserved5, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            if (mcu_control_predicate(vg != ctx.lds_cache_gen)) {
                ctx.lds_valid_lo = 0ull;
                ctx.lds_valid_hi = 0ull;
                ctx.lds_cache_gen = vg;
            }
        }
        const uint32_t req_layers =
            (state->external_layer_count != nullptr &&
             state->layer_schedule != nullptr &&
             state->layer_schedule_count != 0u)
                ? *state->external_layer_count
                : 0u;
        if (mcu_control_predicate(req_layers != 0u)) {
            ctx.active_layer_count = req_layers < state->layer_schedule_count
                                         ? req_layers
                                         : state->layer_schedule_count;
            const McuLayerScheduleEntry e = state->layer_schedule[0];
            pc = e.entry_pc < node_count ? e.entry_pc : 0u;
            stop_pc = (e.stop_pc > pc && e.stop_pc <= node_count) ? e.stop_pc : node_count;
            ctx.active_entry_pc = pc;
            ctx.active_ptr_args_offset = e.ptr_args_byte_offset;
            ctx.active_bindings_offset = e.bindings_offset;
            ctx.active_rule_idx = e.rule_idx;
        } else if (mcu_control_predicate(state->external_pc_range != nullptr)) {
            const uint32_t epc = state->external_pc_range[0];
            const uint32_t spc = state->external_pc_range[1];
            if (mcu_control_predicate(epc < node_count)) pc = epc;
            if (mcu_control_predicate(spc > epc && spc <= node_count)) stop_pc = spc;
        }
        ctx.active_stop_pc = stop_pc;
        supervisor = McuSupervisorState::running;
        if (mcu_control_predicate(publish_host_telemetry)) {
            __scoped_atomic_store_n(&host_state->supervisor,
                                    static_cast<uint32_t>(supervisor),
                                    __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        }
        if (mcu_control_predicate(log_enabled)) mcu_log_event(host_state, McuLogEvent::PlanBegin, 0u, 0u, 0u, state->plan_id,
                      state->node_count, 0u);
    }

    if (mcu_control_predicate(supervisor == McuSupervisorState::fault && !faulted)) {
        return 0u;
    }
    uint32_t active_completion = 0xffffffffu;
    uint32_t active_generation = 0u;
    uint32_t active_timing = 0xffffffffu;
    bool have_active = false;
    bool have_prepared = false;
    uint32_t prepared_pc = 0;
    uint64_t prepared_queue_slot = 0;
    uint32_t prepared_generation = 0;
    uint32_t prepared_timing = 0;
    bool prepared_barrier_zero = false;
    GpuMcuStagedPacket prepared_staged{};
    uint32_t pending_doorbell = 0;
    uint64_t last_published_slot = 0;
    uint64_t cached_read = ctx.cached_read;
    if (mcu_control_predicate(!ctx.write_base_valid && queue.read_index != nullptr)) {
        cached_read = mcu_read_index(queue);
    }
    bool issued_any = false;
    bool ring_immediate = false;
    uint32_t run_issues = 0;
    uint32_t prev_completion = 0xffffffffu;
    uint32_t prev_generation = 0u;
    uint64_t run_append_ahead = 0;
    uint64_t run_queue_empty = 0;
    uint64_t run_queue_full = 0;
    uint64_t run_refill = 0;
    uint64_t run_doorbell = 0;
    uint64_t run_max_ahead = 0;
    uint64_t run_wrap = 0;

    while (mcu_control_predicate(supervisor == McuSupervisorState::running)) {
        if (mcu_control_predicate(pc >= stop_pc)) {
            if (mcu_control_predicate(ctx.active_layer_count != 0u &&
                ctx.active_layer_idx + 1u < ctx.active_layer_count)) {
                ++ctx.active_layer_idx;
                const McuLayerScheduleEntry e =
                    state->layer_schedule[ctx.active_layer_idx];
                pc = e.entry_pc < node_count ? e.entry_pc : 0u;
                stop_pc = (e.stop_pc > pc && e.stop_pc <= node_count)
                              ? e.stop_pc
                              : node_count;
                ctx.active_entry_pc = pc;
                ctx.active_stop_pc = stop_pc;
                ctx.active_ptr_args_offset = e.ptr_args_byte_offset;
                ctx.active_bindings_offset = e.bindings_offset;
                ctx.active_rule_idx = e.rule_idx;
                ctx.region_seq = 0u;
                have_prepared = false;
                continue;
            }
            break;
        }
        if (mcu_control_predicate(pc >= node_count)) {
            mcu_fault(host_state, McuFaultCode::invalid_node, pc, 0u, 0u);
            faulted = true;
            break;
        }
        const uint32_t bind_pc =
            ctx.active_layer_count != 0u
                ? (ctx.active_bindings_offset + (pc - ctx.active_entry_pc))
                : pc;
        const uint64_t src_off = static_cast<uint64_t>(ctx.active_ptr_args_offset);
        McuPlanNode node = plan[pc];
        if (mcu_control_predicate((node.flags & kMcuNodeEnd) != 0u)) {
            break;
        }
        if (mcu_control_predicate((node.flags & kMcuNodeInWgpRouter) != 0u)) {
            if (mcu_control_predicate(runtime_bindings != nullptr && bind_pc < runtime_binding_count &&
                runtime_bindings[bind_pc].enabled == 0u)) {
                pc = node.next == kMcuNoNext ? pc + 1u : node.next;
                continue;
            }
            if (mcu_control_predicate(doorbell_mode == McuDoorbellMode::coalesce)) {
                mcu_flush_doorbell(host_state, log_enabled, queue, pc, last_published_slot,
                                   pending_doorbell, run_doorbell,
                                   debug_records, debug_record_count,
                                   ctx.dispatch_seq);
            }
            const McuKernargSourceDesc* src = mcu_kernarg_source(state, pc);
            if (mcu_control_predicate(mb == nullptr || src == nullptr || src->source == 0ull)) {
                mcu_fault(host_state, McuFaultCode::invalid_node, pc,
                          node.variant_id, 0u);
                faulted = true;
                break;
            }
            const auto* ptr_arg =
                reinterpret_cast<const McuPtrArg*>(src->source + src_off);
            mb->router_args =
                reinterpret_cast<const McuMoeDecodePlanArgs*>(ptr_arg->ptr);
            ctx.cached_read = cached_read;
            ctx.resume_pc = node.next == kMcuNoNext ? pc + 1u : node.next;
            ctx.resume_rule_idx =
                ctx.active_rule_idx != 0xFFFFFFFFu ? ctx.active_rule_idx
                                                   : node.input_slot;
            ctx.resume_active = 1u;
            ctx.supervisor = static_cast<uint32_t>(McuSupervisorState::running);
            return kMcuWgpCmdMoeDecodePlan;
        }
        if (mcu_control_predicate((node.flags & kMcuNodeInWgpCombineHc4) != 0u)) {
            if (mcu_control_predicate(runtime_bindings != nullptr && bind_pc < runtime_binding_count &&
                runtime_bindings[bind_pc].enabled == 0u)) {
                pc = node.next == kMcuNoNext ? pc + 1u : node.next;
                continue;
            }
            if (mcu_control_predicate(doorbell_mode == McuDoorbellMode::coalesce)) {
                mcu_flush_doorbell(host_state, log_enabled, queue, pc, last_published_slot,
                                   pending_doorbell, run_doorbell,
                                   debug_records, debug_record_count,
                                   ctx.dispatch_seq);
            }
            const McuKernargSourceDesc* src = mcu_kernarg_source(state, pc);
            if (mcu_control_predicate(mb == nullptr || src == nullptr || src->source == 0ull)) {
                mcu_fault(host_state, McuFaultCode::invalid_node, pc,
                          node.variant_id, 0u);
                faulted = true;
                break;
            }
            const auto* ptr_arg =
                reinterpret_cast<const McuPtrArg*>(src->source + src_off);
            mb->combine_args =
                reinterpret_cast<const ::shelf::kernel::MoeCombineHyperApplyArgs*>(
                    ptr_arg->ptr);
            ctx.cached_read = cached_read;
            ctx.resume_pc = node.next == kMcuNoNext ? pc + 1u : node.next;
            ctx.resume_rule_idx = 0xFFFFFFFFu;
            ctx.resume_active = 1u;
            ctx.supervisor = static_cast<uint32_t>(McuSupervisorState::running);
            return kMcuWgpCmdMoeCombineHc4;
        }
        if (mcu_control_predicate((node.flags & kMcuNodeInWgpMtpAccept) != 0u)) {
            if (mcu_control_predicate(runtime_bindings != nullptr && bind_pc < runtime_binding_count &&
                runtime_bindings[bind_pc].enabled == 0u)) {
                pc = node.next == kMcuNoNext ? pc + 1u : node.next;
                continue;
            }
            if (mcu_control_predicate(doorbell_mode == McuDoorbellMode::coalesce)) {
                mcu_flush_doorbell(host_state, log_enabled, queue, pc, last_published_slot,
                                   pending_doorbell, run_doorbell,
                                   debug_records, debug_record_count,
                                   ctx.dispatch_seq);
            }
            const McuKernargSourceDesc* src = mcu_kernarg_source(state, pc);
            if (mcu_control_predicate(mb == nullptr || src == nullptr || src->source == 0ull)) {
                mcu_fault(host_state, McuFaultCode::invalid_node, pc,
                          node.variant_id, 0u);
                faulted = true;
                break;
            }
            const auto* ptr_arg =
                reinterpret_cast<const McuPtrArg*>(src->source + src_off);
            mb->mtp_accept_args =
                reinterpret_cast<const McuMtpAcceptArgs*>(ptr_arg->ptr);
            ctx.cached_read = cached_read;
            ctx.resume_pc = node.next == kMcuNoNext ? pc + 1u : node.next;
            ctx.resume_rule_idx = 0xFFFFFFFFu;
            ctx.resume_active = 1u;
            ctx.supervisor = static_cast<uint32_t>(McuSupervisorState::running);
            return kMcuWgpCmdMtpAccept;
        }
        if (mcu_control_predicate((node.flags & kMcuNodeInWgpMtpDraftStep) != 0u)) {
            if (mcu_control_predicate(runtime_bindings != nullptr && bind_pc < runtime_binding_count &&
                runtime_bindings[bind_pc].enabled == 0u)) {
                pc = node.next == kMcuNoNext ? pc + 1u : node.next;
                continue;
            }
            if (mcu_control_predicate(doorbell_mode == McuDoorbellMode::coalesce)) {
                mcu_flush_doorbell(host_state, log_enabled, queue, pc, last_published_slot,
                                   pending_doorbell, run_doorbell,
                                   debug_records, debug_record_count,
                                   ctx.dispatch_seq);
            }
            const McuKernargSourceDesc* src = mcu_kernarg_source(state, pc);
            if (mcu_control_predicate(mb == nullptr || src == nullptr || src->source == 0ull)) {
                mcu_fault(host_state, McuFaultCode::invalid_node, pc,
                          node.variant_id, 0u);
                faulted = true;
                break;
            }
            const auto* ptr_arg =
                reinterpret_cast<const McuPtrArg*>(src->source + src_off);
            mb->mtp_draft_step_args =
                reinterpret_cast<const McuMtpDraftStepArgs*>(ptr_arg->ptr);
            ctx.cached_read = cached_read;
            ctx.resume_pc = node.next == kMcuNoNext ? pc + 1u : node.next;
            ctx.resume_rule_idx = 0xFFFFFFFFu;
            ctx.resume_active = 1u;
            ctx.supervisor = static_cast<uint32_t>(McuSupervisorState::running);
            return kMcuWgpCmdMtpDraftStep;
        }
        if (mcu_control_predicate((node.flags & kMcuNodeInWgpMetaGuard) != 0u)) {
            if (mcu_control_predicate(runtime_bindings != nullptr && bind_pc < runtime_binding_count &&
                runtime_bindings[bind_pc].enabled == 0u)) {
                pc = node.next == kMcuNoNext ? pc + 1u : node.next;
                continue;
            }
            const McuKernargSourceDesc* src = mcu_kernarg_source(state, pc);
            if (mcu_control_predicate(src == nullptr || src->source == 0ull)) {
                mcu_fault(host_state, McuFaultCode::invalid_node, pc,
                          node.variant_id, 0u);
                faulted = true;
                break;
            }
            const auto* ptr_arg =
                reinterpret_cast<const McuPtrArg*>(src->source + src_off);
            mb->meta_guard_args =
                reinterpret_cast<const McuMetaGuardArgs*>(ptr_arg->ptr);
            ctx.cached_read = cached_read;
            ctx.resume_pc = node.next == kMcuNoNext ? pc + 1u : node.next;
            ctx.resume_rule_idx = 0xFFFFFFFFu;
            ctx.resume_active = 1u;
            ctx.supervisor = static_cast<uint32_t>(McuSupervisorState::running);
            return kMcuWgpCmdMetaGuard;
        }
        if (mcu_control_predicate((node.flags & kMcuNodeMtpLoopBranch) != 0u)) {
            const McuKernargSourceDesc* src = mcu_kernarg_source(state, pc);
            if (mcu_control_predicate(src == nullptr || src->source == 0ull)) {
                mcu_fault(host_state, McuFaultCode::invalid_node, pc,
                          node.variant_id, 0u);
                faulted = true;
                break;
            }
            const auto* ptr_arg =
                reinterpret_cast<const McuPtrArg*>(src->source + src_off);
            const auto* flag_ptr = reinterpret_cast<const uint32_t*>(ptr_arg->ptr);
            const uint32_t cont = flag_ptr != nullptr
                ? __scoped_atomic_load_n(flag_ptr, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE)
                : 0u;
            if (mcu_control_predicate(node.variant_id == kMcuNoNext &&
                (flag_ptr == nullptr || (cont != kMcuNoNext && (cont < node.value || cont >= stop_pc))))) {
                mcu_fault(host_state, McuFaultCode::invalid_node, pc, node.variant_id, cont);
                faulted = true;
                break;
            }
            const bool take_branch =
                node.variant_id == kMcuNoNext ? (cont != kMcuNoNext) : (cont != 0u);
            if (mcu_control_predicate(take_branch)) {
                const uint32_t target_pc =
                    node.variant_id == kMcuNoNext ? cont : static_cast<uint32_t>(node.variant_id);
                if (mcu_control_predicate(target_pc <= pc)) {
                    ctx.region_seq = 0u;
                }
                pc = target_pc;
            } else {
                pc = node.next == kMcuNoNext ? pc + 1u : node.next;
            }
            continue;
        }
        if (mcu_control_predicate(runtime_bindings != nullptr && bind_pc < runtime_binding_count)) {
            const McuRuntimeNodeBinding binding = runtime_bindings[bind_pc];
            if (mcu_control_predicate(binding.enabled == 0u)) {
                uint32_t skip = node.next == kMcuNoNext ? pc + 1u : node.next;
                if (mcu_control_predicate(skip < node_count &&
                    (plan[skip].flags & kMcuNodeWait) != 0u &&
                    plan[skip].completion_slot == node.completion_slot)) {
                    skip = plan[skip].next == kMcuNoNext ? skip + 1u
                                                         : plan[skip].next;
                }
                pc = skip;
                continue;
            }
            node.variant_id = binding.variant_id;
            node.invocation_index = binding.invocation_index;
            if (mcu_control_predicate(binding.variant_override != 0xFFFFFFFFu)) {
                node.variant_id = static_cast<uint16_t>(binding.variant_override);
            }
        }

        if (mcu_control_predicate((node.flags & kMcuNodeDispatch) != 0u)) {
            if (mcu_control_predicate(node.variant_id >= variant_count)) {
                mcu_fault(host_state, McuFaultCode::invalid_variant, pc,
                          node.variant_id, 0u);
                faulted = true;
                break;
            }
            if (mcu_control_predicate(node.completion_slot >= completion_count)) {
                mcu_fault(host_state, McuFaultCode::invalid_node, pc,
                          node.variant_id, 0u);
                faulted = true;
                break;
            }
            if (mcu_control_predicate(kernarg_slot_count == 0u)) {
                mcu_fault(host_state, McuFaultCode::kernarg_slot_unavailable, pc,
                          node.variant_id, 0u);
                faulted = true;
                break;
            }
            if (mcu_control_predicate(node.variant_id >= retained_count)) {
                mcu_fault(host_state, McuFaultCode::invalid_variant, pc,
                          node.variant_id, 0u);
                faulted = true;
                break;
            }
            if (!mcu_kernarg_source_supported(state, pc)) {
                mcu_fault(host_state, McuFaultCode::invalid_node, pc,
                          node.variant_id, 0u);
                faulted = true;
                break;
            }

            if (mcu_control_predicate(issue_wait_running != 0u && run_issues == 1u &&
                prev_completion != 0xffffffffu && completions != nullptr)) {
                uint64_t start_spins = 0;
                for (;;) {
                    const uint32_t observed =
                        gpu_mcu_device_completion_observe(
                            completions + prev_completion);
                    const uint32_t observed_generation =
                        __scoped_atomic_load_n(
                            &completions[prev_completion].generation,
                            __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
                    const bool started =
                        observed_generation == prev_generation &&
                        (observed == static_cast<uint32_t>(
                                         GpuMcuDeviceCompletionState::running) ||
                         observed == static_cast<uint32_t>(
                                         GpuMcuDeviceCompletionState::complete));
                    if (mcu_control_predicate(started)) break;
                    if (__scoped_atomic_load_n(&host_state->stop_requested,
                                               __ATOMIC_ACQUIRE,
                                               __MEMORY_SCOPE_SYSTEM) != 0u) {
                        break;
                    }
                    if (++start_spins >= kMcuStartSpinLimit) break;
                    __builtin_amdgcn_s_sleep(4);
                }
            }

            const uint32_t timing_index =
                timing != nullptr && timing_count != 0u
                    ? static_cast<uint32_t>(ctx.dispatch_seq % timing_count)
                    : 0xffffffffu;
            const bool debug_on =
                debug_records != nullptr && debug_record_count != 0u;
            const uint64_t stage_start =
                (timing != nullptr && timing_index != 0xffffffffu) ? wall_clock64() : 0ull;

            uint64_t queue_slot = 0;
            uint32_t generation = 0;
            GpuMcuStagedPacket staged{};
            uint32_t record_flags = 0u;
            bool node_barrier_zero = false;
            bool prepared = have_prepared && prepared_pc == pc;
            if (mcu_control_predicate(prepared)) {
                queue_slot = prepared_queue_slot;
                generation = prepared_generation;
                staged = prepared_staged;
                node_barrier_zero = prepared_barrier_zero;
                have_prepared = false;
            } else {
                if (mcu_control_predicate(run_issues == 0u && publish_host_telemetry)) {
                    mcu_publish_counter(&host_state->region_start_ts,
                                        wall_clock64());
                }
                generation = static_cast<uint32_t>(ctx.dispatch_seq + 1u);
                uint32_t grid_override_x = 0u;
                uint32_t grid_override_y = 0u;
                uint32_t grid_override_z = 0u;
                uint32_t lds_override = 0u;
                if (mcu_control_predicate(runtime_bindings != nullptr &&
                    bind_pc < runtime_binding_count)) {
                    const McuRuntimeNodeBinding binding = runtime_bindings[bind_pc];
                    grid_override_x = binding.workgroup_count_x;
                    grid_override_y = binding.workgroup_count_y;
                    grid_override_z = binding.workgroup_count_z;
                    lds_override = binding.group_segment_size;
                }
                const uint64_t kernarg_addr = mcu_prepare_dispatch_kernarg(
                    host_state, state, &ctx, pc, bind_pc, generation,
                    active_generation, 0u);
                if (mcu_control_predicate(kernarg_addr == 0ull)) {
                    faulted = true;
                    break;
                }
                node_barrier_zero = (ctx.lds_cache_pad != 0u);
                if (mcu_control_predicate(timing != nullptr && timing_index != 0xffffffffu)) {
                    timing[timing_index].kernarg_build_end = wall_clock64();
                }
                if (mcu_control_predicate(!ctx.write_base_valid)) {
                    ctx.write_base = mcu_write_index(queue);
                    ctx.write_base_valid = true;
                }
                queue_slot = ctx.write_base + ctx.dispatch_seq;

                if (mcu_control_predicate(debug_on)) {
                    const uint64_t read_before = mcu_read_index(queue);
                    if (mcu_control_predicate(read_before == queue_slot)) {
                        record_flags |= kMcuRecordQueueEmpty;
                        ++run_queue_empty;
                        if (mcu_control_predicate(run_issues != 0u)) {
                            __scoped_atomic_store_n(
                                &host_state->mid_region_queue_empty_count,
                                __scoped_atomic_load_n(
                                    &host_state->mid_region_queue_empty_count,
                                    __ATOMIC_ACQUIRE,
                                    __MEMORY_SCOPE_SYSTEM) +
                                    1u,
                                __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
                        }
                    }
                    if (mcu_control_predicate(read_before != ctx.write_base &&
                                              aql_index_reached(read_before, ctx.write_base))) {
                        record_flags |= kMcuRecordRefill;
                        ++run_refill;
                    }
                    if (prev_completion != 0xffffffffu &&
                        completions != nullptr &&
                        !gpu_mcu_device_completion_matches(
                            completions + prev_completion, prev_generation)) {
                        record_flags |= kMcuRecordAppendAhead;
                        ++run_append_ahead;
                    }
                }

                if (mcu_control_predicate(pending_doorbell != 0u &&
                    doorbell_mode == McuDoorbellMode::coalesce)) {
                    const uint64_t eff_limit = verified::aqlFlushLimit(queue.size, queue_ahead_depth);
                    if (mcu_control_predicate(verified::aqlInFlight(queue_slot, cached_read) >= eff_limit)) {
                        cached_read = mcu_read_index(queue);
                        if (mcu_control_predicate(verified::aqlInFlight(queue_slot, cached_read) >= eff_limit &&
                            (static_cast<uint64_t>(pending_doorbell) >= eff_limit ||
                             aql_index_reached(cached_read, verified::aqlDoorbellIdx(queue_slot, pending_doorbell))))) {
                            mcu_flush_doorbell(host_state, log_enabled, queue, pc,
                                               last_published_slot,
                                               pending_doorbell, run_doorbell,
                                               debug_records, debug_record_count,
                                               ctx.dispatch_seq);
                        }
                    }
                }
                const auto space = mcu_make_queue_space(queue, queue_slot, queue_ahead_depth,
                                                         cached_read, &host_state->stop_requested);
                if (mcu_control_predicate(space == McuQueueSpace::stopped)) {
                    supervisor = McuSupervisorState::stopping;
                    break;
                }
                if (mcu_control_predicate(space == McuQueueSpace::timeout)) {
                    mcu_fault(host_state, McuFaultCode::queue_stage_failure, pc, node.variant_id, generation);
                    faulted = true;
                    break;
                }
                if (mcu_control_predicate(space == McuQueueSpace::waited)) {
                    record_flags |= kMcuRecordBackpressure;
                    ++run_queue_full;
                }
                if (mcu_control_predicate(ctx.dispatch_seq != 0u && (queue_slot % queue.size) == 0u)) {
                    record_flags |= kMcuRecordWrap;
                    ++run_wrap;
                }

                const GpuMcuRetainedPacket* templ = mcu_fetch_retained_packet(
                    state, lds, node.variant_id, &ctx);
                staged = gpu_mcu_aql_stage_retained_packet(
                    queue, queue_slot, *templ, kernarg_addr,
                    grid_override_x, grid_override_y, grid_override_z,
                    lds_override);
                if (mcu_control_predicate(log_enabled)) mcu_log_event(
                    host_state, McuLogEvent::DispatchPublish, pc, node.variant_id,
                    node.completion_slot, generation, queue_slot, kernarg_addr);
                if (mcu_control_predicate(debug_on)) {
                    const uint64_t read_after = mcu_read_index(queue);
                    const uint64_t occupancy = verified::aqlInFlight(verified::aqlNextWriteIndex(queue_slot), read_after);
                    if (mcu_control_predicate(occupancy > run_max_ahead)) run_max_ahead = occupancy;
                }
            }
            if (mcu_control_predicate(!prepared && timing != nullptr &&
                timing_index != 0xffffffffu)) {
                timing[timing_index].node_fetch_start = stage_start;
                timing[timing_index].packet_stage_end = wall_clock64();
            }

            bool ring = false;
            switch (doorbell_mode) {
                case McuDoorbellMode::per_packet:
                    ring = true;
                    break;
                case McuDoorbellMode::coalesce:
                    ++pending_doorbell;
                    if (mcu_control_predicate(!issued_any || ring_immediate ||
                        pending_doorbell >= doorbell_batch)) {
                        ring = true;
                        pending_doorbell = 0u;
                        ring_immediate = false;
                    }
                    break;
                case McuDoorbellMode::first_only:
                    ring = !issued_any;
                    break;
                default:
                    ring = true;
                    break;
            }

            const bool commit_barrier =
                (barrier != 0u) && !node_barrier_zero &&
                ((node.flags & kMcuNodeNoBarrier) == 0u);
            if (mcu_control_predicate(node_barrier_zero)) {
                record_flags |= kMcuRecordChained;
            }
            if (mcu_control_predicate((node.flags & kMcuNodeDynamicMoE) != 0u)) {
                record_flags |= kMcuRecordDynamicMoE;
            }
            if (mcu_control_predicate((node.flags & kMcuNodeSyncChain) != 0u)) {
                record_flags |= kMcuRecordSyncChain;
            }
            // 常駐開始直後はホストから転送した引数と初期化済みカウンターを
            // ワーカー側でもシステムスコープで取得する。次のパケットからは計画に従う。
            if (mcu_control_predicate(ctx.dispatch_seq == 0u && start_signal != nullptr &&
                                      !fast_agent)) {
                staged.publish_dw0 = (staged.publish_dw0 & ~(3u << kAqlDw0AcquireBit)) |
                    (static_cast<uint32_t>(AqlFenceScope::System) << kAqlDw0AcquireBit);
            }
            const bool need_commit_ts =
                (timing != nullptr && timing_index != 0xffffffffu) || debug_on;
            const uint64_t commit_start = need_commit_ts ? wall_clock64() : 0ull;
            (void)gpu_mcu_aql_commit_packet(queue, staged, verified::aqlNextWriteIndex(queue_slot),
                                            true, commit_barrier, ring);
            const uint64_t publish_ts = need_commit_ts ? wall_clock64() : 0ull;
            if (mcu_control_predicate(timing != nullptr && timing_index != 0xffffffffu)) {
                timing[timing_index].commit_start = commit_start;
                timing[timing_index].dw0_publish = publish_ts;
                timing[timing_index].doorbell = ring ? publish_ts : 0u;
            }
            if (mcu_control_predicate(ring)) {
                ++run_doorbell;
                if (mcu_control_predicate(log_enabled)) mcu_log_event(host_state, McuLogEvent::DispatchDoorbell, pc,
                              node.variant_id, node.completion_slot, generation,
                              queue_slot, 0u);
            }
            last_published_slot = queue_slot;
            issued_any = true;
            ++run_issues;

            if (mcu_control_predicate(debug_on)) {
                McuDispatchRecord rec{};
                rec.dispatch_seq = ctx.dispatch_seq;
                rec.publish_ts = publish_ts;
                rec.doorbell_ts = ring ? publish_ts : 0u;
                rec.generation = generation;
                rec.ring_slot =
                    static_cast<uint32_t>(queue_slot % queue.size);
                rec.flags =
                    record_flags | (ring ? kMcuRecordDoorbell : 0u);
                debug_records[ctx.dispatch_seq % debug_record_count] = rec;
            }

            prev_completion = node.completion_slot;
            prev_generation = generation;
            active_completion = node.completion_slot;
            active_generation = generation;
            active_timing = timing_index;
            have_active = true;
            ++ctx.dispatches_committed;
            ++ctx.dispatch_seq;

            if (mcu_control_predicate((node.flags & kMcuNodeSyncChain) != 0u)) {
                if (mcu_control_predicate(doorbell_mode == McuDoorbellMode::coalesce)) {
                    mcu_flush_doorbell(host_state, log_enabled, queue, pc, last_published_slot,
                                       pending_doorbell, run_doorbell,
                                       debug_records, debug_record_count,
                                       ctx.dispatch_seq);
                }
                const uint16_t eff_rule =
                    ctx.active_rule_idx != 0xFFFFFFFFu
                        ? static_cast<uint16_t>(ctx.active_rule_idx)
                        : node.input_slot;
                const uint32_t resolve_rc = mcu_resolve_moe_dynamic_rule(
                    host_state, state, &ctx, pc, node.flags, eff_rule,
                    node.completion_slot, generation);
                if (mcu_control_predicate(resolve_rc != 0u)) {
                    if (mcu_control_predicate(resolve_rc == 2u)) {
                        supervisor = McuSupervisorState::stopping;
                    } else {
                        faulted = true;
                    }
                    break;
                }
                ring_immediate = true;
            }

            const uint32_t next_pc =
                node.next == kMcuNoNext ? pc + 1u : node.next;
            uint32_t prefetch_pc = kMcuNoNext;
            bool crossed_wait = false;
            if (mcu_control_predicate(prepared_enabled != 0u && (node.flags & kMcuNodeSyncChain) == 0u)) {
                for (uint32_t cursor = next_pc, guard = 0u;
                     cursor < stop_pc && guard < node_count; ++guard) {
                    const McuPlanNode cand = plan[cursor];
                    if (mcu_control_predicate((cand.flags & kMcuNodeEnd) != 0u)) break;
                    if (mcu_control_predicate((cand.flags & (kMcuNodeDynamicMoE | kMcuNodeInWgpRouter | kMcuNodeInWgpCombineHc4 | kMcuNodeInWgpMtpAccept | kMcuNodeInWgpMtpDraftStep | kMcuNodeInWgpMetaGuard | kMcuNodeMtpLoopBranch | kMcuNodeWaitChain)) != 0u)) break;
                    if (mcu_control_predicate((cand.flags & kMcuNodeWait) != 0u)) {
                        crossed_wait = true;
                        cursor = cand.next == kMcuNoNext ? cursor + 1u
                                                         : cand.next;
                        continue;
                    }
                    if (mcu_control_predicate((cand.flags & kMcuNodeDispatch) != 0u)) {
                        const uint32_t cand_bind =
                            ctx.active_layer_count != 0u
                                ? (ctx.active_bindings_offset +
                                   (cursor - ctx.active_entry_pc))
                                : cursor;
                        if (mcu_control_predicate(runtime_bindings != nullptr &&
                            cand_bind < runtime_binding_count &&
                            runtime_bindings[cand_bind].enabled == 0u)) {
                            cursor = cand.next == kMcuNoNext ? cursor + 1u
                                                             : cand.next;
                            continue;
                        }
                        prefetch_pc = cursor;
                        break;
                    }
                    cursor = cand.next == kMcuNoNext ? cursor + 1u : cand.next;
                }
            }
            if (mcu_control_predicate(prefetch_pc != kMcuNoNext)) {
                const uint32_t next_pc_dispatch = prefetch_pc;
                const uint32_t next_bind_pc =
                    ctx.active_layer_count != 0u
                        ? (ctx.active_bindings_offset +
                           (next_pc_dispatch - ctx.active_entry_pc))
                        : next_pc_dispatch;
                McuPlanNode next_node = plan[next_pc_dispatch];
                if (mcu_control_predicate(runtime_bindings != nullptr &&
                    next_bind_pc < runtime_binding_count)) {
                    const McuRuntimeNodeBinding binding =
                        runtime_bindings[next_bind_pc];
                    next_node.variant_id = binding.variant_id;
                    next_node.invocation_index = binding.invocation_index;
                    if (mcu_control_predicate(binding.variant_override != 0xFFFFFFFFu)) {
                        next_node.variant_id =
                            static_cast<uint16_t>(binding.variant_override);
                    }
                }
                if (next_node.variant_id < variant_count &&
                    kernarg_slot_count != 0u &&
                    next_node.completion_slot < completion_count &&
                    next_node.variant_id < retained_count &&
                    mcu_kernarg_source_supported(state, next_pc_dispatch)) {
                    const uint32_t next_generation =
                        static_cast<uint32_t>(ctx.dispatch_seq + 1u);
                    uint32_t next_grid_x = 0u;
                    uint32_t next_grid_y = 0u;
                    uint32_t next_grid_z = 0u;
                    uint32_t next_lds_override = 0u;
                    if (mcu_control_predicate(runtime_bindings != nullptr &&
                        next_bind_pc < runtime_binding_count)) {
                        const McuRuntimeNodeBinding binding =
                            runtime_bindings[next_bind_pc];
                        next_grid_x = binding.workgroup_count_x;
                        next_grid_y = binding.workgroup_count_y;
                        next_grid_z = binding.workgroup_count_z;
                        next_lds_override = binding.group_segment_size;
                    }
                    const uint64_t next_kernarg_addr = mcu_prepare_dispatch_kernarg(
                        host_state, state, &ctx, next_pc_dispatch, next_bind_pc,
                        next_generation, active_generation, crossed_wait ? 1u : 0u);
                    if (mcu_control_predicate(next_kernarg_addr == 0ull)) {
                        faulted = true;
                        break;
                    }
                    prepared_barrier_zero = (ctx.lds_cache_pad != 0u);
                    const uint64_t prefetch_kernarg_end =
                        (timing != nullptr && timing_count != 0u) ? wall_clock64() : 0ull;
                    const uint64_t next_slot = ctx.write_base + ctx.dispatch_seq;
                    if (mcu_control_predicate(pending_doorbell != 0u &&
                        doorbell_mode == McuDoorbellMode::coalesce)) {
                        const uint64_t eff_limit = verified::aqlFlushLimit(queue.size, queue_ahead_depth);
                        if (mcu_control_predicate(verified::aqlInFlight(next_slot, cached_read) >= eff_limit)) {
                            cached_read = mcu_read_index(queue);
                            if (mcu_control_predicate(verified::aqlInFlight(next_slot, cached_read) >= eff_limit &&
                                (static_cast<uint64_t>(pending_doorbell) >= eff_limit ||
                                 aql_index_reached(cached_read, verified::aqlDoorbellIdx(next_slot, pending_doorbell))))) {
                                mcu_flush_doorbell(host_state, log_enabled, queue, next_pc_dispatch,
                                                   last_published_slot,
                                                   pending_doorbell, run_doorbell,
                                                   debug_records,
                                                   debug_record_count,
                                                   ctx.dispatch_seq);
                            }
                        }
                    }
                    const auto space = mcu_make_queue_space(queue, next_slot, queue_ahead_depth,
                                                             cached_read, &host_state->stop_requested);
                    if (mcu_control_predicate(space == McuQueueSpace::stopped)) {
                        supervisor = McuSupervisorState::stopping;
                        break;
                    }
                    if (mcu_control_predicate(space == McuQueueSpace::timeout)) {
                        mcu_fault(host_state, McuFaultCode::queue_stage_failure, next_pc_dispatch,
                                  next_node.variant_id, next_generation);
                        faulted = true;
                        break;
                    }
                    const GpuMcuRetainedPacket* next_templ = mcu_fetch_retained_packet(
                        state, lds, next_node.variant_id, &ctx);
                    const uint64_t prep_start =
                        (timing != nullptr && timing_count != 0u) ? wall_clock64() : 0ull;
                    prepared_staged = gpu_mcu_aql_stage_retained_packet(
                        queue, next_slot, *next_templ, next_kernarg_addr,
                        next_grid_x, next_grid_y, next_grid_z,
                        next_lds_override);
                    prepared_queue_slot = next_slot;
                    prepared_generation = next_generation;
                    prepared_pc = next_pc_dispatch;
                    prepared_timing =
                        timing != nullptr && timing_count != 0u
                            ? static_cast<uint32_t>(ctx.dispatch_seq % timing_count)
                            : 0xffffffffu;
                    if (mcu_control_predicate(timing != nullptr &&
                        prepared_timing != 0xffffffffu)) {
                        timing[prepared_timing].node_fetch_start = prep_start;
                        timing[prepared_timing].kernarg_build_end =
                            prefetch_kernarg_end;
                        timing[prepared_timing].packet_stage_end =
                            wall_clock64();
                    }
                    if (mcu_control_predicate(log_enabled)) mcu_log_event(
                        host_state, McuLogEvent::DispatchPublish, next_pc_dispatch,
                        next_node.variant_id, next_node.completion_slot,
                        next_generation, next_slot, next_kernarg_addr);
                    have_prepared = true;
                }
            }
            pc = next_pc;
            continue;
        }

        if (mcu_control_predicate((node.flags & kMcuNodeWaitChain) != 0u)) {
            if (mcu_control_predicate(doorbell_mode == McuDoorbellMode::coalesce)) {
                mcu_flush_doorbell(host_state, log_enabled, queue, pc, last_published_slot,
                                   pending_doorbell, run_doorbell,
                                   debug_records, debug_record_count,
                                   ctx.dispatch_seq);
            }
            const uint32_t wait_rc =
                mcu_wait_chain_counter(host_state, state, &ctx, pc, node.flags, mb->wait_ema);
            if (mcu_control_predicate(wait_rc != 0u)) {
                if (mcu_control_predicate(wait_rc == 2u)) {
                    supervisor = McuSupervisorState::stopping;
                } else {
                    faulted = true;
                }
                break;
            }
            ++ctx.completions_observed;
            ring_immediate = true;
            pc = node.next == kMcuNoNext ? pc + 1u : node.next;
            continue;
        }

        if (mcu_control_predicate((node.flags & kMcuNodeWait) != 0u)) {
            const uint64_t observed_generation =
                have_active && active_completion < completion_count
                    ? static_cast<uint64_t>(__scoped_atomic_load_n(
                          &completions[active_completion].generation,
                          __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE))
                    : 0ull;
            if (mcu_control_predicate(log_enabled)) mcu_log_event(host_state, McuLogEvent::WaitBegin, pc, node.variant_id,
                          node.completion_slot, active_generation,
                          have_active ? 1ull : 0ull, observed_generation);
            if (mcu_control_predicate(!have_active || node.completion_slot != active_completion)) {
                if (mcu_control_predicate(log_enabled)) mcu_log_event(host_state, McuLogEvent::CompletionSlotMismatch, pc,
                              node.variant_id, node.completion_slot,
                              active_generation, have_active ? 1ull : 0ull,
                              active_completion);
                mcu_fault(host_state,
                          McuFaultCode::completion_wait_state_mismatch, pc,
                          node.variant_id, active_generation);
                faulted = true;
                break;
            }
            if (mcu_control_predicate(doorbell_mode == McuDoorbellMode::coalesce)) {
                mcu_flush_doorbell(host_state, log_enabled, queue, pc, last_published_slot,
                                   pending_doorbell, run_doorbell,
                                   debug_records, debug_record_count,
                                   ctx.dispatch_seq);
            }
            uint64_t spins = 0;
            mcu_set_wave_prio<0>();
            while (!gpu_mcu_device_completion_matches(
                completions + active_completion, active_generation)) {
                if ((spins & kMcuCompletionStopCheckMask) == 0u) {
                    if (__scoped_atomic_load_n(&host_state->stop_requested,
                                               __ATOMIC_ACQUIRE,
                                               __MEMORY_SCOPE_SYSTEM) != 0u) {
                        supervisor = McuSupervisorState::stopping;
                        break;
                    }
                }
                if (++spins >= kMcuCompletionSpinLimit) {
                    if (mcu_control_predicate(log_enabled)) mcu_log_event(host_state, McuLogEvent::WaitSpinTimeout, pc,
                                  node.variant_id, active_completion,
                                  active_generation, spins,
                                  static_cast<uint64_t>(active_completion));
                    mcu_fault(host_state,
                              McuFaultCode::completion_generation_mismatch,
                              pc, node.variant_id, active_generation);
                    faulted = true;
                    break;
                }
                __builtin_amdgcn_s_sleep(4);
            }
            mcu_set_wave_prio<3>();
            if (mcu_control_predicate(faulted || supervisor == McuSupervisorState::stopping)) {
                break;
            }
            if (mcu_control_predicate(log_enabled)) mcu_log_event(host_state, McuLogEvent::WaitComplete, pc,
                          node.variant_id, active_completion, active_generation,
                          spins, ctx.completions_observed);
            if (mcu_control_predicate(timing != nullptr && active_timing != 0xffffffffu)) {
                timing[active_timing].dependency_ready = wall_clock64();
            }
            ++ctx.completions_observed;
            have_active = false;
            active_completion = 0xffffffffu;
            if (mcu_control_predicate(!have_prepared)) {
                ctx.chain_prev_was_chained = 0u;
            }
            pc = node.next == kMcuNoNext ? pc + 1u : node.next;
            continue;
        }

        mcu_fault(host_state, McuFaultCode::invalid_node, pc, node.variant_id, 0u);
        faulted = true;
        break;
    }

    ctx.cached_read = cached_read;

    if (mcu_control_predicate(doorbell_mode == McuDoorbellMode::coalesce)) {
        mcu_flush_doorbell(host_state, log_enabled, queue, pc, last_published_slot,
                           pending_doorbell, run_doorbell,
                           debug_records, debug_record_count,
                           ctx.dispatch_seq);
    }

    if (mcu_control_predicate(faulted)) {
        mcu_publish_done(state, ctx.run_consumed,
                         __scoped_atomic_load_n(&host_state->fault_code,
                                                __ATOMIC_ACQUIRE,
                                                __MEMORY_SCOPE_SYSTEM));
        supervisor = McuSupervisorState::fault;
        ctx.supervisor = static_cast<uint32_t>(supervisor);
        return 1u;
    } else if (mcu_control_predicate(supervisor == McuSupervisorState::stopping)) {
        ctx.supervisor = static_cast<uint32_t>(supervisor);
        return 1u;
    } else {
        if (mcu_control_predicate(publish_host_telemetry)) {
            mcu_publish_counter(&host_state->region_end_ts, wall_clock64());
        }
        mcu_publish_done(state, ctx.run_consumed, 0u);
        ++ctx.plans_started;
        if (mcu_control_predicate(log_enabled)) mcu_log_event(host_state, McuLogEvent::PlanEnd, 0u, 0u, 0u, 0u,
                      ctx.dispatches_committed, ctx.completions_observed);
        if (mcu_control_predicate(publish_host_telemetry)) {
            mcu_publish_counter(&host_state->dispatches_committed,
                                ctx.dispatches_committed);
            mcu_publish_counter(&host_state->completions_observed,
                                ctx.completions_observed);
            mcu_publish_counter(&host_state->sync_wait_ticks,
                                ctx.sync_wait_ticks_total);
        }
        if (mcu_control_predicate(debug_records != nullptr && debug_record_count != 0u)) {
            ctx.append_ahead_total += run_append_ahead;
            ctx.queue_empty_total += run_queue_empty;
            ctx.queue_full_total += run_queue_full;
            ctx.refill_total += run_refill;
            ctx.doorbell_total += run_doorbell;
            if (mcu_control_predicate(run_max_ahead > ctx.max_ahead_total)) {
                ctx.max_ahead_total = run_max_ahead;
            }
            ctx.wrap_total += run_wrap;
            mcu_publish_counter(&host_state->append_ahead_count,
                                ctx.append_ahead_total);
            mcu_publish_counter(&host_state->queue_empty_count,
                                ctx.queue_empty_total);
            mcu_publish_counter(&host_state->backpressure_wait_count,
                                ctx.queue_full_total);
            mcu_publish_counter(&host_state->refill_count, ctx.refill_total);
            mcu_publish_counter(&host_state->doorbell_count, ctx.doorbell_total);
            mcu_publish_counter(&host_state->max_ahead, ctx.max_ahead_total);
            mcu_publish_counter(&host_state->wrap_count, ctx.wrap_total);
        }
        if (mcu_control_predicate(publish_host_telemetry)) {
            mcu_publish_counter(&host_state->plans_started, ctx.plans_started);
        }
        supervisor = McuSupervisorState::idle;
        ctx.supervisor = static_cast<uint32_t>(supervisor);
        if (mcu_control_predicate(publish_host_telemetry)) {
            __scoped_atomic_store_n(&host_state->supervisor,
                                    static_cast<uint32_t>(supervisor),
                                    __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        }
        return 1u;
    }
}
