__device__ __forceinline__ uint32_t mcu_supervisor_step(
    GpuMcuFsmState* host_state,
    GpuMcuFsmState* cfg,
    GpuMcuFsmRunContext* lds_ctx,
    GpuMcuRetainedPacket* lds,
    McuWgpMailbox* mb) {
    GpuMcuFsmRunContext& ctx = *lds_ctx;
    const bool fast_agent = cfg->external_signal_agent_scope != 0u;
    const uint32_t idle_sleep = cfg->idle_sleep;
    for (;;) {
        if (!fast_agent || (ctx.iterations & 0xffu) == 0u) {
            if (verified::sync::load_u32_acquire_system(&host_state->stop_requested) != 0u) {
                return kMcuWgpCmdExit;
            }
        }
        ++ctx.iterations;
        if (!fast_agent && (ctx.iterations & 0x3ffu) == 0u) {
            ++ctx.heartbeat;
            mcu_publish_counter(&host_state->heartbeat, ctx.heartbeat);
            mcu_publish_counter(&host_state->iterations, ctx.iterations);
        }
        const uint32_t rc = mcu_run_once(host_state, cfg, lds_ctx, lds, mb);
        if (rc == kMcuWgpCmdMoeDecodePlan || rc == kMcuWgpCmdMoeCombineHc4 ||
            rc == kMcuWgpCmdMtpAccept || rc == kMcuWgpCmdMtpDraftStep) {
            return rc;
        }
        if (rc != 0u) continue;
        mcu_set_wave_prio<0>();
        if (idle_sleep >= 64u) {
            __builtin_amdgcn_s_sleep(64);
        } else if (idle_sleep >= 32u) {
            __builtin_amdgcn_s_sleep(32);
        } else if (idle_sleep <= 1u) {
            __builtin_amdgcn_s_sleep(1);
        } else {
            __builtin_amdgcn_s_sleep(8);
        }
        mcu_set_wave_prio<3>();
    }
}

__device__ __forceinline__ void gpu_mcu_fsm_kernel_body(
    GpuMcuFsmState* host_state) {
    constexpr uint32_t kLdsMaxPlanNodes = 64u;
    constexpr uint32_t kLdsMaxVariants = 36u;
    extern __shared__ unsigned char shared_bytes[];
    auto* lds = reinterpret_cast<GpuMcuRetainedPacket*>(shared_bytes);
    __shared__ alignas(64) unsigned char lds_cfg_bytes[sizeof(GpuMcuFsmState)];
    __shared__ alignas(64) unsigned char lds_ctx_bytes[sizeof(GpuMcuFsmRunContext)];
    __shared__ alignas(16) unsigned char lds_plan_bytes[kLdsMaxPlanNodes * sizeof(McuPlanNode)];
    __shared__ alignas(16) unsigned char lds_src_bytes[kLdsMaxPlanNodes * sizeof(McuKernargSourceDesc)];
    __shared__ alignas(16) unsigned char lds_var_bytes[kLdsMaxVariants * sizeof(McuKernelVariantDesc)];
    __shared__ McuWgpMailbox wgp_mb;
    auto* cfg = reinterpret_cast<GpuMcuFsmState*>(lds_cfg_bytes);
    auto* lds_ctx = reinterpret_cast<GpuMcuFsmRunContext*>(lds_ctx_bytes);
    auto* lds_plan = reinterpret_cast<McuPlanNode*>(lds_plan_bytes);
    auto* lds_srcs = reinterpret_cast<McuKernargSourceDesc*>(lds_src_bytes);
    auto* lds_vars = reinterpret_cast<McuKernelVariantDesc*>(lds_var_bytes);

    mcu_set_wave_prio<3>();
    if (threadIdx.x < 64u) {
        wgp_mb.wait_ema[threadIdx.x] = 0u;
    }

    if (threadIdx.x == 0u) {
        *cfg = *host_state;
        *lds_ctx = GpuMcuFsmRunContext{};
        if (cfg->external_start_signal != nullptr) {
            lds_ctx->run_consumed = static_cast<uint64_t>(cfg->external_epoch_seen);
        }
        wgp_mb.cmd = kMcuWgpCmdContinue;
        wgp_mb.out_active_groups = 0u;
        wgp_mb.out_max_rows = 0u;
        wgp_mb.router_args = nullptr;
        wgp_mb.combine_args = nullptr;
        wgp_mb.mtp_accept_args = nullptr;
        wgp_mb.mtp_draft_step_args = nullptr;
        wgp_mb.runtime_bindings = cfg->runtime_node_bindings;
        wgp_mb.runtime_binding_count = cfg->runtime_node_binding_count;
    }
    __syncthreads();

    if (cfg->plan != nullptr && cfg->node_count <= kLdsMaxPlanNodes) {
        for (uint32_t i = threadIdx.x; i < cfg->node_count; i += blockDim.x) {
            lds_plan[i] = cfg->plan[i];
        }
    }
    if (cfg->kernarg_sources != nullptr &&
        cfg->kernarg_source_count <= kLdsMaxPlanNodes) {
        for (uint32_t i = threadIdx.x; i < cfg->kernarg_source_count; i += blockDim.x) {
            lds_srcs[i] = cfg->kernarg_sources[i];
        }
    }
    if (cfg->variants != nullptr && cfg->variant_count <= kLdsMaxVariants) {
        for (uint32_t i = threadIdx.x; i < cfg->variant_count; i += blockDim.x) {
            lds_vars[i] = cfg->variants[i];
        }
    }
    if (cfg->template_source == 1u && cfg->retained_count != 0u) {
        const uint32_t lanes = blockDim.x;
        if (cfg->copy_lanes <= 1u) {
            if (threadIdx.x == 0u) {
                for (uint32_t i = 0; i < cfg->retained_count; ++i) {
                    lds[i] = cfg->retained_vram[i];
                }
            }
        } else {
            for (uint32_t i = threadIdx.x; i < cfg->retained_count; i += lanes) {
                lds[i] = cfg->retained_vram[i];
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        if (cfg->plan != nullptr && cfg->node_count <= kLdsMaxPlanNodes) {
            cfg->plan = lds_plan;
        }
        if (cfg->kernarg_sources != nullptr &&
            cfg->kernarg_source_count <= kLdsMaxPlanNodes) {
            cfg->kernarg_sources = lds_srcs;
        }
        if (cfg->variants != nullptr && cfg->variant_count <= kLdsMaxVariants) {
            cfg->variants = lds_vars;
        }
        if (cfg->startup_probe_enabled != 0u && cfg->queue.ring_base != nullptr &&
            cfg->queue.write_index != nullptr && cfg->queue.read_index != nullptr &&
            cfg->queue.size != 0u && (cfg->queue.size & (cfg->queue.size - 1u)) == 0u) {
            const uint64_t slot = mcu_write_index(cfg->queue);
            const uint64_t cur_read = mcu_read_index(cfg->queue);
            const bool emit_dispatch = (cfg->startup_probe_dispatch_enabled != 0u);
            const uint32_t probe_packets = emit_dispatch ? 2u : 1u;
            if (verified::aqlHasPacketSpace(slot, cur_read, probe_packets, cfg->queue.size)) {
                uint64_t barrier_slot = slot;
                if (emit_dispatch) {
                    const GpuMcuStagedPacket staged = gpu_mcu_aql_stage_retained_packet(
                        cfg->queue, slot, cfg->startup_probe_packet, 0ull, 0u, 0u, 0u, 0u);
                    barrier_slot = verified::aqlNextWriteIndex(slot);
                    verified::sync::aql_commit_dw0_widx_doorbell_ex(
                        staged.packet,
                        staged.publish_dw0,
                        cfg->queue.write_index,
                        barrier_slot,
                        cfg->queue.hw_doorbell_addr,
                        true,
                        false,
                        [&](uint64_t pkt_idx) noexcept {
                            ring_aql_doorbell_fallback(cfg->queue.doorbell_handle, pkt_idx);
                        });
                }
                unsigned char* pkt = aql_packet_at(cfg->queue, barrier_slot);
                const uint64_t next_widx = verified::aqlNextWriteIndex(barrier_slot);
                verified::sync::aql_stage_stop_barrier_body(pkt, 0ull);
                verified::sync::aql_commit_dw0_widx_doorbell_ex(
                    pkt,
                    make_barrier_and_dw0(AqlFenceScope::System, AqlFenceScope::System),
                    cfg->queue.write_index,
                    next_widx,
                    cfg->queue.hw_doorbell_addr,
                    true,
                    true,
                    [&](uint64_t pkt_idx) noexcept {
                        ring_aql_doorbell_fallback(cfg->queue.doorbell_handle, pkt_idx);
                    });
                lds_ctx->write_base = next_widx;
                lds_ctx->write_base_valid = true;
                lds_ctx->dispatch_seq = 0u;
                lds_ctx->cached_read = cur_read;
                mcu_publish_counter(&host_state->startup_probe_target, next_widx);
                verified::sync::publish_u32_release_system(&host_state->startup_probe_submitted, 1u);
            }
        }
        verified::sync::publish_u32_release_system(&host_state->started, 1u);
    }
    __syncthreads();

    for (;;) {
        if (threadIdx.x == 0u) {
            wgp_mb.cmd =
                mcu_supervisor_step(host_state, cfg, lds_ctx, lds, &wgp_mb);
        }
        __syncthreads();
        const uint32_t cmd = wgp_mb.cmd;
        if (cmd == kMcuWgpCmdExit) {
            break;
        }
        if (cmd == kMcuWgpCmdMoeDecodePlan) {
            mcu_in_wgp_moe_decode_plan(&wgp_mb);
        } else if (cmd == kMcuWgpCmdMoeCombineHc4) {
            mcu_in_wgp_moe_combine_hc4(&wgp_mb);
        } else if (cmd == kMcuWgpCmdMtpAccept) {
            mcu_in_wgp_mtp_accept(&wgp_mb);
        } else if (cmd == kMcuWgpCmdMtpDraftStep) {
            const McuMtpDraftStepArgs* da = wgp_mb.mtp_draft_step_args;
            if (da != nullptr && (da->step_idx == 0u || da->step_idx == 1u) &&
                da->tree_m13 != nullptr && da->tree_m13->active != 0u) {
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                verified::sync::inv_scalar_cache_gfx12();
                mcu_in_wgp_mtp_draft_step_tree_m13(da, &wgp_mb, threadIdx.x);
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
                verified::sync::inv_scalar_cache_gfx12();
            } else {
                if (da != nullptr && da->step_idx == 2u &&
                    da->rollback_pending_ptr != nullptr && *da->rollback_pending_ptr != 0u &&
                    da->rollback_args != nullptr && da->rollback_args->tree_commit_mode != 0u) {
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                    verified::sync::inv_scalar_cache_gfx12();
                    mcu_in_wgp_qsa_commit_tree(da->rollback_args, threadIdx.x);
                    __syncthreads();
                }
                mcu_in_wgp_mtp_draft_step(&wgp_mb);
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0u) {
        const uint64_t stop_sig =
            verified::sync::load_u64_acquire_system(&host_state->stop_barrier_signal_handle);
        if (stop_sig != 0ull && cfg->queue.ring_base != nullptr &&
            cfg->queue.write_index != nullptr && cfg->queue.read_index != nullptr &&
            cfg->queue.size != 0u && (cfg->queue.size & (cfg->queue.size - 1u)) == 0u) {
            const uint64_t slot = lds_ctx->write_base_valid
                ? (lds_ctx->write_base + lds_ctx->dispatch_seq)
                : mcu_write_index(cfg->queue);
            bool has_space = false;
            for (uint32_t spins = 0u; spins < 100000u; ++spins) {
                if (verified::aqlHasPacketSpace(slot, mcu_read_index(cfg->queue), 1u, cfg->queue.size)) {
                    has_space = true;
                    break;
                }
                __builtin_amdgcn_s_sleep(8);
            }
            if (has_space) {
                unsigned char* pkt = aql_packet_at(cfg->queue, slot);
                const uint64_t next_widx = verified::aqlNextWriteIndex(slot);
                verified::sync::aql_stage_stop_barrier_body(pkt, stop_sig);
                verified::sync::aql_commit_dw0_widx_doorbell_ex(
                    pkt,
                    make_barrier_and_dw0(AqlFenceScope::System, AqlFenceScope::System),
                    cfg->queue.write_index,
                    next_widx,
                    cfg->queue.hw_doorbell_addr,
                    true,
                    true,
                    [&](uint64_t pkt_idx) noexcept {
                        ring_aql_doorbell_fallback(cfg->queue.doorbell_handle, pkt_idx);
                    });
                mcu_publish_counter(&host_state->stop_barrier_target, next_widx);
                verified::sync::publish_u32_release_system(&host_state->stop_barrier_submitted, 1u);
            }
        }
        if (cfg->external_start_signal != nullptr) {
            verified::sync::publish_u32_release_system(
                &host_state->external_epoch_seen,
                static_cast<uint32_t>(lds_ctx->run_consumed));
        }
        mcu_publish_counter(&host_state->dispatches_committed,
                            lds_ctx->dispatches_committed);
        mcu_publish_counter(&host_state->completions_observed,
                            lds_ctx->completions_observed);
        mcu_publish_counter(&host_state->sync_wait_ticks,
                            lds_ctx->sync_wait_ticks_total);
        mcu_publish_counter(&host_state->plans_started, lds_ctx->plans_started);
        verified::sync::publish_u32_release_system(&host_state->supervisor, lds_ctx->supervisor);
        verified::sync::publish_u32_release_system(&host_state->started, 0u);
    }
}

__global__ __launch_bounds__(256, 1) void gpu_mcu_fsm_kernel(
    GpuMcuFsmState* state) {
    gpu_mcu_fsm_kernel_body(state);
}

uint32_t load_u32(const uint32_t* ptr) {
    return std::atomic_ref<uint32_t>(*const_cast<uint32_t*>(ptr))
        .load(std::memory_order_acquire);
}

uint64_t load_u64(const uint64_t* ptr) {
    return std::atomic_ref<uint64_t>(*const_cast<uint64_t*>(ptr))
        .load(std::memory_order_acquire);
}

void store_u64(uint64_t* ptr, uint64_t value) {
    std::atomic_ref<uint64_t>(*ptr).store(value, std::memory_order_release);
}
