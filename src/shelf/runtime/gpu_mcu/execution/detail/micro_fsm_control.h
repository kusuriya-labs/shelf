__device__ __forceinline__ uint32_t mcu_supervisor_step(
    GpuMcuFsmState* state,
    GpuMcuRetainedPacket* lds,
    McuWgpMailbox* mb) {
    GpuMcuFsmRunContext& ctx =
        state->device_run_ctx != nullptr ? *state->device_run_ctx : state->run_ctx;
    const bool fast_agent = state->external_signal_agent_scope != 0u;
    const uint32_t idle_sleep = state->idle_sleep;
    for (;;) {
        if (!fast_agent || (ctx.iterations & 0xffu) == 0u) {
            if (__scoped_atomic_load_n(&state->stop_requested, __ATOMIC_ACQUIRE,
                                       __MEMORY_SCOPE_SYSTEM) != 0u) {
                return kMcuWgpCmdExit;
            }
        }
        ++ctx.iterations;
        if (!fast_agent && (ctx.iterations & 0x3ffu) == 0u) {
            ++ctx.heartbeat;
            mcu_publish_counter(&state->heartbeat, ctx.heartbeat);
            mcu_publish_counter(&state->iterations, ctx.iterations);
        }
        const uint32_t rc = mcu_run_once(state, lds, mb);
        if (rc == kMcuWgpCmdMoeDecodePlan) {
            return kMcuWgpCmdMoeDecodePlan;
        }
        if (rc != 0u) continue;
        if (idle_sleep >= 64u) {
            __builtin_amdgcn_s_sleep(64);
        } else if (idle_sleep >= 32u) {
            __builtin_amdgcn_s_sleep(32);
        } else if (idle_sleep <= 1u) {
            __builtin_amdgcn_s_sleep(1);
        } else {
            __builtin_amdgcn_s_sleep(8);
        }
    }
}

__device__ __forceinline__ void gpu_mcu_fsm_kernel_body(GpuMcuFsmState* state) {
    extern __shared__ unsigned char shared_bytes[];
    auto* lds = reinterpret_cast<GpuMcuRetainedPacket*>(shared_bytes);
    __shared__ McuWgpMailbox wgp_mb;

    if (state->template_source != 0u && state->retained_count != 0u) {
        const uint32_t lanes = blockDim.x;
        if (state->copy_lanes <= 1u) {
            if (threadIdx.x == 0u) {
                for (uint32_t i = 0; i < state->retained_count; ++i) {
                    lds[i] = state->retained_vram[i];
                }
            }
        } else {
            for (uint32_t i = threadIdx.x; i < state->retained_count; i += lanes) {
                lds[i] = state->retained_vram[i];
            }
        }
    }
    if (threadIdx.x == 0u) {
        GpuMcuFsmRunContext& ctx =
            state->device_run_ctx != nullptr ? *state->device_run_ctx : state->run_ctx;
        ctx = GpuMcuFsmRunContext{};
        wgp_mb.cmd = kMcuWgpCmdContinue;
        wgp_mb.out_active_groups = 0u;
        wgp_mb.out_max_rows = 0u;
        wgp_mb.router_args = nullptr;
        __scoped_atomic_store_n(&state->started, 1u, __ATOMIC_RELEASE,
                                __MEMORY_SCOPE_SYSTEM);
    }
    __syncthreads();

    for (;;) {
        if (threadIdx.x == 0u) {
            wgp_mb.cmd = mcu_supervisor_step(state, lds, &wgp_mb);
        }
        __syncthreads();
        const uint32_t cmd = wgp_mb.cmd;
        if (cmd == kMcuWgpCmdExit) {
            break;
        }
        if (cmd == kMcuWgpCmdMoeDecodePlan) {
            mcu_in_wgp_moe_decode_plan(&wgp_mb);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0u) {
        GpuMcuFsmRunContext& ctx =
            state->device_run_ctx != nullptr ? *state->device_run_ctx : state->run_ctx;
        mcu_publish_counter(&state->dispatches_committed, ctx.dispatches_committed);
        mcu_publish_counter(&state->completions_observed, ctx.completions_observed);
        mcu_publish_counter(&state->sync_wait_ticks, ctx.sync_wait_ticks_total);
        mcu_publish_counter(&state->plans_started, ctx.plans_started);
        __scoped_atomic_store_n(&state->supervisor, ctx.supervisor,
                                __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        __scoped_atomic_store_n(&state->started, 0u, __ATOMIC_RELEASE,
                                __MEMORY_SCOPE_SYSTEM);
    }
}

__global__ void gpu_mcu_fsm_kernel(GpuMcuFsmState* state) {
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
