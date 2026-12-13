__device__ __forceinline__ void mcu_control_loop(GpuMcuFsmState* state,
                                                 GpuMcuRetainedPacket* lds) {
    state->run_ctx = GpuMcuFsmRunContext{};
    __scoped_atomic_store_n(&state->started, 1u, __ATOMIC_RELEASE,
                            __MEMORY_SCOPE_SYSTEM);
    for (;;) {
        if (__scoped_atomic_load_n(&state->stop_requested, __ATOMIC_ACQUIRE,
                                   __MEMORY_SCOPE_SYSTEM) != 0u) {
            break;
        }
        ++state->run_ctx.iterations;
        if ((state->run_ctx.iterations & 0x3ffu) == 0u) {
            ++state->run_ctx.heartbeat;
            mcu_publish_counter(&state->heartbeat, state->run_ctx.heartbeat);
            mcu_publish_counter(&state->iterations, state->run_ctx.iterations);
        }
        if (mcu_run_once(state, lds)) continue;
        const uint32_t idle_sleep = state->idle_sleep;
        if (idle_sleep >= 64u) {
            __builtin_amdgcn_s_sleep(64);
        } else if (idle_sleep >= 32u) {
            __builtin_amdgcn_s_sleep(32);
        } else {
            __builtin_amdgcn_s_sleep(8);
        }
    }
    mcu_publish_counter(&state->dispatches_committed,
                        state->run_ctx.dispatches_committed);
    mcu_publish_counter(&state->completions_observed,
                        state->run_ctx.completions_observed);
    mcu_publish_counter(&state->plans_started, state->run_ctx.plans_started);
    __scoped_atomic_store_n(&state->supervisor, state->run_ctx.supervisor,
                            __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    __scoped_atomic_store_n(&state->started, 0u, __ATOMIC_RELEASE,
                            __MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void gpu_mcu_fsm_kernel_body(GpuMcuFsmState* state) {
    extern __shared__ unsigned char shared_bytes[];
    auto* lds = reinterpret_cast<GpuMcuRetainedPacket*>(shared_bytes);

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
    __syncthreads();

    if (threadIdx.x == 0u) {
        mcu_control_loop(state, lds);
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
