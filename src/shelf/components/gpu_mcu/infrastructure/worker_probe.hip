#include <shelf/components/gpu_mcu/infrastructure/completion.h>
#include <shelf/components/gpu_mcu/infrastructure/device_completion.h>
#include <shelf/components/gpu_mcu/infrastructure/fsm_worker.h>
#include <shelf/components/gpu_mcu/infrastructure/mcu_chain.h>
#include <shelf/components/gpu_mcu/infrastructure/worker_image.h>

#include <hip/hip_runtime.h>

extern "C" __global__ void shelf_gpu_mcu_fsm_worker(
    shelf::runtime::gpu_mcu::GpuMcuFsmWorkerArgs args) {
    using shelf::runtime::gpu_mcu::GpuMcuDeviceCompletion;
    using shelf::runtime::gpu_mcu::GpuMcuDeviceCompletionState;

    auto* output = reinterpret_cast<uint32_t*>(args.output);
    auto* completion = reinterpret_cast<GpuMcuDeviceCompletion*>(args.device_completion);
    auto* timestamps = reinterpret_cast<unsigned long long*>(args.timestamps);
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid == 0u) {
        if (timestamps != nullptr) {
            timestamps[0] = static_cast<unsigned long long>(wall_clock64());
        }
        shelf::runtime::gpu_mcu::gpu_mcu_device_completion_publish(
            completion, args.generation,
            static_cast<uint32_t>(GpuMcuDeviceCompletionState::running), 0u);
    }

    float accumulator = static_cast<float>(args.value & 0xffffu);
    for (uint32_t i = 0; i < args.work; ++i) {
        accumulator = fmaf(accumulator, 1.0000001f, 1e-7f);
        asm volatile("" : "+v"(accumulator));
    }

    const uint32_t base =
        args.input != 0u ? *reinterpret_cast<const uint32_t*>(args.input) : 0u;
    if (gid < args.element_count) {
        output[gid] = base + args.value + gid;
    }
    __syncthreads();

    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        if (accumulator == 12345.678f) {
            output[0] = 0xdeadbeefu;
        }
        if (timestamps != nullptr) {
            timestamps[1] = static_cast<unsigned long long>(wall_clock64());
        }
        shelf::runtime::gpu_mcu::gpu_mcu_device_completion_publish(
            completion, args.generation,
            static_cast<uint32_t>(GpuMcuDeviceCompletionState::complete),
            args.status_detail);
    }
}

extern "C" __global__ void shelf_gpu_mcu_chained_worker(
    shelf::runtime::gpu_mcu::GpuMcuFsmWorkerArgs args) {
    using shelf::runtime::gpu_mcu::GpuMcuDeviceCompletion;
    using shelf::runtime::gpu_mcu::GpuMcuDeviceCompletionState;

    shelf::runtime::gpu_mcu::mcu_chain_wait<true>();

    auto* output = reinterpret_cast<uint32_t*>(args.output);
    auto* completion = reinterpret_cast<GpuMcuDeviceCompletion*>(args.device_completion);
    auto* timestamps = reinterpret_cast<unsigned long long*>(args.timestamps);
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid == 0u) {
        if (timestamps != nullptr) {
            timestamps[0] = static_cast<unsigned long long>(wall_clock64());
        }
        if (completion != nullptr) {
            shelf::runtime::gpu_mcu::gpu_mcu_device_completion_publish(
                completion, args.generation,
                static_cast<uint32_t>(GpuMcuDeviceCompletionState::running), 0u);
        }
    }

    float accumulator = static_cast<float>(args.value & 0xffffu);
    for (uint32_t i = 0; i < args.work; ++i) {
        accumulator = fmaf(accumulator, 1.0000001f, 1e-7f);
        asm volatile("" : "+v"(accumulator));
    }

    const uint32_t base =
        args.input != 0u ? *reinterpret_cast<const uint32_t*>(args.input) : 0u;
    if (gid < args.element_count) {
        output[gid] = base + args.value + gid;
    }
    __syncthreads();

    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        if (accumulator == 12345.678f) {
            output[0] = 0xdeadbeefu;
        }
        if (timestamps != nullptr) {
            timestamps[1] = static_cast<unsigned long long>(wall_clock64());
        }
        if (completion != nullptr) {
            shelf::runtime::gpu_mcu::gpu_mcu_device_completion_publish(
                completion, args.generation,
                static_cast<uint32_t>(GpuMcuDeviceCompletionState::complete),
                args.status_detail);
        }
    }

    shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ void shelf_gpu_mcu_scalar_writer(
    shelf::runtime::gpu_mcu::GpuMcuScalarTestArgs args) {
    shelf::runtime::gpu_mcu::mcu_chain_wait<true>();

    auto* table = reinterpret_cast<uint32_t*>(args.table_ptr);
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = gid; i < args.word_count; i += stride) {
        table[i] = (args.iteration_seed * 2654435761u) ^ (i * 0x9e3779b9u) ^ 0xa5a55a5au;
    }

    shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ void shelf_gpu_mcu_scalar_reader(
    shelf::runtime::gpu_mcu::GpuMcuScalarTestArgs args) {
    using shelf::runtime::gpu_mcu::GpuMcuDeviceCompletion;
    using shelf::runtime::gpu_mcu::GpuMcuDeviceCompletionState;

    shelf::runtime::gpu_mcu::mcu_chain_wait<true>();

    const auto* table = reinterpret_cast<const uint32_t*>(args.table_ptr);
    auto* out = reinterpret_cast<uint32_t*>(args.output_ptr);
    uint32_t mismatches = 0u;
    uint32_t hash = 0u;
    for (uint32_t i = 0u; i < args.word_count; ++i) {
        uint32_t val = 0u;
#if defined(__GFX12__)
        const uint64_t addr = reinterpret_cast<uint64_t>(table + i);
        asm volatile(
            "s_load_b32 %0, %1, 0x0\n\t"
            "s_wait_kmcnt 0x0"
            : "=s"(val)
            : "s"(addr)
            : "memory");
#else
        val = table[i];
#endif
        const uint32_t expected =
            (args.iteration_seed * 2654435761u) ^ (i * 0x9e3779b9u) ^ 0xa5a55a5au;
        if (val != expected) {
            ++mismatches;
        }
        hash ^= val;
    }
    if (threadIdx.x == 0u) {
        if (mismatches != 0u) {
            atomicAdd(&out[0], mismatches);
        }
        if (blockIdx.x == 0u) {
            out[1] = hash;
            auto* completion =
                reinterpret_cast<GpuMcuDeviceCompletion*>(args.device_completion);
            if (completion != nullptr) {
                shelf::runtime::gpu_mcu::gpu_mcu_device_completion_publish(
                    completion, args.generation,
                    static_cast<uint32_t>(GpuMcuDeviceCompletionState::complete),
                    mismatches);
            }
        }
    }

    shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ void shelf_gpu_mcu_moe_synth_router(
    shelf::runtime::gpu_mcu::GpuMcuMoeSynthRouterArgs args) {
    shelf::runtime::gpu_mcu::mcu_chain_wait<true>();

    auto* hit_count = reinterpret_cast<uint32_t*>(args.hit_count_ptr);
    auto* hit_rows = reinterpret_cast<uint32_t*>(args.hit_rows_ptr);
    auto* obs = reinterpret_cast<uint32_t*>(args.obs_ptr);
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid == 0u) {
        hit_count[0] = args.desired_hit_count;
        if (obs != nullptr) {
            obs[0] = 0u;
            obs[1] = 0u;
            obs[2] = 0u;
            obs[3] = 0u;
        }
    }
    if (hit_rows != nullptr) {
        const uint32_t stride = gridDim.x * blockDim.x;
        for (uint32_t g = tid; g < args.desired_hit_count; g += stride) {
            hit_rows[g] = (g == args.desired_hit_count - 1u) ? args.desired_max_rows : 1u;
        }
    }

    shelf::runtime::gpu_mcu::mcu_chain_done();
}

__device__ __forceinline__ void moe_synth_expert_body(
    shelf::runtime::gpu_mcu::GpuMcuMoeSynthExpertArgs args,
    uint32_t variant_tag) {
    shelf::runtime::gpu_mcu::mcu_chain_wait<true>();

    if (threadIdx.x == 0u && blockIdx.x == 0u && blockIdx.y == 0u) {
        auto* obs = reinterpret_cast<uint32_t*>(args.obs_ptr);
        atomicAdd(&obs[0], 1u);
        atomicMax(&obs[1], gridDim.z);
        obs[2] = variant_tag;
        atomicAdd(&obs[3], blockIdx.z + 1u);
    }

    shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ void shelf_gpu_mcu_moe_synth_expert_sparse(
    shelf::runtime::gpu_mcu::GpuMcuMoeSynthExpertArgs args) {
    moe_synth_expert_body(args, 1u);
}

extern "C" __global__ void shelf_gpu_mcu_moe_synth_expert_dense(
    shelf::runtime::gpu_mcu::GpuMcuMoeSynthExpertArgs args) {
    moe_synth_expert_body(args, 2u);
}

extern "C" __global__ void shelf_gpu_mcu_probe_worker(
    shelf::runtime::gpu_mcu::GpuMcuWorkerArgs args) {
    using shelf::runtime::gpu_mcu::GpuMcuCompletion;
    using shelf::runtime::gpu_mcu::GpuMcuCompletionState;

    auto* output = reinterpret_cast<uint32_t*>(args.output);
    auto* completion = reinterpret_cast<GpuMcuCompletion*>(args.completion);
    auto* timestamps = reinterpret_cast<unsigned long long*>(args.timestamps);
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid == 0) {
        shelf::runtime::gpu_mcu::gpu_mcu_completion_publish(
            completion, static_cast<uint32_t>(GpuMcuCompletionState::running), 0u,
            args.generation);
        if (timestamps != nullptr) {
            timestamps[0] = static_cast<unsigned long long>(wall_clock64());
        }
    }

    if (gid < args.element_count) {
        output[gid] = args.value + gid;
    }
    __syncthreads();

    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (timestamps != nullptr) {
            timestamps[1] = static_cast<unsigned long long>(wall_clock64());
        }
        shelf::runtime::gpu_mcu::gpu_mcu_completion_publish(
            completion, static_cast<uint32_t>(GpuMcuCompletionState::complete),
            args.status_detail, args.generation);
    }
}

namespace {

template <uint32_t kLiveRegs>
__device__ __forceinline__ void shared_wgp_coop_probe_body(
    shelf::runtime::gpu_mcu::GpuMcuSharedWgpProbeArgs args) {
    shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();

    __shared__ uint32_t s_lds_pad[3090];
    __shared__ uint32_t s_abort;

    const uint32_t tid = threadIdx.x;
    const uint32_t bid = blockIdx.x;

    auto* barrier_counter = reinterpret_cast<uint32_t*>(args.barrier_counter_ptr);
    auto* barrier_sense = reinterpret_cast<uint32_t*>(args.barrier_sense_ptr);
    auto* timed_out = reinterpret_cast<uint32_t*>(args.timed_out_ptr);
    auto* max_arrived = reinterpret_cast<uint32_t*>(args.max_arrived_ptr);
    auto* wgp_hits = reinterpret_cast<uint32_t*>(args.wgp_hits_ptr);
    auto* completed = reinterpret_cast<uint32_t*>(args.completed_ptr);

    for (uint32_t i = tid; i < 3090u; i += blockDim.x) {
        s_lds_pad[i] = bid + i;
    }

    if (tid == 0u) {
        s_abort = 0u;
        uint32_t flat_wgp = 0u;
#if defined(__GFX12__)
        uint32_t hw = 0u;
        asm volatile("s_getreg_b32 %0, hwreg(HW_REG_WAVE_HW_ID1)" : "=s"(hw));
        const uint32_t wgp = (hw >> 10u) & 3u;
        const uint32_t sa = (hw >> 16u) & 1u;
        const uint32_t se = (hw >> 18u) & 3u;
        flat_wgp = (se << 3u) | (sa << 2u) | wgp;
#endif
        if (wgp_hits != nullptr && flat_wgp < 64u) {
            __hip_atomic_fetch_add(&wgp_hits[flat_wgp], 1u, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    float acc[kLiveRegs];
#pragma unroll
    for (uint32_t i = 0u; i < kLiveRegs; ++i) {
        acc[i] = static_cast<float>(tid + bid + i) * 0.001f + 1.0f;
        asm volatile("" : "+v"(acc[i]));
    }

    const uint32_t expected = args.expected_blocks;
    const uint32_t rounds = args.barrier_rounds;
    const uint64_t wd_ticks = static_cast<uint64_t>(args.watchdog_ticks);

    for (uint32_t r = 0u; r < rounds; ++r) {
        __syncthreads();
        if (tid == 0u) {
            const uint32_t already_timed_out =
                __hip_atomic_load(timed_out, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            if (already_timed_out != 0u) {
                s_abort = 1u;
            } else {
                const uint32_t prev = __hip_atomic_fetch_add(
                    barrier_counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                const uint32_t arrived = prev + 1u;
                const uint32_t round_arrived = arrived - r * expected;
                if (max_arrived != nullptr) {
                    __hip_atomic_fetch_max(max_arrived, round_arrived, __ATOMIC_RELAXED,
                                           __HIP_MEMORY_SCOPE_AGENT);
                }
                const uint32_t target_count = (r + 1u) * expected;
                const uint32_t target_sense = r + 1u;
                if (arrived == target_count) {
                    __hip_atomic_store(barrier_sense, target_sense, __ATOMIC_RELEASE,
                                       __HIP_MEMORY_SCOPE_AGENT);
                } else {
                    const uint64_t t0 = static_cast<uint64_t>(wall_clock64());
                    for (;;) {
                        const uint32_t cur_sense = __hip_atomic_load(
                            barrier_sense, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                        if (cur_sense >= target_sense) break;
                        const uint32_t to = __hip_atomic_load(
                            timed_out, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                        if (to != 0u) {
                            s_abort = 1u;
                            break;
                        }
                        if (wd_ticks != 0ull &&
                            static_cast<uint64_t>(wall_clock64()) - t0 >= wd_ticks) {
                            __hip_atomic_store(timed_out, 1u, __ATOMIC_RELEASE,
                                               __HIP_MEMORY_SCOPE_AGENT);
                            s_abort = 1u;
                            break;
                        }
#if defined(__GFX12__)
                        asm volatile("s_sleep 2" ::: "memory");
#endif
                    }
                }
            }
        }
        __syncthreads();
        if (s_abort != 0u) break;

        for (uint32_t it = 0u; it < args.work_iters; ++it) {
#pragma unroll
            for (uint32_t i = 0u; i < kLiveRegs; ++i) {
                acc[i] = fmaf(acc[i], 0.999999f, 1e-6f);
                asm volatile("" : "+v"(acc[i]));
            }
        }
    }

    float sum = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < kLiveRegs; ++i) {
        sum += acc[i];
    }
    if (tid == 0u) {
        const uint32_t sink = s_lds_pad[(bid + tid) % 3090u] + static_cast<uint32_t>(sum);
        if (sink == 0xFFFFFFFFu && completed != nullptr) {
            __hip_atomic_fetch_add(&completed[1], 1u, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
        }
        if (s_abort == 0u && completed != nullptr) {
            __hip_atomic_fetch_add(&completed[0], 1u, __ATOMIC_RELEASE,
                                   __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

}

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(12, 12)))
void shelf_gpu_mcu_shared_wgp_coop_v120(
    shelf::runtime::gpu_mcu::GpuMcuSharedWgpProbeArgs args) {
    shared_wgp_coop_probe_body<112u>(args);
}

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(10, 12)))
void shelf_gpu_mcu_shared_wgp_coop_v141(
    shelf::runtime::gpu_mcu::GpuMcuSharedWgpProbeArgs args) {
    shared_wgp_coop_probe_body<135u>(args);
}
