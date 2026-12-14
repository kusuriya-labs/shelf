#include <shelf/runtime/gpu_mcu/infrastructure/completion.h>
#include <shelf/runtime/gpu_mcu/infrastructure/device_completion.h>
#include <shelf/runtime/gpu_mcu/infrastructure/fsm_worker.h>
#include <shelf/runtime/gpu_mcu/infrastructure/mcu_chain.h>
#include <shelf/runtime/gpu_mcu/infrastructure/worker_image.h>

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
