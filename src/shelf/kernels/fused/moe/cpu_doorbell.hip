#include <shelf/kernels/fused/moe/cpu_doorbell.h>

namespace shelf::kernel {
namespace {

constexpr uint32_t kThreads = 256;
constexpr uint64_t kTimeoutTicks = 60ull * 100000000ull;

__device__ __forceinline__ uint32_t load_system(const uint32_t* p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void wait_ticket(const uint32_t* ticket, uint32_t want) {
    const uint64_t start = wall_clock64();
    while (load_system(ticket) != want) {
        __builtin_amdgcn_s_sleep(8);
        if (wall_clock64() - start > kTimeoutTicks) __builtin_trap();
    }
}

__global__ void __launch_bounds__(kThreads) cpu_moe_doorbell_publish(CpuMoePublishArgs a) {
    const uint32_t tid = threadIdx.x;
    const bool vector = (a.stride & 7u) == 0u && (a.hidden & 7u) == 0u &&
                        (reinterpret_cast<uintptr_t>(a.source) & 15u) == 0u &&
                        (reinterpret_cast<uintptr_t>(a.input) & 15u) == 0u;
    for (uint32_t row = blockIdx.x; row < a.tokens; row += gridDim.x) {
        const uint16_t* src = a.source + static_cast<size_t>(row) * a.stride;
        uint16_t* dst = a.input + static_cast<size_t>(row) * a.hidden;
        if (vector) {
            for (uint32_t j = tid; j < a.hidden / 8u; j += kThreads)
                reinterpret_cast<uint4*>(dst)[j] = reinterpret_cast<const uint4*>(src)[j];
        } else {
            for (uint32_t j = tid; j < a.hidden; j += kThreads) dst[j] = src[j];
        }
    }
    if (blockIdx.x == 0u) {
        const uint32_t picks = a.tokens * a.top_k;
        for (uint32_t j = tid; j < picks; j += kThreads) {
            a.ids[j] = a.source_ids[j];
            a.weights[j] = a.source_weights[j];
        }
        for (uint32_t e = tid; e < a.experts; e += kThreads) a.slots[e] = a.source_slots[e];
    }
    __threadfence_system();
    __syncthreads();
    if (tid != 0u) return;
    const uint32_t arrived =
        __hip_atomic_fetch_add(a.counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_SYSTEM);
    if (arrived + 1u != gridDim.x) return;
    __hip_atomic_store(a.counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    a.bell->job = a.job;
    a.bell->tokens = a.tokens;
    a.bell->top_k = a.top_k;
    a.bell->experts = a.experts;
    a.bell->split_mode = a.split_mode;
    const uint64_t now = wall_clock64();
    if (a.bell->wait_clock != 0u && now - a.bell->wait_clock < 100000000ull)
        a.bell->serial_ticks += now - a.bell->wait_clock;
    a.bell->publish_clock = now;
    __hip_atomic_store(&a.bell->request, load_system(&a.bell->request) + 1u, __ATOMIC_RELEASE,
                       __HIP_MEMORY_SCOPE_SYSTEM);
}

__global__ void __launch_bounds__(kThreads) cpu_moe_doorbell_split(
    CpuMoeBell* bell, const int32_t* take, const uint32_t* miss_slot, uint32_t* miss_rows,
    const uint32_t* miss_count, const int32_t* slots, int32_t* device_slots, uint32_t experts) {
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) wait_ticket(&bell->split, load_system(&bell->request));
    __syncthreads();
    const uint32_t groups = *miss_count;
    for (uint32_t g = tid; g < groups; g += kThreads)
        if (take[miss_slot[g]] == 0) miss_rows[g] = 0u;
    for (uint32_t e = tid; e < experts; e += kThreads) {
        const int32_t s = slots[e];
        device_slots[e] = s < 0 && take[-1 - s] != 0 ? 0 : s;
    }
}

__global__ void cpu_moe_doorbell_wait(CpuMoeBell* bell) {
    const uint64_t start = wall_clock64();
    wait_ticket(&bell->done, load_system(&bell->request));
    bell->overlap_ticks += start - bell->publish_clock;
    bell->wait_clock = wall_clock64();
    bell->wait_ticks += bell->wait_clock - start;
}

}  // namespace

hipError_t launch_cpu_moe_publish(const CpuMoePublishArgs& args, hipStream_t stream) {
    if (args.bell == nullptr || args.counter == nullptr || args.input == nullptr ||
        args.source == nullptr || args.ids == nullptr || args.source_ids == nullptr ||
        args.weights == nullptr || args.source_weights == nullptr || args.slots == nullptr ||
        args.source_slots == nullptr || args.tokens == 0u || args.stride < args.hidden)
        return hipErrorInvalidValue;
    const uint32_t grid = args.tokens < kThreads ? args.tokens : kThreads;
    cpu_moe_doorbell_publish<<<grid, kThreads, 0, stream>>>(args);
    return hipGetLastError();
}

hipError_t launch_cpu_moe_split(CpuMoeBell* bell, const int32_t* take, const uint32_t* miss_slot,
                                uint32_t* miss_rows, const uint32_t* miss_count, const int32_t* slots,
                                int32_t* device_slots, uint32_t experts, hipStream_t stream) {
    if (bell == nullptr || take == nullptr || miss_slot == nullptr || miss_rows == nullptr ||
        miss_count == nullptr || slots == nullptr || device_slots == nullptr)
        return hipErrorInvalidValue;
    cpu_moe_doorbell_split<<<1, kThreads, 0, stream>>>(bell, take, miss_slot, miss_rows, miss_count,
                                                        slots, device_slots, experts);
    return hipGetLastError();
}

hipError_t launch_cpu_moe_wait(CpuMoeBell* bell, hipStream_t stream) {
    if (bell == nullptr) return hipErrorInvalidValue;
    cpu_moe_doorbell_wait<<<1, 1, 0, stream>>>(bell);
    return hipGetLastError();
}

}  // namespace shelf::kernel
