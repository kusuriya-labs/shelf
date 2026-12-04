#include <shelf/kernels/fused/moe/combine.h>
#include <shelf/kernels/fused/moe/router.h>

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#include <cmath>
#include <cstdint>

namespace shelf::kernel {
namespace {

__device__ __forceinline__ float bf16_f32(shelf::bf16_t value) {
    return __uint_as_float(static_cast<uint32_t>(value.data) << 16u);
}

constexpr uint32_t kCombineThreads = 128u;
constexpr uint32_t kCombineMaxTopK = kMoeRouterMaxTopK;

__global__ void __launch_bounds__(kCombineThreads) moe_combine_kernel(
    shelf::bf16_t* __restrict__ output,
    const shelf::bf16_t* __restrict__ expert_output,
    const float* __restrict__ sel_weight,
    const int32_t* __restrict__ slot_row_of,
    const shelf::bf16_t* __restrict__ shared_output,
    const float* __restrict__ shared_gate_weight,
    uint32_t rows,
    uint32_t top_k,
    uint32_t features,
    uint32_t expert_row_stride,
    uint32_t shared_row_stride,
    uint32_t shared_gate_row_stride,
    bool include_experts,
    bool gate_sigmoid, bool gate_bf16, const float* cold, const int32_t* ids, const int32_t* slots) {
    const uint32_t t = blockIdx.x;
    if (t >= rows)
        return;
    const uint32_t tid = threadIdx.x;
    const uint32_t f = blockIdx.y * kCombineThreads + tid;

    __shared__ int32_t s_row[kCombineMaxTopK];
    __shared__ float s_weight[kCombineMaxTopK];
    if (tid < top_k) {
        const uint32_t at = static_cast<size_t>(t) * top_k + tid;
        s_row[tid] = cold && slots[ids[at]] < 0 ? -1 : slot_row_of[at];
        s_weight[tid] = sel_weight[at];
    }
    __syncthreads();

    if (tid == 0u) {
        for (uint32_t i = 1u; i < top_k; ++i) {
            const int32_t key_row = s_row[i];
            const float key_weight = s_weight[i];
            int32_t j = static_cast<int32_t>(i) - 1;
            while (j >= 0 && s_row[j] > key_row) {
                s_row[j + 1] = s_row[j];
                s_weight[j + 1] = s_weight[j];
                --j;
            }
            s_row[j + 1] = key_row;
            s_weight[j + 1] = key_weight;
        }
    }
    __syncthreads();

    float gate = 0.0f;
    if (shared_output != nullptr) {
        if (gate_bf16) {
            const auto* gate_b = reinterpret_cast<const shelf::bf16_t*>(shared_gate_weight);
            gate = bf16_f32(gate_b[static_cast<size_t>(t) * shared_gate_row_stride]);
        } else {
            gate = shared_gate_weight[static_cast<size_t>(t) * shared_gate_row_stride];
        }
        if (gate_sigmoid) gate = 1.0f / (1.0f + __expf(-gate));
    }

    const size_t out_base = static_cast<size_t>(t) * features;
    const size_t shared_base = static_cast<size_t>(t) * shared_row_stride;
    if (f >= features)
        return;
    float acc = 0.0f;
    if (include_experts) {
        for (uint32_t j = 0; j < top_k; ++j) {
            const int32_t row = s_row[j];
            if (row < 0)
                continue;
            const float value =
                bf16_f32(expert_output[static_cast<size_t>(row) * expert_row_stride + f]);
            acc = __fmaf_rn(s_weight[j], value, acc);
        }
    }
    if (cold) acc += cold[out_base + f];
    if (shared_output != nullptr) {
        const float shared_value = bf16_f32(shared_output[shared_base + f]);
        acc = __fmaf_rn(gate, shared_value, acc);
    }
    output[out_base + f] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(acc))};
}

__global__ void __launch_bounds__(kCombineThreads) moe_combine_vec4_kernel(
    shelf::bf16_t* __restrict__ output,
    const shelf::bf16_t* __restrict__ expert_output,
    const float* __restrict__ sel_weight,
    const int32_t* __restrict__ slot_row_of,
    const shelf::bf16_t* __restrict__ shared_output,
    const float* __restrict__ shared_gate_weight,
    uint32_t rows,
    uint32_t top_k,
    uint32_t features,
    uint32_t expert_row_stride,
    uint32_t shared_row_stride,
    uint32_t shared_gate_row_stride,
    bool include_experts,
    bool gate_sigmoid,
    bool gate_bf16) {
    const uint32_t t = blockIdx.x;
    if (t >= rows)
        return;
    const uint32_t tid = threadIdx.x;
    const uint32_t f = (blockIdx.y * kCombineThreads + tid) * 4u;

    __shared__ int32_t s_row[kCombineMaxTopK];
    __shared__ float s_weight[kCombineMaxTopK];
    if (tid < top_k) {
        const uint32_t at = static_cast<size_t>(t) * top_k + tid;
        s_row[tid] = slot_row_of[at];
        s_weight[tid] = sel_weight[at];
    }
    __syncthreads();

    if (tid == 0u) {
        for (uint32_t i = 1u; i < top_k; ++i) {
            const int32_t key_row = s_row[i];
            const float key_weight = s_weight[i];
            int32_t j = static_cast<int32_t>(i) - 1;
            while (j >= 0 && s_row[j] > key_row) {
                s_row[j + 1] = s_row[j];
                s_weight[j + 1] = s_weight[j];
                --j;
            }
            s_row[j + 1] = key_row;
            s_weight[j + 1] = key_weight;
        }
    }
    __syncthreads();

    if (f >= features)
        return;

    float gate = 0.0f;
    if (shared_output != nullptr) {
        if (gate_bf16) {
            const auto* gate_b = reinterpret_cast<const shelf::bf16_t*>(shared_gate_weight);
            gate = bf16_f32(gate_b[static_cast<size_t>(t) * shared_gate_row_stride]);
        } else {
            gate = shared_gate_weight[static_cast<size_t>(t) * shared_gate_row_stride];
        }
        if (gate_sigmoid) gate = 1.0f / (1.0f + __expf(-gate));
    }

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    if (include_experts) {
        for (uint32_t j = 0; j < top_k; ++j) {
            const int32_t row = s_row[j];
            if (row < 0)
                continue;
            const uint2 raw = *reinterpret_cast<const uint2*>(
                expert_output + static_cast<size_t>(row) * expert_row_stride + f);
            const uint16_t* u = reinterpret_cast<const uint16_t*>(&raw);
            const float w = s_weight[j];
            acc0 = __fmaf_rn(w, bf16_f32(shelf::bf16_t{u[0]}), acc0);
            acc1 = __fmaf_rn(w, bf16_f32(shelf::bf16_t{u[1]}), acc1);
            acc2 = __fmaf_rn(w, bf16_f32(shelf::bf16_t{u[2]}), acc2);
            acc3 = __fmaf_rn(w, bf16_f32(shelf::bf16_t{u[3]}), acc3);
        }
    }
    if (shared_output != nullptr) {
        const uint2 raw = *reinterpret_cast<const uint2*>(
            shared_output + static_cast<size_t>(t) * shared_row_stride + f);
        const uint16_t* u = reinterpret_cast<const uint16_t*>(&raw);
        acc0 = __fmaf_rn(gate, bf16_f32(shelf::bf16_t{u[0]}), acc0);
        acc1 = __fmaf_rn(gate, bf16_f32(shelf::bf16_t{u[1]}), acc1);
        acc2 = __fmaf_rn(gate, bf16_f32(shelf::bf16_t{u[2]}), acc2);
        acc3 = __fmaf_rn(gate, bf16_f32(shelf::bf16_t{u[3]}), acc3);
    }
    uint2 out_pack;
    uint16_t* out_u = reinterpret_cast<uint16_t*>(&out_pack);
    out_u[0] = __bfloat16_as_ushort(__float2bfloat16(acc0));
    out_u[1] = __bfloat16_as_ushort(__float2bfloat16(acc1));
    out_u[2] = __bfloat16_as_ushort(__float2bfloat16(acc2));
    out_u[3] = __bfloat16_as_ushort(__float2bfloat16(acc3));
    *reinterpret_cast<uint2*>(output + static_cast<size_t>(t) * features + f) = out_pack;
}

}  // namespace

hipError_t launch_moe_combine(
    shelf::bf16_t* output,
    const shelf::bf16_t* expert_output,
    const float* sel_weight,
    const int32_t* slot_row_of,
    const shelf::bf16_t* shared_output,
    const float* shared_gate_weight,
    uint32_t rows,
    uint32_t top_k,
    uint32_t features,
    uint32_t expert_row_stride,
    uint32_t shared_row_stride,
    uint32_t shared_gate_row_stride,
    bool include_experts,
    hipStream_t stream,
    bool gate_sigmoid, const float* cold, const int32_t* ids, const int32_t* slots,
    bool gate_bf16) {
    if (output == nullptr || sel_weight == nullptr || slot_row_of == nullptr)
        return hipErrorInvalidValue;
    if (include_experts && expert_output == nullptr) return hipErrorInvalidValue;
    if ((shared_output == nullptr) != (shared_gate_weight == nullptr))
        return hipErrorInvalidValue;
    if (rows == 0u || features == 0u)
        return hipErrorInvalidValue;
    if (top_k == 0u || top_k > kCombineMaxTopK)
        return hipErrorInvalidValue;
    if (expert_row_stride < features)
        return hipErrorInvalidValue;
    if (shared_output != nullptr && shared_row_stride < features)
        return hipErrorInvalidValue;
    if (shared_output != nullptr && shared_gate_row_stride == 0u)
        return hipErrorInvalidValue;
    const bool vec4_ok =
        cold == nullptr && (features & 3u) == 0u &&
        (expert_row_stride & 3u) == 0u && (shared_row_stride & 3u) == 0u &&
        (reinterpret_cast<uintptr_t>(output) & 7u) == 0u &&
        (!include_experts || (reinterpret_cast<uintptr_t>(expert_output) & 7u) == 0u) &&
        (shared_output == nullptr || (reinterpret_cast<uintptr_t>(shared_output) & 7u) == 0u);
    if (vec4_ok) {
        const uint32_t vec_cols = features / 4u;
        const dim3 grid(rows, (vec_cols + kCombineThreads - 1u) / kCombineThreads);
        moe_combine_vec4_kernel<<<grid, kCombineThreads, 0, stream>>>(
            output, expert_output, sel_weight, slot_row_of, shared_output, shared_gate_weight,
            rows, top_k, features, expert_row_stride, shared_row_stride,
            shared_gate_row_stride, include_experts, gate_sigmoid, gate_bf16);
        return hipGetLastError();
    }
    const dim3 grid(rows, (features + kCombineThreads - 1u) / kCombineThreads);
    moe_combine_kernel<<<grid, kCombineThreads, 0, stream>>>(
        output, expert_output, sel_weight, slot_row_of, shared_output, shared_gate_weight, rows, top_k,
        features, expert_row_stride, shared_row_stride, shared_gate_row_stride,
        include_experts, gate_sigmoid, gate_bf16, cold, ids, slots);
    return hipGetLastError();
}

}  // namespace shelf::kernel
