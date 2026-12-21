#include <shelf/kernels/fused/moe/combine.h>
#include <shelf/kernels/optimized/detail/lds_barrier_device.h>
#include <shelf/kernels/fused/moe/router.h>
#include <shelf/kernels/optimized/detail/rmsnorm_device.h>
#if defined(SHELF_GPU_MCU_HSACO)
#include <shelf/components/gpu_mcu/infrastructure/mcu_chain.h>
#include <shelf/components/gpu_mcu/workers/moe_worker_abi.h>
#endif

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#include <cmath>
#include <cstdint>

namespace shelf::kernel {
namespace {

__device__ __forceinline__ float bf16_f32(shelf::bf16_t value) {
    return __uint_as_float(static_cast<uint32_t>(value.data) << 16u);
}

__device__ __forceinline__ float bf16_bits_f32(uint32_t bits) {
    return __uint_as_float(bits << 16u);
}

__device__ __forceinline__ uint4 combine_load_nt_u4(const void* p) {
    using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
    const u32x4_t v = __builtin_nontemporal_load(static_cast<const u32x4_t*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ void combine_store_nt_u4(void* p, uint4 v) {
    using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
    const u32x4_t packed{v.x, v.y, v.z, v.w};
    __builtin_nontemporal_store(packed, static_cast<u32x4_t*>(p));
}

__device__ __forceinline__ float combine_dot2_bf16(uint32_t a, uint32_t b, float acc) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using Short2 = short __attribute__((ext_vector_type(2)));
    return __builtin_amdgcn_fdot2_f32_bf16(
        __builtin_bit_cast(Short2, a), __builtin_bit_cast(Short2, b), acc, false);
#else
    acc = __fmaf_rn(__uint_as_float(a << 16u), __uint_as_float(b << 16u), acc);
    return __fmaf_rn(__uint_as_float(a & 0xFFFF0000u), __uint_as_float(b & 0xFFFF0000u), acc);
#endif
}

__device__ __forceinline__ void fma_bf16x8(uint4 packed, float w, float (&acc)[8]) {
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    #pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        acc[2u * p + 0u] = __fmaf_rn(w, __uint_as_float(words[p] << 16u), acc[2u * p + 0u]);
        acc[2u * p + 1u] = __fmaf_rn(w, __uint_as_float(words[p] & 0xFFFF0000u), acc[2u * p + 1u]);
    }
}

__device__ __forceinline__ uint32_t combine_pack_bf16x2_rne(float a, float b) {
    uint32_t ua = __float_as_uint(a);
    uint32_t ub = __float_as_uint(b);
    ua += 0x7FFFu + ((ua >> 16u) & 1u);
    ub += 0x7FFFu + ((ub >> 16u) & 1u);
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_perm(ub, ua, 0x07060302u);
#else
    return (ua >> 16u) | (ub & 0xFFFF0000u);
#endif
}

__device__ __forceinline__ uint4 pack_bf16x8(const float (&v)[8]) {
    uint32_t words[4];
    #pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        words[p] = combine_pack_bf16x2_rne(v[2u * p + 0u], v[2u * p + 1u]);
    }
    return make_uint4(words[0], words[1], words[2], words[3]);
}

__device__ __forceinline__ void unpack_bf16x8(uint4 packed, float (&v)[8]) {
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    #pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        v[2u * p + 0u] = bf16_bits_f32(words[p] & 0xFFFFu);
        v[2u * p + 1u] = bf16_bits_f32(words[p] >> 16u);
    }
}

__device__ __forceinline__ void accumulate_squares_bf16x8(uint4 packed, float& sum0, float& sum1) {
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    #pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const float v0 = bf16_bits_f32(words[p] & 0xFFFFu);
        const float v1 = bf16_bits_f32(words[p] >> 16u);
        sum0 = __fmaf_rn(v0, v0, sum0);
        sum1 = __fmaf_rn(v1, v1, sum1);
    }
}

__device__ __forceinline__ float max_abs_bf16x8(uint4 packed) {
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    float m = 0.0f;
    #pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        m = fmaxf(m, fabsf(bf16_bits_f32(words[p] & 0xFFFFu)));
        m = fmaxf(m, fabsf(bf16_bits_f32(words[p] >> 16u)));
    }
    return m;
}

__device__ __forceinline__ void accumulate_scaled_squares_bf16x8(
    uint4 packed, float max_abs, float& sum0, float& sum1) {
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    #pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const float v0 = bf16_bits_f32(words[p] & 0xFFFFu) / max_abs;
        const float v1 = bf16_bits_f32(words[p] >> 16u) / max_abs;
        sum0 = __fmaf_rn(v0, v0, sum0);
        sum1 = __fmaf_rn(v1, v1, sum1);
    }
}

template <bool kNonTemporal = false>
__device__ __forceinline__ uint4 combine_vec8_element(
    const shelf::bf16_t* __restrict__ expert_output,
    const int32_t* s_row,
    const float* s_weight,
    const shelf::bf16_t* __restrict__ shared_output,
    float gate,
    uint32_t t,
    uint32_t f,
    uint32_t top_k,
    uint32_t expert_row_stride,
    uint32_t shared_row_stride,
    bool include_experts) {
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    auto ld_u4 = [&](const shelf::bf16_t* p) -> uint4 {
        if constexpr (kNonTemporal) return combine_load_nt_u4(p);
        else return *reinterpret_cast<const uint4*>(p);
    };
    if (include_experts) {
        uint32_t j = 0u;
        for (; j + 4u <= top_k; j += 4u) {
            const int32_t r0 = s_row[j + 0u];
            const int32_t r1 = s_row[j + 1u];
            const int32_t r2 = s_row[j + 2u];
            const int32_t r3 = s_row[j + 3u];
            const uint4 v0 = r0 >= 0 ? ld_u4(expert_output + static_cast<size_t>(r0) * expert_row_stride + f) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 v1 = r1 >= 0 ? ld_u4(expert_output + static_cast<size_t>(r1) * expert_row_stride + f) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 v2 = r2 >= 0 ? ld_u4(expert_output + static_cast<size_t>(r2) * expert_row_stride + f) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 v3 = r3 >= 0 ? ld_u4(expert_output + static_cast<size_t>(r3) * expert_row_stride + f) : make_uint4(0u, 0u, 0u, 0u);
            if (r0 >= 0) fma_bf16x8(v0, s_weight[j + 0u], acc);
            if (r1 >= 0) fma_bf16x8(v1, s_weight[j + 1u], acc);
            if (r2 >= 0) fma_bf16x8(v2, s_weight[j + 2u], acc);
            if (r3 >= 0) fma_bf16x8(v3, s_weight[j + 3u], acc);
        }
        for (; j < top_k; ++j) {
            const int32_t r = s_row[j];
            if (r < 0) continue;
            const uint4 v = ld_u4(expert_output + static_cast<size_t>(r) * expert_row_stride + f);
            fma_bf16x8(v, s_weight[j], acc);
        }
    }
    if (shared_output != nullptr) {
        const uint4 sv = ld_u4(shared_output + static_cast<size_t>(t) * shared_row_stride + f);
        fma_bf16x8(sv, gate, acc);
    }
    return pack_bf16x8(acc);
}

template <bool kNonTemporal = false>
__device__ __forceinline__ uint4 combine_from_packed_vec8_element(
    const shelf::bf16_t* __restrict__ packed_bf16,
    const float* __restrict__ packed_weight,
    const shelf::bf16_t* __restrict__ shared_output,
    float gate,
    uint32_t t,
    uint32_t f,
    uint32_t top_k,
    uint32_t cnt,
    uint32_t packed_row_stride,
    uint32_t shared_row_stride) {
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    auto ld_u4 = [&](const shelf::bf16_t* p) -> uint4 {
        if constexpr (kNonTemporal) return combine_load_nt_u4(p);
        else return *reinterpret_cast<const uint4*>(p);
    };
    const size_t base_slot = static_cast<size_t>(t) * top_k;
    const shelf::bf16_t* row_ptr = packed_bf16 + base_slot * packed_row_stride + f;
    const float* w_ptr = packed_weight + base_slot;
    uint32_t j = 0u;
    for (; j + 4u <= cnt; j += 4u) {
        const uint4 v0 = ld_u4(row_ptr + static_cast<size_t>(j + 0u) * packed_row_stride);
        const uint4 v1 = ld_u4(row_ptr + static_cast<size_t>(j + 1u) * packed_row_stride);
        const uint4 v2 = ld_u4(row_ptr + static_cast<size_t>(j + 2u) * packed_row_stride);
        const uint4 v3 = ld_u4(row_ptr + static_cast<size_t>(j + 3u) * packed_row_stride);
        fma_bf16x8(v0, w_ptr[j + 0u], acc);
        fma_bf16x8(v1, w_ptr[j + 1u], acc);
        fma_bf16x8(v2, w_ptr[j + 2u], acc);
        fma_bf16x8(v3, w_ptr[j + 3u], acc);
    }
    for (; j < cnt; ++j) {
        const uint4 v = ld_u4(row_ptr + static_cast<size_t>(j) * packed_row_stride);
        fma_bf16x8(v, w_ptr[j], acc);
    }
    if (shared_output != nullptr) {
        const uint4 sv = ld_u4(shared_output + static_cast<size_t>(t) * shared_row_stride + f);
        fma_bf16x8(sv, gate, acc);
    }
    return pack_bf16x8(acc);
}

__device__ __forceinline__ uint4 apply_bf16x8(uint4 rv, const float (&yv)[8], float inj) {
    const uint32_t rw[4] = {rv.x, rv.y, rv.z, rv.w};
    uint32_t ow[4];
    #pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const float a0 = __uint_as_float(rw[p] << 16u);
        const float a1 = __uint_as_float(rw[p] & 0xFFFF0000u);
        ow[p] = combine_pack_bf16x2_rne(
            __fmaf_rn(inj, yv[2u * p + 0u], a0), __fmaf_rn(inj, yv[2u * p + 1u], a1));
    }
    return make_uint4(ow[0], ow[1], ow[2], ow[3]);
}

__device__ __forceinline__ uint4 norm_bf16x8(uint4 av, uint4 wv, float inv) {
    const uint32_t aw[4] = {av.x, av.y, av.z, av.w};
    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
    uint32_t ow[4];
    #pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const float x0 = __uint_as_float(aw[p] << 16u);
        const float x1 = __uint_as_float(aw[p] & 0xFFFF0000u);
        const float w0 = __uint_as_float(ww[p] << 16u);
        const float w1 = __uint_as_float(ww[p] & 0xFFFF0000u);
        ow[p] = combine_pack_bf16x2_rne((x0 * inv) * (1.0f + w0), (x1 * inv) * (1.0f + w1));
    }
    return make_uint4(ow[0], ow[1], ow[2], ow[3]);
}

constexpr uint32_t kCombineThreads = 128u;
constexpr uint32_t kCombineVec8Threads = 256u;
constexpr uint32_t kCombineMaxTopK = kMoeRouterMaxTopK;

__device__ __forceinline__ void load_and_sort_slots(
    const int32_t* __restrict__ slot_row_of,
    const float* __restrict__ sel_weight,
    int32_t* s_row,
    float* s_weight,
    uint32_t t,
    uint32_t top_k,
    uint32_t tid) {
    if (top_k <= 8u) {
        if (tid < 32u) {
            int32_t r = INT32_MAX;
            float w = 0.0f;
            if (tid < top_k) {
                const size_t at = static_cast<size_t>(t) * top_k + tid;
                r = slot_row_of[at];
                w = sel_weight[at];
            }
            uint32_t order = tid;
            auto cas = [&](uint32_t xor_mask, bool ascending) {
                const int32_t orow = __shfl_xor_sync(0xffffffffULL, r, xor_mask);
                const float ow = __shfl_xor_sync(0xffffffffULL, w, xor_mask);
                const uint32_t other_order = __shfl_xor_sync(0xffffffffULL, order, xor_mask);
                const bool partner_hi = (tid & xor_mask) != 0u;
                const bool less = r < orow || (r == orow && order < other_order);
                const bool take_larger = ascending == partner_hi;
                const bool swap = take_larger ? less : !less;
                if (swap) {
                    order = other_order;
                    r = orow;
                    w = ow;
                }
            };
            cas(1u, (tid & 2u) == 0u);
            cas(2u, (tid & 4u) == 0u);
            cas(1u, (tid & 4u) == 0u);
            cas(4u, true);
            cas(2u, true);
            cas(1u, true);
            if (tid < top_k) {
                s_row[tid] = r;
                s_weight[tid] = w;
            }
        }
        __syncthreads();
        return;
    }
    if (tid < top_k) {
        const size_t at = static_cast<size_t>(t) * top_k + tid;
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
}

__device__ __forceinline__ float load_shared_gate(
    const void* shared_gate_weight,
    uint32_t t,
    uint32_t shared_gate_row_stride,
    bool gate_sigmoid,
    bool gate_bf16) {
    float gate = 0.0f;
    if (gate_bf16) {
        const auto* gate_b = static_cast<const shelf::bf16_t*>(shared_gate_weight);
        gate = bf16_f32(gate_b[static_cast<size_t>(t) * shared_gate_row_stride]);
    } else {
        const auto* gate_f = static_cast<const float*>(shared_gate_weight);
        gate = gate_f[static_cast<size_t>(t) * shared_gate_row_stride];
    }
    if (gate_sigmoid) gate = 1.0f / (1.0f + __expf(-gate));
    return gate;
}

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
        gate = load_shared_gate(shared_gate_weight, t, shared_gate_row_stride,
                                gate_sigmoid, gate_bf16);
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
    load_and_sort_slots(slot_row_of, sel_weight, s_row, s_weight, t, top_k, tid);

    if (f >= features)
        return;

    float gate = 0.0f;
    if (shared_output != nullptr) {
        gate = load_shared_gate(shared_gate_weight, t, shared_gate_row_stride,
                                gate_sigmoid, gate_bf16);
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

template <bool PeerOut = false>
__device__ __forceinline__ void moe_combine_vec8_body(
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
    bool gate_bf16,
    shelf::bf16_t* __restrict__ peer_output) {
    const uint32_t t = blockIdx.x;
    if (t >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t f = (blockIdx.y * kCombineVec8Threads + tid) * 8u;

    __shared__ int32_t s_row[kCombineMaxTopK];
    __shared__ float s_weight[kCombineMaxTopK];
    load_and_sort_slots(slot_row_of, sel_weight, s_row, s_weight, t, top_k, tid);

    if (f >= features) return;

    float gate = 0.0f;
    if (shared_output != nullptr) {
        gate = load_shared_gate(shared_gate_weight, t, shared_gate_row_stride,
                                gate_sigmoid, gate_bf16);
    }

    const uint4 out_pack = combine_vec8_element(
        expert_output, s_row, s_weight, shared_output, gate, t, f, top_k,
        expert_row_stride, shared_row_stride, include_experts);
    *reinterpret_cast<uint4*>(output + static_cast<size_t>(t) * features + f) = out_pack;
    if constexpr (PeerOut) {
        *reinterpret_cast<uint4*>(peer_output + static_cast<size_t>(t) * features + f) = out_pack;
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

template <bool PeerOut = false>
__global__ void __launch_bounds__(kCombineVec8Threads) moe_combine_vec8_kernel(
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
    bool gate_bf16,
    shelf::bf16_t* __restrict__ peer_output) {
    moe_combine_vec8_body<PeerOut>(
        output, expert_output, sel_weight, slot_row_of, shared_output,
        shared_gate_weight, rows, top_k, features, expert_row_stride,
        shared_row_stride, shared_gate_row_stride, include_experts,
        gate_sigmoid, gate_bf16, peer_output);
}

#if defined(SHELF_GPU_MCU_HSACO)
extern "C" __global__ __launch_bounds__(kCombineVec8Threads)
void shelf_gpu_mcu_moe_combine_vec8(
    const ::shelf::runtime::gpu_mcu::McuMoeCombineVec8Args* args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    moe_combine_vec8_body<false>(
        args->output, args->expert_output, args->sel_weight, args->slot_row_of,
        args->shared_output, args->shared_gate_weight, args->rows, args->top_k,
        args->features, args->expert_row_stride, args->shared_row_stride,
        args->shared_gate_row_stride, args->include_experts != 0u,
        args->gate_sigmoid != 0u, args->gate_bf16 != 0u, nullptr);
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}
#endif

template <bool PeerOut = false>
__global__ void __launch_bounds__(kCombineVec8Threads) moe_combine_from_packed_vec8_kernel(
    shelf::bf16_t* __restrict__ output,
    const shelf::bf16_t* __restrict__ packed_bf16,
    const float* __restrict__ packed_weight,
    const uint32_t* __restrict__ tok_count,
    const shelf::bf16_t* __restrict__ shared_output,
    const void* __restrict__ shared_gate_weight,
    uint32_t rows,
    uint32_t top_k,
    uint32_t features,
    uint32_t output_row_stride,
    uint32_t packed_row_stride,
    uint32_t shared_row_stride,
    uint32_t shared_gate_row_stride,
    bool gate_sigmoid,
    bool gate_bf16,
    shelf::bf16_t* __restrict__ peer_output) {
    const uint32_t t = blockIdx.x;
    if (t >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t f = (blockIdx.y * kCombineVec8Threads + tid) * 8u;
    if (f >= features) return;
    const uint32_t cnt = min(top_k, tok_count[t]);
    float gate = 0.0f;
    if (shared_output != nullptr) {
        gate = load_shared_gate(shared_gate_weight, t, shared_gate_row_stride,
                                gate_sigmoid, gate_bf16);
    }
    const uint4 out_pack = combine_from_packed_vec8_element(
        packed_bf16, packed_weight, shared_output, gate, t, f, top_k, cnt,
        packed_row_stride, shared_row_stride);
    *reinterpret_cast<uint4*>(output + static_cast<size_t>(t) * output_row_stride + f) = out_pack;
    if constexpr (PeerOut) {
        *reinterpret_cast<uint4*>(peer_output + static_cast<size_t>(t) * features + f) = out_pack;
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ void __launch_bounds__(kCombineThreads) moe_combine_from_packed_scalar_kernel(
    shelf::bf16_t* __restrict__ output,
    const shelf::bf16_t* __restrict__ packed_bf16,
    const float* __restrict__ packed_weight,
    const uint32_t* __restrict__ tok_count,
    const shelf::bf16_t* __restrict__ shared_output,
    const void* __restrict__ shared_gate_weight,
    uint32_t rows,
    uint32_t top_k,
    uint32_t features,
    uint32_t output_row_stride,
    uint32_t packed_row_stride,
    uint32_t shared_row_stride,
    uint32_t shared_gate_row_stride,
    bool gate_sigmoid,
    bool gate_bf16) {
    const uint32_t t = blockIdx.x;
    if (t >= rows) return;
    const uint32_t f = blockIdx.y * kCombineThreads + threadIdx.x;
    if (f >= features) return;
    const uint32_t cnt = min(top_k, tok_count[t]);
    const size_t base_slot = static_cast<size_t>(t) * top_k;
    float acc = 0.0f;
    for (uint32_t j = 0u; j < cnt; ++j) {
        const float v = bf16_f32(packed_bf16[(base_slot + j) * packed_row_stride + f]);
        acc = __fmaf_rn(packed_weight[base_slot + j], v, acc);
    }
    if (shared_output != nullptr) {
        const float gate = load_shared_gate(shared_gate_weight, t, shared_gate_row_stride,
                                            gate_sigmoid, gate_bf16);
        acc = __fmaf_rn(gate, bf16_f32(shared_output[static_cast<size_t>(t) * shared_row_stride + f]), acc);
    }
    output[static_cast<size_t>(t) * output_row_stride + f] =
        shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(acc))};
}

__device__ __forceinline__ int8_t combine_i8_code(float v) {
    const float rounded = rintf(v);
    const float clamped = fminf(fmaxf(rounded, -127.0f), 127.0f);
    return static_cast<int8_t>(static_cast<int32_t>(clamped));
}

__device__ __forceinline__ uint32_t combine_pack_i8x4(
    float v0, float v1, float v2, float v3, float inv) {
    return static_cast<uint32_t>(static_cast<uint8_t>(combine_i8_code(v0 * inv))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(combine_i8_code(v1 * inv))) << 8u) |
           (static_cast<uint32_t>(static_cast<uint8_t>(combine_i8_code(v2 * inv))) << 16u) |
           (static_cast<uint32_t>(static_cast<uint8_t>(combine_i8_code(v3 * inv))) << 24u);
}

template <bool kWithRmsNorm, bool kQuantInt8G32, bool kWithInject, bool kPacked>
__device__ __forceinline__ void moe_combine_hyper_apply_hc4_single_body(
    MoeCombineHyperApplyArgs args) {
    constexpr uint32_t kHc = 4u;
    const uint32_t t = blockIdx.x;
    if (t >= args.rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t f = tid * 8u;
    const bool active = f < args.hidden;

    __shared__ int32_t s_row[kPacked ? 1 : kCombineMaxTopK];
    __shared__ float s_weight[kPacked ? 1 : kCombineMaxTopK];
    __shared__ float wave_sums[kHc][8];
    __shared__ float s_inv[kHc];
    __shared__ uint32_t s_rescale[kHc];

    uint32_t packed_cnt = 0u;
    if constexpr (kPacked) {
        packed_cnt = min(args.top_k, args.tok_count[t]);
    } else {
        load_and_sort_slots(args.slot_row_of, args.sel_weight, s_row, s_weight, t, args.top_k, tid);
    }

    float gate = 0.0f;
    if (args.shared_output != nullptr) {
        gate = load_shared_gate(args.shared_gate_weight, t, args.shared_gate_row_stride,
                                args.gate_sigmoid, args.gate_bf16);
    }

    float yv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        uint4 y_pack;
        if constexpr (kPacked) {
            y_pack = combine_from_packed_vec8_element<kQuantInt8G32>(
                args.packed_bf16, args.packed_weight, args.shared_output, gate, t, f,
                args.top_k, packed_cnt, args.packed_row_stride, args.shared_row_stride);
        } else {
            y_pack = combine_vec8_element<kQuantInt8G32>(
                args.expert_output, s_row, s_weight, args.shared_output, gate, t, f, args.top_k,
                args.expert_row_stride, args.shared_row_stride, args.include_experts);
        }
        unpack_bf16x8(y_pack, yv);
    }

    const shelf::bf16_t* raw_row = args.raw + static_cast<size_t>(t) * args.raw_stride;
    const shelf::bf16_t* inj_row = args.injection + static_cast<size_t>(t) * args.injection_stride;
    shelf::bf16_t* apply_row =
        args.apply_output + static_cast<size_t>(t) * args.apply_output_stride;

    float inj[kHc];
    #pragma unroll
    for (uint32_t h = 0u; h < kHc; ++h) {
        inj[h] = bf16_f32(inj_row[h]);
    }

    uint4 rv[kHc];
    if (active) {
        #pragma unroll
        for (uint32_t h = 0u; h < kHc; ++h) {
            if constexpr (kQuantInt8G32) {
                rv[h] = combine_load_nt_u4(raw_row + static_cast<size_t>(h) * args.hidden + f);
            } else {
                rv[h] = *reinterpret_cast<const uint4*>(
                    raw_row + static_cast<size_t>(h) * args.hidden + f);
            }
        }
    }

    uint4 av[kHc];
    float sum0[kHc] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sum1[kHc] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        #pragma unroll
        for (uint32_t h = 0u; h < kHc; ++h) {
            av[h] = apply_bf16x8(rv[h], yv, inj[h]);
            if constexpr (kQuantInt8G32) {
                combine_store_nt_u4(apply_row + static_cast<size_t>(h) * args.hidden + f, av[h]);
            } else {
                *reinterpret_cast<uint4*>(
                    apply_row + static_cast<size_t>(h) * args.hidden + f) = av[h];
            }
            if constexpr (kWithRmsNorm) {
                accumulate_squares_bf16x8(av[h], sum0[h], sum1[h]);
            }
        }
    }

    if constexpr (kWithRmsNorm) {
        #pragma unroll
        for (uint32_t h = 0u; h < kHc; ++h) {
            const float wsum = detail::rms_wave_reduce_sum(sum0[h] + sum1[h]);
            if (lane == 0u) wave_sums[h][wave] = wsum;
        }
        detail::lds_barrier();
        if (wave == 0u) {
            const uint32_t rh = lane >> 3u;
            const uint32_t rw = lane & 7u;
            float total = wave_sums[rh][rw];
            total += __shfl_down(total, 4, 8);
            total += __shfl_down(total, 2, 8);
            total += __shfl_down(total, 1, 8);
            if (rw == 0u) {
                s_rescale[rh] = detail::rms_needs_scaling(total, args.hidden, args.eps) ? 1u : 0u;
                s_inv[rh] = rsqrtf(total / static_cast<float>(args.hidden) + args.eps);
            }
        }
        detail::lds_barrier();

        const uint32_t any_rescale = s_rescale[0] | s_rescale[1] | s_rescale[2] | s_rescale[3];
        if (__builtin_expect(any_rescale != 0u, 0)) {
            #pragma clang loop unroll(disable)
            for (uint32_t h = 0u; h < kHc; ++h) {
                if (s_rescale[h] == 0u) continue;
                const uint4 av_r = active
                    ? *reinterpret_cast<const uint4*>(
                          apply_row + static_cast<size_t>(h) * args.hidden + f)
                    : make_uint4(0u, 0u, 0u, 0u);
                const float lmax = active ? max_abs_bf16x8(av_r) : 0.0f;
                const float max_abs = detail::rms_scale(
                    detail::rms_block_reduce_max(lmax, wave_sums[0]), args.eps);
                if (isfinite(max_abs) && max_abs > 0.0f) {
                    float ss0 = 0.0f;
                    float ss1 = 0.0f;
                    if (active) accumulate_scaled_squares_bf16x8(av_r, max_abs, ss0, ss1);
                    const float stotal = detail::rms_block_reduce_sum(ss0 + ss1, wave_sums[0]);
                    if (tid == 0u) {
                        const float seps = (args.eps / max_abs) / max_abs;
                        s_inv[h] =
                            rsqrtf(stotal / static_cast<float>(args.hidden) + seps) / max_abs;
                    }
                }
                detail::lds_barrier();
            }
        }

        float inj_acc[kHc] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (active) {
            shelf::bf16_t* norm_row =
                args.norm_output + static_cast<size_t>(t) * args.norm_output_stride;
            uint8_t* qcode_row = nullptr;
            float* qscale_row = nullptr;
            if constexpr (kQuantInt8G32) {
                qcode_row = static_cast<uint8_t*>(args.quant_codes) +
                            static_cast<size_t>(t) * args.quant_codes_stride;
                qscale_row = args.quant_scales +
                             static_cast<size_t>(t) * args.quant_scales_stride;
            }
            const size_t width = static_cast<size_t>(kHc) * args.hidden;
            uint4 wv[kHc];
            #pragma unroll
            for (uint32_t h = 0u; h < kHc; ++h) {
                wv[h] = *reinterpret_cast<const uint4*>(
                    args.norm_weight + static_cast<size_t>(h) * args.hidden + f);
            }
            #pragma unroll
            for (uint32_t h = 0u; h < kHc; ++h) {
                const uint4 nv = norm_bf16x8(av[h], wv[h], s_inv[h]);
                const size_t col = static_cast<size_t>(h) * args.hidden + f;
                *reinterpret_cast<uint4*>(norm_row + col) = nv;
                if constexpr (kQuantInt8G32) {
                    float q[8];
                    unpack_bf16x8(nv, q);
                    float amax = fmaxf(
                        fmaxf(fmaxf(fabsf(q[0]), fabsf(q[1])), fmaxf(fabsf(q[2]), fabsf(q[3]))),
                        fmaxf(fmaxf(fabsf(q[4]), fabsf(q[5])), fmaxf(fabsf(q[6]), fabsf(q[7]))));
                    amax = fmaxf(amax, __shfl_xor(amax, 1u, 4u));
                    amax = fmaxf(amax, __shfl_xor(amax, 2u, 4u));
                    const bool nz = (amax > 0.0f && isfinite(amax));
                    const float scale = nz ? (amax * (1.0f / 127.0f)) : 1.0f;
                    const float inv_s = nz ? __fdividef(127.0f, amax) : 0.0f;
                    const uint32_t c0 = combine_pack_i8x4(q[0], q[1], q[2], q[3], inv_s);
                    const uint32_t c1 = combine_pack_i8x4(q[4], q[5], q[6], q[7], inv_s);
                    *reinterpret_cast<uint2*>(qcode_row + col) = make_uint2(c0, c1);
                    if ((tid & 3u) == 0u) qscale_row[col >> 5u] = scale;
                }
                if constexpr (kWithInject) {
                    #pragma unroll
                    for (uint32_t r = 0u; r < kHc; ++r) {
                        const uint4 iw = *reinterpret_cast<const uint4*>(
                            args.inject_weight + static_cast<size_t>(r) * width + col);
                        inj_acc[r] = combine_dot2_bf16(iw.x, nv.x, inj_acc[r]);
                        inj_acc[r] = combine_dot2_bf16(iw.y, nv.y, inj_acc[r]);
                        inj_acc[r] = combine_dot2_bf16(iw.z, nv.z, inj_acc[r]);
                        inj_acc[r] = combine_dot2_bf16(iw.w, nv.w, inj_acc[r]);
                    }
                }
            }
        }
        if constexpr (kWithInject) {
            #pragma unroll
            for (uint32_t r = 0u; r < kHc; ++r) {
                const float wsum = detail::rms_wave_reduce_sum(inj_acc[r]);
                if (lane == 0u) wave_sums[r][wave] = wsum;
            }
            detail::lds_barrier();
            if (wave == 0u) {
                shelf::bf16_t* inj_out =
                    args.inject_output + static_cast<size_t>(t) * args.inject_output_stride;
                const uint32_t rr = lane >> 3u;
                const uint32_t rw = lane & 7u;
                float total = wave_sums[rr][rw];
                total += __shfl_down(total, 4, 8);
                total += __shfl_down(total, 2, 8);
                total += __shfl_down(total, 1, 8);
                if (rw == 0u) {
                    if (args.inject_apply_sigmoid != 0u) {
                        const float x = __bfloat162float(__float2bfloat16(total)) * args.inject_inv_hc;
                        const float y = __fdividef(args.inject_scale, 1.0f + __expf(-x));
                        inj_out[rr] = shelf::bf16_t{
                            static_cast<uint16_t>(__bfloat16_as_ushort(__float2bfloat16(y)))};
                    } else {
                        inj_out[rr] = shelf::bf16_t{
                            static_cast<uint16_t>(__bfloat16_as_ushort(__float2bfloat16(total)))};
                    }
                }
            }
        }
    }
}

template <bool kWithRmsNorm, bool kQuantInt8G32, bool kWithInject, bool kPacked>
__global__ void __launch_bounds__(kCombineVec8Threads) moe_combine_hyper_apply_hc4_single_kernel(
    MoeCombineHyperApplyArgs args) {
    moe_combine_hyper_apply_hc4_single_body<kWithRmsNorm, kQuantInt8G32, kWithInject, kPacked>(args);
}

#if defined(SHELF_GPU_MCU_HSACO)
extern "C" __global__ __launch_bounds__(kCombineVec8Threads)
void shelf_gpu_mcu_moe_combine_hyper_apply_hc4(
    const MoeCombineHyperApplyArgs* args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    moe_combine_hyper_apply_hc4_single_body<false, false, false, false>(*args);
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(kCombineVec8Threads)
void shelf_gpu_mcu_moe_combine_hyper_apply_hc4_rmsnorm(
    const MoeCombineHyperApplyArgs* args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    moe_combine_hyper_apply_hc4_single_body<true, false, false, false>(*args);
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}
#endif

template <bool kWithRmsNorm>
__global__ void __launch_bounds__(kCombineVec8Threads) moe_combine_hyper_apply_general_kernel(
    MoeCombineHyperApplyArgs args) {
    const uint32_t t = blockIdx.x;
    if (t >= args.rows) return;
    const uint32_t tid = threadIdx.x;

    __shared__ int32_t s_row[kCombineMaxTopK];
    __shared__ float s_weight[kCombineMaxTopK];
    __shared__ float wave_sums[8];

    const uint32_t packed_cnt = args.packed_bf16 != nullptr ? min(args.top_k, args.tok_count[t]) : 0u;
    if (args.packed_bf16 == nullptr) {
        load_and_sort_slots(args.slot_row_of, args.sel_weight, s_row, s_weight, t, args.top_k, tid);
    }

    float gate = 0.0f;
    if (args.shared_output != nullptr) {
        gate = load_shared_gate(args.shared_gate_weight, t, args.shared_gate_row_stride,
                                args.gate_sigmoid, args.gate_bf16);
    }

    uint4 y0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 y1 = make_uint4(0u, 0u, 0u, 0u);
    uint32_t chunk = 0u;
    for (size_t f = tid * 8u; f < args.hidden; f += kCombineVec8Threads * 8u, ++chunk) {
        if (chunk == 0u) {
            y0 = args.packed_bf16 != nullptr
                ? combine_from_packed_vec8_element(
                      args.packed_bf16, args.packed_weight, args.shared_output, gate, t, f,
                      args.top_k, packed_cnt, args.packed_row_stride, args.shared_row_stride)
                : combine_vec8_element(
                      args.expert_output, s_row, s_weight, args.shared_output, gate, t, f, args.top_k,
                      args.expert_row_stride, args.shared_row_stride, args.include_experts);
        } else if (chunk == 1u) {
            y1 = args.packed_bf16 != nullptr
                ? combine_from_packed_vec8_element(
                      args.packed_bf16, args.packed_weight, args.shared_output, gate, t, f,
                      args.top_k, packed_cnt, args.packed_row_stride, args.shared_row_stride)
                : combine_vec8_element(
                      args.expert_output, s_row, s_weight, args.shared_output, gate, t, f, args.top_k,
                      args.expert_row_stride, args.shared_row_stride, args.include_experts);
        }
    }

    const shelf::bf16_t* raw_row = args.raw + static_cast<size_t>(t) * args.raw_stride;
    const shelf::bf16_t* inj_row = args.injection + static_cast<size_t>(t) * args.injection_stride;
    shelf::bf16_t* apply_row =
        args.apply_output + static_cast<size_t>(t) * args.apply_output_stride;
    shelf::bf16_t* norm_row =
        kWithRmsNorm ? (args.norm_output + static_cast<size_t>(t) * args.norm_output_stride)
                     : nullptr;

    for (uint32_t h = 0u; h < args.hc; ++h) {
        const float inj = bf16_f32(inj_row[h]);
        const size_t h_off = static_cast<size_t>(h) * args.hidden;
        uint4 a0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 a1 = make_uint4(0u, 0u, 0u, 0u);
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        chunk = 0u;
        for (size_t f = tid * 8u; f < args.hidden; f += kCombineVec8Threads * 8u, ++chunk) {
            uint4 y_pack;
            if (chunk == 0u) y_pack = y0;
            else if (chunk == 1u) y_pack = y1;
            else {
                y_pack = args.packed_bf16 != nullptr
                    ? combine_from_packed_vec8_element(
                          args.packed_bf16, args.packed_weight, args.shared_output, gate, t, f,
                          args.top_k, packed_cnt, args.packed_row_stride, args.shared_row_stride)
                    : combine_vec8_element(
                          args.expert_output, s_row, s_weight, args.shared_output, gate, t, f,
                          args.top_k, args.expert_row_stride, args.shared_row_stride,
                          args.include_experts);
            }
            float yv[8];
            unpack_bf16x8(y_pack, yv);
            const uint4 rv = *reinterpret_cast<const uint4*>(raw_row + h_off + f);
            const uint4 av = apply_bf16x8(rv, yv, inj);
            *reinterpret_cast<uint4*>(apply_row + h_off + f) = av;
            if constexpr (kWithRmsNorm) {
                if (chunk == 0u) a0 = av;
                else if (chunk == 1u) a1 = av;
                accumulate_squares_bf16x8(av, sum0, sum1);
            }
        }
        if constexpr (kWithRmsNorm) {
            const float total = detail::rms_block_reduce_sum(sum0 + sum1, wave_sums);
            float inv = rsqrtf(total / static_cast<float>(args.hidden) + args.eps);
            if (__builtin_expect(detail::rms_needs_scaling(total, args.hidden, args.eps), 0)) {
                float lmax = 0.0f;
                for (size_t f = tid * 8u; f < args.hidden; f += kCombineVec8Threads * 8u) {
                    const uint4 av = *reinterpret_cast<const uint4*>(apply_row + h_off + f);
                    lmax = fmaxf(lmax, max_abs_bf16x8(av));
                }
                const float max_abs = detail::rms_scale(
                    detail::rms_block_reduce_max(lmax, wave_sums), args.eps);
                if (isfinite(max_abs) && max_abs > 0.0f) {
                    float ss0 = 0.0f;
                    float ss1 = 0.0f;
                    for (size_t f = tid * 8u; f < args.hidden; f += kCombineVec8Threads * 8u) {
                        const uint4 av = *reinterpret_cast<const uint4*>(apply_row + h_off + f);
                        accumulate_scaled_squares_bf16x8(av, max_abs, ss0, ss1);
                    }
                    const float stotal = detail::rms_block_reduce_sum(ss0 + ss1, wave_sums);
                    const float seps = (args.eps / max_abs) / max_abs;
                    inv = rsqrtf(stotal / static_cast<float>(args.hidden) + seps) / max_abs;
                }
            }
            chunk = 0u;
            for (size_t f = tid * 8u; f < args.hidden; f += kCombineVec8Threads * 8u, ++chunk) {
                uint4 av;
                if (chunk == 0u) av = a0;
                else if (chunk == 1u) av = a1;
                else av = *reinterpret_cast<const uint4*>(apply_row + h_off + f);
                const uint4 wv = *reinterpret_cast<const uint4*>(args.norm_weight + h_off + f);
                *reinterpret_cast<uint4*>(norm_row + h_off + f) = norm_bf16x8(av, wv, inv);
            }
        }
    }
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
    bool gate_bf16, shelf::bf16_t* peer_output) {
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
    const bool vec8_ok =
        cold == nullptr && (features & 7u) == 0u &&
        (expert_row_stride & 7u) == 0u && (shared_row_stride & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(output) & 15u) == 0u &&
        (!include_experts || (reinterpret_cast<uintptr_t>(expert_output) & 15u) == 0u) &&
        (shared_output == nullptr || (reinterpret_cast<uintptr_t>(shared_output) & 15u) == 0u);
    if (peer_output != nullptr &&
        (!vec8_ok || (reinterpret_cast<uintptr_t>(peer_output) & 15u) != 0u)) {
        return hipErrorInvalidValue;
    }
    if (vec8_ok) {
        const uint32_t vec_cols = features / 8u;
        const dim3 grid(rows, (vec_cols + kCombineVec8Threads - 1u) / kCombineVec8Threads);
        if (peer_output != nullptr) {
            moe_combine_vec8_kernel<true><<<grid, kCombineVec8Threads, 0, stream>>>(
                output, expert_output, sel_weight, slot_row_of, shared_output, shared_gate_weight,
                rows, top_k, features, expert_row_stride, shared_row_stride,
                shared_gate_row_stride, include_experts, gate_sigmoid, gate_bf16, peer_output);
        } else {
            moe_combine_vec8_kernel<false><<<grid, kCombineVec8Threads, 0, stream>>>(
                output, expert_output, sel_weight, slot_row_of, shared_output, shared_gate_weight,
                rows, top_k, features, expert_row_stride, shared_row_stride,
                shared_gate_row_stride, include_experts, gate_sigmoid, gate_bf16, nullptr);
        }
        return hipGetLastError();
    }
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

hipError_t launch_moe_combine_from_packed(
    shelf::bf16_t* output,
    const shelf::bf16_t* packed_bf16,
    const float* packed_weight,
    const uint32_t* tok_count,
    const shelf::bf16_t* shared_output,
    const void* shared_gate_weight,
    uint32_t rows,
    uint32_t top_k,
    uint32_t features,
    uint32_t output_row_stride,
    uint32_t packed_row_stride,
    uint32_t shared_row_stride,
    uint32_t shared_gate_row_stride,
    hipStream_t stream,
    bool gate_sigmoid,
    bool gate_bf16,
    shelf::bf16_t* peer_output) {
    if (output == nullptr || packed_bf16 == nullptr || packed_weight == nullptr ||
        tok_count == nullptr || rows == 0u || top_k == 0u || top_k > kCombineMaxTopK ||
        features == 0u) {
        return hipErrorInvalidValue;
    }
    if ((shared_output == nullptr) != (shared_gate_weight == nullptr)) {
        return hipErrorInvalidValue;
    }
    if (output_row_stride < features || packed_row_stride < features ||
        rows > INT32_MAX / top_k || output == packed_bf16 || peer_output == packed_bf16 ||
        peer_output == output) {
        return hipErrorInvalidValue;
    }
    if (shared_output != nullptr &&
        (shared_row_stride < features || shared_gate_row_stride == 0u)) {
        return hipErrorInvalidValue;
    }
    const bool vec8_ok =
        (features & 7u) == 0u && (output_row_stride & 7u) == 0u &&
        (packed_row_stride & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(output) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(packed_bf16) & 15u) == 0u &&
        (shared_output == nullptr ||
         ((shared_row_stride & 7u) == 0u && (reinterpret_cast<uintptr_t>(shared_output) & 15u) == 0u));
    if (peer_output != nullptr &&
        (!vec8_ok || output_row_stride != features || (reinterpret_cast<uintptr_t>(peer_output) & 15u) != 0u)) {
        return hipErrorInvalidValue;
    }
    if (vec8_ok) {
        const uint32_t vec_cols = features >> 3u;
        const dim3 grid(rows, (vec_cols + kCombineVec8Threads - 1u) / kCombineVec8Threads);
        if (peer_output != nullptr) {
            moe_combine_from_packed_vec8_kernel<true><<<grid, kCombineVec8Threads, 0, stream>>>(
                output, packed_bf16, packed_weight, tok_count, shared_output, shared_gate_weight,
                rows, top_k, features, output_row_stride, packed_row_stride, shared_row_stride,
                shared_gate_row_stride, gate_sigmoid, gate_bf16, peer_output);
        } else {
            moe_combine_from_packed_vec8_kernel<false><<<grid, kCombineVec8Threads, 0, stream>>>(
                output, packed_bf16, packed_weight, tok_count, shared_output, shared_gate_weight,
                rows, top_k, features, output_row_stride, packed_row_stride, shared_row_stride,
                shared_gate_row_stride, gate_sigmoid, gate_bf16, nullptr);
        }
        return hipGetLastError();
    }
    const dim3 grid(rows, (features + kCombineThreads - 1u) / kCombineThreads);
    moe_combine_from_packed_scalar_kernel<<<grid, kCombineThreads, 0, stream>>>(
        output, packed_bf16, packed_weight, tok_count, shared_output, shared_gate_weight,
        rows, top_k, features, output_row_stride, packed_row_stride, shared_row_stride,
        shared_gate_row_stride, gate_sigmoid, gate_bf16);
    return hipGetLastError();
}

bool moe_combine_hyper_apply_eligible(const MoeCombineHyperApplyArgs& args) noexcept {
    if (args.raw == nullptr || args.injection == nullptr || args.apply_output == nullptr) {
        return false;
    }
    if (args.top_k == 0u || args.top_k > kCombineMaxTopK) return false;
    if (args.packed_bf16 == nullptr) {
        if (args.sel_weight == nullptr || args.slot_row_of == nullptr) return false;
        if (args.include_experts && args.expert_output == nullptr) return false;
    } else {
        if (args.packed_weight == nullptr || args.tok_count == nullptr ||
            args.packed_row_stride < args.hidden ||
            (args.packed_row_stride & 7u) != 0u ||
            (reinterpret_cast<uintptr_t>(args.packed_bf16) & 15u) != 0u) {
            return false;
        }
    }
    if ((args.shared_output == nullptr) != (args.shared_gate_weight == nullptr)) return false;
    if (args.with_rmsnorm && (args.norm_weight == nullptr || args.norm_output == nullptr)) {
        return false;
    }
    if (args.rows == 0u || args.hc == 0u || args.hc > 8u || args.hidden == 0u) return false;
    if ((args.hidden & 7u) != 0u) return false;
    const uint64_t width64 = static_cast<uint64_t>(args.hc) * args.hidden;
    if (width64 > UINT32_MAX) return false;
    const uint32_t width = static_cast<uint32_t>(width64);
    if (args.packed_bf16 == nullptr && args.include_experts &&
        (args.expert_row_stride < args.hidden || (args.expert_row_stride & 7u) != 0u ||
         (reinterpret_cast<uintptr_t>(args.expert_output) & 15u) != 0u)) {
        return false;
    }
    if (args.shared_output != nullptr &&
        (args.shared_row_stride < args.hidden || (args.shared_row_stride & 7u) != 0u ||
         args.shared_gate_row_stride == 0u ||
         (reinterpret_cast<uintptr_t>(args.shared_output) & 15u) != 0u)) {
        return false;
    }
    if (args.raw_stride < width || (args.raw_stride & 7u) != 0u ||
        args.injection_stride < args.hc ||
        args.apply_output_stride < width || (args.apply_output_stride & 7u) != 0u) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(args.raw) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(args.apply_output) & 15u) != 0u) {
        return false;
    }
    if (args.with_rmsnorm &&
        (args.norm_output_stride < width || (args.norm_output_stride & 7u) != 0u ||
         (reinterpret_cast<uintptr_t>(args.norm_weight) & 15u) != 0u ||
         (reinterpret_cast<uintptr_t>(args.norm_output) & 15u) != 0u)) {
        return false;
    }
    const bool want_quant = (args.quant_codes != nullptr || args.quant_scales != nullptr);
    const bool want_inject = (args.inject_weight != nullptr || args.inject_output != nullptr);
    if (want_quant) {
        if (!args.with_rmsnorm || args.hc != 4u || args.hidden > kCombineVec8Threads * 8u ||
            (args.hidden & 31u) != 0u || args.quant_codes == nullptr ||
            args.quant_scales == nullptr || args.quant_codes_stride < width ||
            args.quant_scales_stride < (width >> 5u) ||
            (reinterpret_cast<uintptr_t>(args.quant_codes) & 7u) != 0u ||
            (args.quant_codes_stride & 7u) != 0u) {
            return false;
        }
    }
    if (want_inject) {
        if (!args.with_rmsnorm || args.hc != 4u || args.hidden > kCombineVec8Threads * 8u ||
            args.inject_weight == nullptr || args.inject_output == nullptr ||
            args.inject_output_stride < args.hc ||
            (reinterpret_cast<uintptr_t>(args.inject_weight) & 15u) != 0u) {
            return false;
        }
    }
    return true;
}

hipError_t launch_moe_combine_hyper_apply(
    const MoeCombineHyperApplyArgs& args,
    hipStream_t stream) {
    if (!moe_combine_hyper_apply_eligible(args)) return hipErrorNotSupported;
    const bool want_quant = args.quant_codes != nullptr;
    const bool want_inject = args.inject_weight != nullptr;
    if (args.hc == 4u && args.hidden <= kCombineVec8Threads * 8u) {
        const bool packed = args.packed_bf16 != nullptr;
        if (args.with_rmsnorm) {
            if (want_quant && want_inject) {
                if (packed) {
                    moe_combine_hyper_apply_hc4_single_kernel<true, true, true, true>
                        <<<args.rows, kCombineVec8Threads, 0, stream>>>(args);
                } else {
                    moe_combine_hyper_apply_hc4_single_kernel<true, true, true, false>
                        <<<args.rows, kCombineVec8Threads, 0, stream>>>(args);
                }
            } else if (want_quant) {
                if (packed) {
                    moe_combine_hyper_apply_hc4_single_kernel<true, true, false, true>
                        <<<args.rows, kCombineVec8Threads, 0, stream>>>(args);
                } else {
                    moe_combine_hyper_apply_hc4_single_kernel<true, true, false, false>
                        <<<args.rows, kCombineVec8Threads, 0, stream>>>(args);
                }
            } else if (want_inject) {
                if (packed) {
                    moe_combine_hyper_apply_hc4_single_kernel<true, false, true, true>
                        <<<args.rows, kCombineVec8Threads, 0, stream>>>(args);
                } else {
                    moe_combine_hyper_apply_hc4_single_kernel<true, false, true, false>
                        <<<args.rows, kCombineVec8Threads, 0, stream>>>(args);
                }
            } else {
                if (packed) {
                    moe_combine_hyper_apply_hc4_single_kernel<true, false, false, true>
                        <<<args.rows, kCombineVec8Threads, 0, stream>>>(args);
                } else {
                    moe_combine_hyper_apply_hc4_single_kernel<true, false, false, false>
                        <<<args.rows, kCombineVec8Threads, 0, stream>>>(args);
                }
            }
        } else {
            if (packed) {
                moe_combine_hyper_apply_hc4_single_kernel<false, false, false, true>
                    <<<args.rows, kCombineVec8Threads, 0, stream>>>(args);
            } else {
                moe_combine_hyper_apply_hc4_single_kernel<false, false, false, false>
                    <<<args.rows, kCombineVec8Threads, 0, stream>>>(args);
            }
        }
    } else {
        if (args.with_rmsnorm) {
            moe_combine_hyper_apply_general_kernel<true>
                <<<args.rows, kCombineVec8Threads, 0, stream>>>(args);
        } else {
            moe_combine_hyper_apply_general_kernel<false>
                <<<args.rows, kCombineVec8Threads, 0, stream>>>(args);
        }
    }
    return hipGetLastError();
}

}  // namespace shelf::kernel
