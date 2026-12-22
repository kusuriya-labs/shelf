#include <shelf/kernels/optimized/linear/lm_head_int8.h>
#include <shelf/components/gpu_mcu/infrastructure/launch_recorder.h>

#include <shelf/kernels/optimized/detail/device_arch.h>
#include <shelf/kernels/optimized/detail/lds_barrier_device.h>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace shelf::kernel {
#if defined(SHELF_GPU_MCU_HSACO)
namespace m5_int8_hsaco {
#endif
#if !defined(SHELF_GPU_MCU_HSACO)
namespace {
#endif

constexpr uint32_t kBlock = 32u;
constexpr uint32_t kVec = 4u;
constexpr uint32_t kChunk = 32u * kVec;
constexpr uint32_t kWarps = 8u;
constexpr uint32_t kThreads = kWarps * 32u;
constexpr uint32_t kMaxRows = 16u;
constexpr float kInt8Max = 127.0f;

using f16x8_t = _Float16 __attribute__((ext_vector_type(8)));
using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));
using f32x8_t = float __attribute__((ext_vector_type(8)));
using i32x2_t = int32_t __attribute__((ext_vector_type(2)));
using i32x8_t = int32_t __attribute__((ext_vector_type(8)));

constexpr uint32_t kWmmaVocabTile = 16u;
constexpr uint32_t kWmmaWarps = 8u;
constexpr uint32_t kWmmaThreads = kWmmaWarps * 32u;
constexpr uint32_t kWmmaKc = 256u;
constexpr uint32_t kWmmaPitch = kWmmaKc + 8u;
constexpr uint32_t kWmmaPrefetch = 8u;
constexpr uint32_t kWmmaBlocksPerChunk = kWmmaKc / kBlock;
constexpr uint32_t kWmmaBlockVocab = kWmmaVocabTile * kWmmaWarps;
constexpr uint32_t kWmmaMinRows = 5u;

// Smallest positive FP16 subnormal. A scale below it rounds to zero and would make
// the whole block unrepresentable, so it is the floor for a stored scale.
constexpr float kMinHalfSubnormal = 0x1p-24f;

__device__ __forceinline__ float bf16_value(const bf16_t* p) {
    return __bfloat162float(*reinterpret_cast<const __hip_bfloat16*>(p));
}

__device__ __forceinline__ float fp16_value(const fp16_t* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}

__device__ __forceinline__ fp16_t fp16_from_float(float v) {
    fp16_t out;
    *reinterpret_cast<__half*>(&out) = __float2half(v);
    return out;
}

__device__ __forceinline__ int8_t int8_code(float v) {
    const float rounded = rintf(v);
    const float clamped = fminf(fmaxf(rounded, -127.0f), 127.0f);
    return static_cast<int8_t>(static_cast<int32_t>(clamped));
}

#if defined(__gfx1200__) || defined(__gfx1201__)
__device__ __forceinline__ uint32_t pack_i8x4(
    float v0, float v1, float v2, float v3, float inv) {
    return static_cast<uint32_t>(static_cast<uint8_t>(int8_code(v0 * inv))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(int8_code(v1 * inv))) << 8u) |
           (static_cast<uint32_t>(static_cast<uint8_t>(int8_code(v2 * inv))) << 16u) |
           (static_cast<uint32_t>(static_cast<uint8_t>(int8_code(v3 * inv))) << 24u);
}
#endif

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (uint32_t offset = 16u; offset > 0u; offset >>= 1u)
        v += __shfl_xor(v, offset, 32);
    return v;
}

template <bool kOutBf16>
__device__ __forceinline__ void store_int8_w32_out(
    void* __restrict__ out, std::size_t index, float value) {
    if constexpr (kOutBf16) {
        static_cast<bf16_t*>(out)[index] =
            bf16_t{static_cast<uint16_t>(__bfloat16_as_ushort(__float2bfloat16(value)))};
    } else {
        static_cast<float*>(out)[index] = value;
    }
}

template <uint32_t kRows, bool kExact, bool kOutBf16>
__device__ __forceinline__ void lm_head_row_body(
    const bf16_t* __restrict__ hidden, uint32_t hidden_row_stride,
    const uint8_t* __restrict__ code_row, const fp16_t* __restrict__ scale_row,
    void* __restrict__ logits, uint32_t logits_row_stride,
    uint32_t rows, uint32_t row, uint32_t k, uint32_t lane) {
    float acc[kRows];
#pragma unroll
    for (uint32_t r = 0; r < kRows; ++r) acc[r] = 0.0f;

    for (uint32_t base = 0u; base < k; base += kChunk) {
        const uint32_t offset = base + lane * kVec;
        const uint32_t packed = *reinterpret_cast<const uint32_t*>(code_row + offset);
        const float scale = fp16_value(scale_row + offset / kBlock);
        const float w0 = static_cast<float>(static_cast<int8_t>(packed & 0xFFu)) * scale;
        const float w1 = static_cast<float>(static_cast<int8_t>((packed >> 8u) & 0xFFu)) * scale;
        const float w2 = static_cast<float>(static_cast<int8_t>((packed >> 16u) & 0xFFu)) * scale;
        const float w3 = static_cast<float>(static_cast<int8_t>((packed >> 24u) & 0xFFu)) * scale;
#pragma unroll
        for (uint32_t r = 0; r < kRows; ++r) {
            if (kExact || r < rows) {
                const bf16_t* h =
                    hidden + static_cast<std::size_t>(r) * hidden_row_stride + offset;
                acc[r] += w0 * bf16_value(h + 0) + w1 * bf16_value(h + 1) +
                          w2 * bf16_value(h + 2) + w3 * bf16_value(h + 3);
            }
        }
    }

#pragma unroll
    for (uint32_t r = 0; r < kRows; ++r) {
        if (kExact || r < rows) {
            const float sum = warp_sum(acc[r]);
            if (lane == 0u)
                store_int8_w32_out<kOutBf16>(
                    logits, static_cast<std::size_t>(r) * logits_row_stride + row, sum);
        }
    }
}

template <uint32_t kRows, bool kExact, bool kOutBf16>
__global__ __launch_bounds__(kThreads) void lm_head_int8_w32_kernel(
    const bf16_t* __restrict__ hidden, uint32_t hidden_row_stride,
    const uint8_t* __restrict__ codes, const fp16_t* __restrict__ scales,
    void* __restrict__ logits, uint32_t logits_row_stride,
    uint32_t rows, uint32_t vocab, uint32_t k) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t row = blockIdx.x * kWarps + warp;
    if (row >= vocab) return;
    const std::size_t code_offset = static_cast<std::size_t>(row) * k;
    const std::size_t scale_offset = static_cast<std::size_t>(row) * (k / kBlock);
    lm_head_row_body<kRows, kExact, kOutBf16>(
        hidden, hidden_row_stride, codes + code_offset,
        scales + scale_offset, logits, logits_row_stride,
        rows, row, k, lane);
}

template <uint32_t kRows, bool kExact, bool kOutBf16>
__global__ __launch_bounds__(kThreads) void linear_int8_w32_k32_kernel(
    const bf16_t* __restrict__ hidden, uint32_t hidden_row_stride,
    const uint8_t* __restrict__ codes, const fp16_t* __restrict__ scales,
    void* __restrict__ output, uint32_t output_row_stride,
    uint32_t rows, uint32_t out_features, uint32_t k) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t row = blockIdx.x * kWarps + warp;
    if (row >= out_features) return;
    const uint8_t* __restrict__ code_row = codes + static_cast<std::size_t>(row) * k;
    const fp16_t* __restrict__ scale_row = scales + static_cast<std::size_t>(row) * (k / kBlock);
    float acc[kRows];
#pragma unroll
    for (uint32_t r = 0; r < kRows; ++r) acc[r] = 0.0f;
    for (uint32_t base = 0u; base < k; base += kBlock) {
        const uint32_t offset = base + lane;
        const float scale = fp16_value(scale_row + (base >> 5u));
        const float w = static_cast<float>(static_cast<int8_t>(code_row[offset])) * scale;
#pragma unroll
        for (uint32_t r = 0; r < kRows; ++r) {
            if (kExact || r < rows) {
                acc[r] += w * bf16_value(
                    hidden + static_cast<std::size_t>(r) * hidden_row_stride + offset);
            }
        }
    }
#pragma unroll
    for (uint32_t r = 0; r < kRows; ++r) {
        if (kExact || r < rows) {
            const float sum = warp_sum(acc[r]);
            if (lane == 0u)
                store_int8_w32_out<kOutBf16>(
                    output, static_cast<std::size_t>(r) * output_row_stride + row, sum);
        }
    }
}

__device__ __forceinline__ f16x8_t w32_codes_to_f16x8(const uint2 raw) {
    const uint32_t words[2] = {raw.x, raw.y};
    f16x8_t out;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        out[i] = static_cast<_Float16>(static_cast<int8_t>(
            (words[i >> 2u] >> (8u * (i & 3u))) & 0xFFu));
    }
    return out;
}

__device__ __forceinline__ void w32_scales_to_floats(const uint4 raw, float* out) {
#pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t bits =
            (q == 0u) ? raw.x : (q == 1u) ? raw.y : (q == 2u) ? raw.z : raw.w;
        const f16x2_t pair = __builtin_bit_cast(f16x2_t, bits);
        out[2u * q] = static_cast<float>(pair[0]);
        out[2u * q + 1u] = static_cast<float>(pair[1]);
    }
}

template <bool kOutBf16>
__global__ __launch_bounds__(kWmmaThreads) void lm_head_int8_w32_wmma_kernel(
    const bf16_t* __restrict__ hidden, uint32_t hidden_row_stride,
    const uint8_t* __restrict__ codes, const fp16_t* __restrict__ scales,
    void* __restrict__ logits, uint32_t logits_row_stride,
    uint32_t rows, uint32_t vocab, uint32_t k) {
    const uint32_t row_start = blockIdx.y * kWmmaVocabTile;
    if (blockIdx.x * kWmmaBlockVocab >= vocab || row_start >= rows) return;

    __shared__ _Float16 stage[kWmmaVocabTile * kWmmaPitch];

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t a_shift = (lane >> 4u) * 8u;
    const uint32_t code_shift = (lane >> 4u) * 16u;
    const uint32_t vocab_base = blockIdx.x * kWmmaBlockVocab + warp * kWmmaVocabTile;
    const uint32_t vrow = vocab_base + lane16;
    const uint32_t vrow_safe = vrow < vocab ? vrow : vocab - 1u;
    const uint8_t* __restrict__ code_row = codes + static_cast<std::size_t>(vrow_safe) * k;
    const fp16_t* __restrict__ scale_row =
        scales + static_cast<std::size_t>(vrow_safe) * (k / kBlock);

    f32x8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t k0 = 0u; k0 < k; k0 += kWmmaKc) {
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < kWmmaVocabTile * kWmmaBlocksPerChunk * 4u;
             i += kWmmaThreads) {
            const uint32_t slot = i & 3u;
            const uint32_t block = (i >> 2u) % kWmmaBlocksPerChunk;
            const uint32_t r_local = (i >> 2u) / kWmmaBlocksPerChunk;
            const uint32_t r = row_start + r_local;
            _Float16* dst = stage + r_local * kWmmaPitch + (2u * block + (slot & 1u)) * 16u +
                            (slot >> 1u) * 8u;
            if (r < rows) {
                const bf16_t* src = hidden + static_cast<std::size_t>(r) * hidden_row_stride +
                                    k0 + block * kBlock + slot * 8u;
                dst[0] = static_cast<_Float16>(bf16_value(src + 0));
                dst[1] = static_cast<_Float16>(bf16_value(src + 1));
                dst[2] = static_cast<_Float16>(bf16_value(src + 2));
                dst[3] = static_cast<_Float16>(bf16_value(src + 3));
                dst[4] = static_cast<_Float16>(bf16_value(src + 4));
                dst[5] = static_cast<_Float16>(bf16_value(src + 5));
                dst[6] = static_cast<_Float16>(bf16_value(src + 6));
                dst[7] = static_cast<_Float16>(bf16_value(src + 7));
            } else {
                *reinterpret_cast<uint4*>(dst) = uint4{0u, 0u, 0u, 0u};
            }
        }
        __syncthreads();

        float scale[kWmmaBlocksPerChunk];
        w32_scales_to_floats(
            *reinterpret_cast<const uint4*>(scale_row + k0 / kBlock), scale);

        for (uint32_t group = 0u; group < kWmmaBlocksPerChunk; group += kWmmaPrefetch) {
            uint4 raw[kWmmaPrefetch];
#pragma unroll
            for (uint32_t u = 0u; u < kWmmaPrefetch; ++u)
                raw[u] = *reinterpret_cast<const uint4*>(
                    code_row + k0 + (group + u) * kBlock + code_shift);
#pragma unroll
            for (uint32_t u = 0u; u < kWmmaPrefetch; ++u) {
                const uint32_t base = (group + u) * kBlock + a_shift;
                const f16x8_t a0 =
                    *reinterpret_cast<const f16x8_t*>(stage + lane16 * kWmmaPitch + base);
                const f16x8_t a1 =
                    *reinterpret_cast<const f16x8_t*>(stage + lane16 * kWmmaPitch + base + 16u);
                const f32x8_t zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                f32x8_t step = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                    a0, w32_codes_to_f16x8(uint2{raw[u].x, raw[u].y}), zero);
                step = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                    a1, w32_codes_to_f16x8(uint2{raw[u].z, raw[u].w}), step);
                const float s = scale[group + u];
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) acc[j] = __builtin_fmaf(step[j], s, acc[j]);
            }
        }
    }

    const uint32_t row_base = row_start + (lane >> 4u) * 8u;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t row = row_base + j;
        if (row < rows && vrow < vocab)
            store_int8_w32_out<kOutBf16>(
                logits, static_cast<std::size_t>(row) * logits_row_stride + vrow, acc[j]);
    }
}

__global__ __launch_bounds__(256) void quantize_bf16_to_int8_w32_kernel(
    const bf16_t* __restrict__ src, uint32_t src_row_stride,
    uint8_t* __restrict__ codes, fp16_t* __restrict__ scales,
    uint32_t rows, uint32_t k) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t group = lane >> 3u;
    const uint32_t lane_in_group = lane & 7u;
    const uint32_t blocks_per_row = k / kBlock;
    const uint32_t groups_per_wave = 4u;
    const uint32_t waves_per_row =
        (blocks_per_row + groups_per_wave - 1u) / groups_per_wave;
    const uint32_t warps_per_block = blockDim.x >> 5u;
    const std::size_t total_waves = static_cast<std::size_t>(rows) * waves_per_row;
    const std::size_t wave_stride = static_cast<std::size_t>(gridDim.x) * warps_per_block;
    for (std::size_t wave =
             static_cast<std::size_t>(blockIdx.x) * warps_per_block + (threadIdx.x >> 5u);
         wave < total_waves; wave += wave_stride) {
        const uint32_t row = static_cast<uint32_t>(wave / waves_per_row);
        const uint32_t block =
            static_cast<uint32_t>(wave % waves_per_row) * groups_per_wave + group;
        if (block >= blocks_per_row) continue;
        const uint32_t element = block * kBlock + lane_in_group * kVec;
        const bf16_t* in = src + static_cast<std::size_t>(row) * src_row_stride + element;
        const float v0 = bf16_value(in + 0);
        const float v1 = bf16_value(in + 1);
        const float v2 = bf16_value(in + 2);
        const float v3 = bf16_value(in + 3);
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor(amax, 1u, 8u));
        amax = fmaxf(amax, __shfl_xor(amax, 2u, 8u));
        amax = fmaxf(amax, __shfl_xor(amax, 4u, 8u));
        const fp16_t stored = fp16_from_float(
            amax > 0.0f ? fmaxf(amax / kInt8Max, kMinHalfSubnormal) : 1.0f);
        const float inv = 1.0f / fp16_value(&stored);
        const int8_t c0 = int8_code(v0 * inv);
        const int8_t c1 = int8_code(v1 * inv);
        const int8_t c2 = int8_code(v2 * inv);
        const int8_t c3 = int8_code(v3 * inv);
        const uint32_t packed = static_cast<uint32_t>(static_cast<uint8_t>(c0)) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(c1)) << 8u) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(c2)) << 16u) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(c3)) << 24u);
        *reinterpret_cast<uint32_t*>(codes + static_cast<std::size_t>(row) * k + element) =
            packed;
        if (lane_in_group == 0u)
            scales[static_cast<std::size_t>(row) * blocks_per_row + block] = stored;
    }
}

template <uint32_t kRows, bool kExact, bool kOutBf16>
__global__ __launch_bounds__(256) void linear_int8_w32_wide_k_kernel(
    const bf16_t* __restrict__ hidden, uint32_t hidden_row_stride,
    const uint8_t* __restrict__ codes, const fp16_t* __restrict__ scales,
    void* __restrict__ output, uint32_t output_row_stride,
    uint32_t rows, uint32_t out_features, uint32_t k) {
    const uint32_t out_row = blockIdx.x;
    if (out_row >= out_features) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t grp_id = tid >> 1u;
    const uint32_t half_in_grp = tid & 1u;
    const uint32_t k_groups = k >> 5u;
    const uint8_t* __restrict__ code_row = codes + static_cast<std::size_t>(out_row) * k;
    const fp16_t* __restrict__ scale_row = scales + static_cast<std::size_t>(out_row) * k_groups;

    float acc[kRows];
#pragma unroll
    for (uint32_t r = 0u; r < kRows; ++r) acc[r] = 0.0f;

    for (uint32_t g = grp_id; g < k_groups; g += 128u) {
        const uint32_t k_off = (g << 5u) + (half_in_grp << 4u);
        const uint4 wv = *reinterpret_cast<const uint4*>(code_row + k_off);
        const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
        const float scale = fp16_value(scale_row + g);
#pragma unroll
        for (uint32_t r = 0u; r < kRows; ++r) {
            if (kExact || r < rows) {
                const bf16_t* hp =
                    hidden + static_cast<std::size_t>(r) * hidden_row_stride + k_off;
                const uint4 x0 = *reinterpret_cast<const uint4*>(hp);
                const uint4 x1 = *reinterpret_cast<const uint4*>(hp + 8u);
                const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                float dot = 0.0f;
#pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const uint32_t cw = ww[p];
                    const float w0 = static_cast<float>(static_cast<int8_t>(cw & 0xFFu));
                    const float w1 = static_cast<float>(static_cast<int8_t>((cw >> 8u) & 0xFFu));
                    const float w2 = static_cast<float>(static_cast<int8_t>((cw >> 16u) & 0xFFu));
                    const float w3 = static_cast<float>(static_cast<int8_t>((cw >> 24u) & 0xFFu));
                    const uint32_t xa = xw[2u * p];
                    const uint32_t xb = xw[2u * p + 1u];
                    dot = __fmaf_rn(w0, __uint_as_float((xa & 0xFFFFu) << 16u), dot);
                    dot = __fmaf_rn(w1, __uint_as_float(xa & 0xFFFF0000u), dot);
                    dot = __fmaf_rn(w2, __uint_as_float((xb & 0xFFFFu) << 16u), dot);
                    dot = __fmaf_rn(w3, __uint_as_float(xb & 0xFFFF0000u), dot);
                }
                acc[r] = __fmaf_rn(dot, scale, acc[r]);
            }
        }
    }

    __shared__ float s_red[8u * kRows];
#pragma unroll
    for (uint32_t r = 0u; r < kRows; ++r) {
        if (kExact || r < rows) {
            const float ws = warp_sum(acc[r]);
            if (lane == 0u) s_red[wave * kRows + r] = ws;
        }
    }
    __syncthreads();
    if (tid < kRows && (kExact || tid < rows)) {
        float sum = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) sum += s_red[w * kRows + tid];
        store_int8_w32_out<kOutBf16>(
            output, static_cast<std::size_t>(tid) * output_row_stride + out_row, sum);
    }
}

template <uint32_t kRows, bool kExact, bool kOutBf16>
inline hipError_t launch_lm_head_rows(
    const bf16_t* hidden, uint32_t hidden_row_stride,
    const uint8_t* weight_codes, const fp16_t* weight_scales,
    void* logits, uint32_t logits_row_stride,
    uint32_t rows, uint32_t vocab, uint32_t k, hipStream_t stream) {
    const bool wide_k_ok =
        vocab <= 1024u && k >= 1024u && (k % kChunk) == 0u &&
        (reinterpret_cast<uintptr_t>(hidden) & 15u) == 0u &&
        (hidden_row_stride & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(weight_codes) & 15u) == 0u;
    if (wide_k_ok) {
        SHELF_M5_TRIPLE_LAUNCH(
            (linear_int8_w32_wide_k_kernel<kRows, kExact, kOutBf16>), vocab, 256u, 0, stream,
            hidden, hidden_row_stride, weight_codes, weight_scales, logits,
            logits_row_stride, rows, vocab, k);
        return hipGetLastError();
    }
    const uint32_t grid = (vocab + kWarps - 1u) / kWarps;
    if ((k % kChunk) == 0u) {
        SHELF_M5_TRIPLE_LAUNCH(
            (lm_head_int8_w32_kernel<kRows, kExact, kOutBf16>), grid, kThreads, 0, stream,
            hidden, hidden_row_stride, weight_codes, weight_scales, logits,
            logits_row_stride, rows, vocab, k);
    } else {
        SHELF_M5_TRIPLE_LAUNCH(
            (linear_int8_w32_k32_kernel<kRows, kExact, kOutBf16>), grid, kThreads, 0, stream,
            hidden, hidden_row_stride, weight_codes, weight_scales, logits,
            logits_row_stride, rows, vocab, k);
    }
    return hipGetLastError();
}

template <bool kOutBf16>
inline hipError_t launch_lm_head_wmma(
    const bf16_t* hidden, uint32_t hidden_row_stride,
    const uint8_t* weight_codes, const fp16_t* weight_scales,
    void* logits, uint32_t logits_row_stride,
    uint32_t rows, uint32_t vocab, uint32_t k, hipStream_t stream) {
    const dim3 grid((vocab + kWmmaBlockVocab - 1u) / kWmmaBlockVocab,
                    (rows + kWmmaVocabTile - 1u) / kWmmaVocabTile);
    SHELF_M5_TRIPLE_LAUNCH(
        (lm_head_int8_w32_wmma_kernel<kOutBf16>), grid, kWmmaThreads, 0, stream,
        hidden, hidden_row_stride, weight_codes, weight_scales, logits,
        logits_row_stride, rows, vocab, k);
    return hipGetLastError();
}

template <bool kOutBf16>
inline hipError_t launch_linear_int8_w32_impl(
    const bf16_t* hidden, uint32_t hidden_row_stride,
    const uint8_t* weight_codes, const fp16_t* weight_scales,
    void* output, uint32_t output_row_stride,
    uint32_t rows, uint32_t out_features, uint32_t k, hipStream_t stream) {
    const uint64_t wmma_blocks =
        static_cast<uint64_t>((out_features + kWmmaBlockVocab - 1u) / kWmmaBlockVocab) *
        static_cast<uint64_t>((rows + kWmmaVocabTile - 1u) / kWmmaVocabTile);
    if (rows >= kWmmaMinRows && (k % kWmmaKc) == 0u && wmma_blocks >= 32ull)
        return launch_lm_head_wmma<kOutBf16>(hidden, hidden_row_stride, weight_codes, weight_scales,
                                             output, output_row_stride, rows, out_features, k, stream);
    const std::size_t out_elem_bytes = kOutBf16 ? sizeof(bf16_t) : sizeof(float);
    for (uint32_t r0 = 0u; r0 < rows; r0 += kMaxRows) {
        const uint32_t chunk = (rows - r0) < kMaxRows ? (rows - r0) : kMaxRows;
        const bf16_t* hin = hidden + static_cast<std::size_t>(r0) * hidden_row_stride;
        void* out_ptr = static_cast<uint8_t*>(output) +
                        static_cast<std::size_t>(r0) * output_row_stride * out_elem_bytes;
        hipError_t err = hipSuccess;
        switch (chunk) {
            case 1u:
                err = launch_lm_head_rows<1u, true, kOutBf16>(
                    hin, hidden_row_stride, weight_codes, weight_scales, out_ptr,
                    output_row_stride, chunk, out_features, k, stream);
                break;
            case 2u:
                err = launch_lm_head_rows<2u, true, kOutBf16>(
                    hin, hidden_row_stride, weight_codes, weight_scales, out_ptr,
                    output_row_stride, chunk, out_features, k, stream);
                break;
            case 3u:
                err = launch_lm_head_rows<4u, false, kOutBf16>(
                    hin, hidden_row_stride, weight_codes, weight_scales, out_ptr,
                    output_row_stride, chunk, out_features, k, stream);
                break;
            case 4u:
                err = launch_lm_head_rows<4u, true, kOutBf16>(
                    hin, hidden_row_stride, weight_codes, weight_scales, out_ptr,
                    output_row_stride, chunk, out_features, k, stream);
                break;
            case 5u:
            case 6u:
            case 7u:
                err = launch_lm_head_rows<8u, false, kOutBf16>(
                    hin, hidden_row_stride, weight_codes, weight_scales, out_ptr,
                    output_row_stride, chunk, out_features, k, stream);
                break;
            case 8u:
                err = launch_lm_head_rows<8u, true, kOutBf16>(
                    hin, hidden_row_stride, weight_codes, weight_scales, out_ptr,
                    output_row_stride, chunk, out_features, k, stream);
                break;
            case 16u:
                err = launch_lm_head_rows<kMaxRows, true, kOutBf16>(
                    hin, hidden_row_stride, weight_codes, weight_scales, out_ptr,
                    output_row_stride, chunk, out_features, k, stream);
                break;
            default:
                err = launch_lm_head_rows<kMaxRows, false, kOutBf16>(
                    hin, hidden_row_stride, weight_codes, weight_scales, out_ptr,
                    output_row_stride, chunk, out_features, k, stream);
                break;
        }
        if (err != hipSuccess) return err;
    }
    return hipSuccess;
}

template <bool kPreQuant, uint32_t kTileM, uint32_t kTileN, bool kOutBf16>
__global__ __launch_bounds__((kTileM / 16u) * 4u * 32u, 2) void linear_int8_w32_w8a8_kernel(
    const void* __restrict__ act_ptr, uint32_t act_row_stride,
    const float* __restrict__ act_scales, uint32_t act_scales_row_stride,
    const uint8_t* __restrict__ weight_codes, const fp16_t* __restrict__ weight_scales,
    void* __restrict__ output, uint32_t output_row_stride,
    uint32_t rows, uint32_t out_features, uint32_t k) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr uint32_t kTileK = 64u;
    constexpr uint32_t kPitch = 72u;
    constexpr uint32_t kGroups = 2u;
    constexpr uint32_t kWarpsM = kTileM / 16u;
    constexpr uint32_t kWarpsN = 4u;
    constexpr uint32_t kThreads = kWarpsM * kWarpsN * 32u;
    constexpr uint32_t kWN = kTileN / (kWarpsN * 16u);
    constexpr uint32_t kBRS = kThreads / 4u;
    constexpr uint32_t kBR = kTileN / kBRS;
    constexpr uint32_t kWSIters = (kTileN * kGroups) / kThreads;

    static_assert(kTileM == 16u || kTileM == 32u);
    static_assert(kTileN == 128u || kTileN == 256u);
    static_assert(kThreads == kTileM * 8u);
    static_assert(kTileN % kBRS == 0u);
    static_assert((kTileN * kGroups) % kThreads == 0u);

    const uint32_t m0 = blockIdx.y * kTileM;
    const uint32_t n0 = blockIdx.x * kTileN;
    if (m0 >= rows || n0 >= out_features) return;

    alignas(16) __shared__ uint8_t sA[kTileM * kPitch];
    alignas(16) __shared__ uint8_t sB[kTileN * kPitch];
    alignas(16) __shared__ float sAS[kTileM * kGroups];
    alignas(16) __shared__ float sWS[kTileN * kGroups];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t wm_id = warp / kWarpsN;
    const uint32_t wn_id = warp % kWarpsN;
    const uint32_t lane16 = lane & 15u;
    const uint32_t khalf = lane >> 4u;

    const uint32_t tr_a = tid >> 3u;
    const uint32_t lane_in_grp = tid & 7u;
    const uint32_t tr_b = tid >> 2u;
    const uint32_t kb_off = (tid & 3u) * 16u;
    const uint32_t total_groups = k >> 5u;

    const uint8_t* act_u8 = static_cast<const uint8_t*>(act_ptr);
    const bf16_t* act_bf16 = static_cast<const bf16_t*>(act_ptr);
    const uint16_t* ws_u16 = reinterpret_cast<const uint16_t*>(weight_scales);

    uint2 pa0 = make_uint2(0u, 0u);
    uint2 pa1 = make_uint2(0u, 0u);
    float ps_a = 0.0f;
    uint4 pb[kBR];
    uint16_t ps_w[kWSIters];

    auto fetch = [&](uint32_t k0) {
        const uint32_t rg = m0 + tr_a;
        const uint32_t g0 = k0 >> 5u;
        if constexpr (kPreQuant) {
            const uint32_t ka = k0 + lane_in_grp * 8u;
            pa0 = (rg < rows && ka < k)
                      ? *reinterpret_cast<const uint2*>(
                            act_u8 + static_cast<std::size_t>(rg) * act_row_stride + ka)
                      : make_uint2(0u, 0u);
            if (tid < kTileM * kGroups) {
                const uint32_t sr = m0 + (tid >> 1u);
                const uint32_t sg = g0 + (tid & 1u);
                ps_a = (sr < rows && sg < total_groups)
                           ? act_scales[static_cast<std::size_t>(sr) * act_scales_row_stride + sg]
                           : 0.0f;
            }
        } else {
            const uint32_t ka0 = k0 + lane_in_grp * 4u;
            const uint32_t ka1 = k0 + 32u + lane_in_grp * 4u;
            pa0 = (rg < rows && ka0 < k)
                      ? *reinterpret_cast<const uint2*>(
                            act_bf16 + static_cast<std::size_t>(rg) * act_row_stride + ka0)
                      : make_uint2(0u, 0u);
            pa1 = (rg < rows && ka1 < k)
                      ? *reinterpret_cast<const uint2*>(
                            act_bf16 + static_cast<std::size_t>(rg) * act_row_stride + ka1)
                      : make_uint2(0u, 0u);
        }
        #pragma unroll
        for (uint32_t i = 0u; i < kBR; ++i) {
            const uint32_t ng = n0 + tr_b + i * kBRS;
            const uint32_t kb = k0 + kb_off;
            pb[i] = (ng < out_features && kb < k)
                        ? *reinterpret_cast<const uint4*>(
                              weight_codes + static_cast<std::size_t>(ng) * k + kb)
                        : make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (uint32_t i = 0u; i < kWSIters; ++i) {
            const uint32_t idx = tid + i * kThreads;
            const uint32_t ng = n0 + (idx >> 1u);
            const uint32_t gg = g0 + (idx & 1u);
            ps_w[i] = (ng < out_features && gg < total_groups)
                          ? ws_u16[static_cast<std::size_t>(ng) * total_groups + gg]
                          : 0u;
        }
    };

    f32x8_t acc[kWN];
    #pragma unroll
    for (uint32_t nt = 0u; nt < kWN; ++nt) {
        acc[nt] = f32x8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint32_t a_row = wm_id * 16u + lane16;
    const uint32_t m_base = wm_id * 16u + khalf * 8u;

    fetch(0u);
    for (uint32_t k0 = 0u; k0 < k; k0 += kTileK) {
        if (k0 > 0u) __syncthreads();
        if constexpr (kPreQuant) {
            *reinterpret_cast<uint2*>(sA + tr_a * kPitch + lane_in_grp * 8u) = pa0;
            if (tid < kTileM * kGroups) sAS[tid] = ps_a;
        } else {
            auto quant_store = [&](uint2 raw, uint32_t g) {
                const float v0 = __uint_as_float((raw.x & 0xFFFFu) << 16u);
                const float v1 = __uint_as_float(raw.x & 0xFFFF0000u);
                const float v2 = __uint_as_float((raw.y & 0xFFFFu) << 16u);
                const float v3 = __uint_as_float(raw.y & 0xFFFF0000u);
                float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                amax = fmaxf(amax, __shfl_xor(amax, 1u, 8u));
                amax = fmaxf(amax, __shfl_xor(amax, 2u, 8u));
                amax = fmaxf(amax, __shfl_xor(amax, 4u, 8u));
                const bool nz = (amax > 0.0f && isfinite(amax));
                const float scale = nz ? (amax * (1.0f / kInt8Max)) : 1.0f;
                const float inv = nz ? __fdividef(kInt8Max, amax) : 0.0f;
                *reinterpret_cast<uint32_t*>(sA + tr_a * kPitch + g * 32u + lane_in_grp * 4u) =
                    pack_i8x4(v0, v1, v2, v3, inv);
                if (lane_in_grp == 0u) sAS[tr_a * kGroups + g] = scale;
            };
            quant_store(pa0, 0u);
            quant_store(pa1, 1u);
        }
        #pragma unroll
        for (uint32_t i = 0u; i < kBR; ++i) {
            uint8_t* dst = sB + (tr_b + i * kBRS) * kPitch + kb_off;
            *reinterpret_cast<uint2*>(dst) = make_uint2(pb[i].x, pb[i].y);
            *reinterpret_cast<uint2*>(dst + 8u) = make_uint2(pb[i].z, pb[i].w);
        }
        #pragma unroll
        for (uint32_t i = 0u; i < kWSIters; ++i) {
            sWS[tid + i * kThreads] = __half2float(__ushort_as_half(ps_w[i]));
        }
        __syncthreads();
        if (k0 + kTileK < k) fetch(k0 + kTileK);

        #pragma unroll
        for (uint32_t g = 0u; g < kGroups; ++g) {
            const uint32_t g_k = g * 32u;
            const uint2 av0 =
                *reinterpret_cast<const uint2*>(sA + a_row * kPitch + g_k + khalf * 8u);
            const uint2 av1 =
                *reinterpret_cast<const uint2*>(sA + a_row * kPitch + g_k + 16u + khalf * 8u);
            const i32x2_t af0{static_cast<int32_t>(av0.x), static_cast<int32_t>(av0.y)};
            const i32x2_t af1{static_cast<int32_t>(av1.x), static_cast<int32_t>(av1.y)};
            float as[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) as[j] = sAS[(m_base + j) * kGroups + g];

            #pragma unroll
            for (uint32_t nt = 0u; nt < kWN; ++nt) {
                const uint32_t b_row = (wn_id * kWN + nt) * 16u + lane16;
                const uint2 bv0 =
                    *reinterpret_cast<const uint2*>(sB + b_row * kPitch + g_k + khalf * 8u);
                const uint2 bv1 =
                    *reinterpret_cast<const uint2*>(sB + b_row * kPitch + g_k + 16u + khalf * 8u);
                const i32x2_t bf0{static_cast<int32_t>(bv0.x), static_cast<int32_t>(bv0.y)};
                const i32x2_t bf1{static_cast<int32_t>(bv1.x), static_cast<int32_t>(bv1.y)};
                i32x8_t step{0, 0, 0, 0, 0, 0, 0, 0};
                step = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, af0, true, bf0, step, false);
                step = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, af1, true, bf1, step, false);
                const float ws = sWS[b_row * kGroups + g];
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    acc[nt][j] = __builtin_fmaf(static_cast<float>(step[j]), ws * as[j], acc[nt][j]);
                }
            }
        }
    }

    const uint32_t row_base = m0 + m_base;
    #pragma unroll
    for (uint32_t nt = 0u; nt < kWN; ++nt) {
        const uint32_t col = n0 + (wn_id * kWN + nt) * 16u + lane16;
        if (col >= out_features) continue;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row = row_base + j;
            if (row < rows) {
                store_int8_w32_out<kOutBf16>(
                    output, static_cast<std::size_t>(row) * output_row_stride + col, acc[nt][j]);
            }
        }
    }
#else
    (void)act_ptr;
    (void)act_row_stride;
    (void)act_scales;
    (void)act_scales_row_stride;
    (void)weight_codes;
    (void)weight_scales;
    (void)output;
    (void)output_row_stride;
    (void)rows;
    (void)out_features;
    (void)k;
#endif
}

template <uint32_t kTileM, uint32_t kTileN, uint32_t kTileK, uint32_t kWarpsM, uint32_t kWarpsN,
          bool kOutBf16, bool kSiluQuantOut = false>
__global__ __launch_bounds__(kWarpsM * kWarpsN * 32u, 2) void linear_int8_w32_w8a8_pq_k128_kernel(
    const uint8_t* __restrict__ act_codes, uint32_t act_codes_row_stride,
    const float* __restrict__ act_scales, uint32_t act_scales_row_stride,
    const uint8_t* __restrict__ weight_codes, const fp16_t* __restrict__ weight_scales,
    void* __restrict__ output, uint32_t output_row_stride,
    uint32_t rows, uint32_t out_features, uint32_t k,
    float* __restrict__ out_scales = nullptr, uint32_t out_scales_row_stride = 0u,
    float silu_scale_in = 1.0f) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr uint32_t kThreads = kWarpsM * kWarpsN * 32u;
    constexpr uint32_t kWM = kTileM / (kWarpsM * 16u);
    constexpr uint32_t kWN = kTileN / (kWarpsN * 16u);
    constexpr uint32_t kGroups = kTileK / 32u;
    constexpr uint32_t kPitch = kTileK + 16u;
    constexpr uint32_t kChunks = kTileK / 16u;
    constexpr uint32_t kAIters = (kTileM * kChunks + kThreads - 1u) / kThreads;
    constexpr uint32_t kBIters = (kTileN * kChunks + kThreads - 1u) / kThreads;
    constexpr uint32_t kASIters = (kTileM * kGroups + kThreads - 1u) / kThreads;
    constexpr uint32_t kWSIters = (kTileN * kGroups + kThreads - 1u) / kThreads;
    static_assert(kTileK == 128u);
    static_assert(kWM * kWarpsM * 16u == kTileM);
    static_assert(kWN * kWarpsN * 16u == kTileN);

    const uint32_t m0 = blockIdx.y * kTileM;
    const uint32_t n0 = blockIdx.x * kTileN;
    if (m0 >= rows || n0 >= out_features) return;

    alignas(16) __shared__ uint8_t sA[kTileM * kPitch];
    alignas(16) __shared__ uint8_t sB[kTileN * kPitch];
    alignas(16) __shared__ float sAS[kGroups * kTileM];
    alignas(16) __shared__ float sWS[kGroups * kTileN];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t wm_id = warp / kWarpsN;
    const uint32_t wn_id = warp % kWarpsN;
    const uint32_t lane16 = lane & 15u;
    const uint32_t khalf = lane >> 4u;
    const uint32_t kh_off = khalf << 3u;
    const uint32_t total_groups = k >> 5u;
    const uint16_t* ws_u16 = reinterpret_cast<const uint16_t*>(weight_scales);

    uint4 pa[kAIters];
    uint4 pb[kBIters];
    float psa[kASIters];
    uint16_t psw[kWSIters];

    auto fetch = [&](uint32_t k0) {
        const uint32_t g0 = k0 >> 5u;
        #pragma unroll
        for (uint32_t i = 0u; i < kAIters; ++i) {
            const uint32_t idx = tid + i * kThreads;
            if (idx < kTileM * kChunks) {
                const uint32_t rl = idx >> 3u;
                const uint32_t kc = (idx & 7u) << 4u;
                const uint32_t rg = m0 + rl;
                pa[i] = (rg < rows && (k0 + kc) < k)
                            ? *reinterpret_cast<const uint4*>(
                                  act_codes + static_cast<std::size_t>(rg) * act_codes_row_stride +
                                  k0 + kc)
                            : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < kBIters; ++i) {
            const uint32_t idx = tid + i * kThreads;
            if (idx < kTileN * kChunks) {
                const uint32_t nl = idx >> 3u;
                const uint32_t kc = (idx & 7u) << 4u;
                const uint32_t ng = n0 + nl;
                pb[i] = (ng < out_features && (k0 + kc) < k)
                            ? *reinterpret_cast<const uint4*>(
                                  weight_codes + static_cast<std::size_t>(ng) * k + k0 + kc)
                            : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < kASIters; ++i) {
            const uint32_t idx = tid + i * kThreads;
            if (idx < kTileM * kGroups) {
                const uint32_t rg = m0 + (idx >> 2u);
                const uint32_t gg = g0 + (idx & 3u);
                psa[i] = (rg < rows && gg < total_groups)
                             ? act_scales[static_cast<std::size_t>(rg) * act_scales_row_stride + gg]
                             : 0.0f;
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < kWSIters; ++i) {
            const uint32_t idx = tid + i * kThreads;
            if (idx < kTileN * kGroups) {
                const uint32_t ng = n0 + (idx >> 2u);
                const uint32_t gg = g0 + (idx & 3u);
                psw[i] = (ng < out_features && gg < total_groups)
                             ? ws_u16[static_cast<std::size_t>(ng) * total_groups + gg]
                             : 0u;
            }
        }
    };

    f32x8_t acc[kWM][kWN];
    #pragma unroll
    for (uint32_t mt = 0u; mt < kWM; ++mt) {
        #pragma unroll
        for (uint32_t nt = 0u; nt < kWN; ++nt) {
            acc[mt][nt] = f32x8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    fetch(0u);
    for (uint32_t k0 = 0u; k0 < k; k0 += kTileK) {
        if (k0 > 0u) detail::lds_barrier();
        #pragma unroll
        for (uint32_t i = 0u; i < kAIters; ++i) {
            const uint32_t idx = tid + i * kThreads;
            if (idx < kTileM * kChunks) {
                *reinterpret_cast<uint4*>(sA + (idx >> 3u) * kPitch + ((idx & 7u) << 4u)) = pa[i];
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < kBIters; ++i) {
            const uint32_t idx = tid + i * kThreads;
            if (idx < kTileN * kChunks) {
                *reinterpret_cast<uint4*>(sB + (idx >> 3u) * kPitch + ((idx & 7u) << 4u)) = pb[i];
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < kASIters; ++i) {
            const uint32_t idx = tid + i * kThreads;
            if (idx < kTileM * kGroups) {
                sAS[(idx & 3u) * kTileM + (idx >> 2u)] = psa[i];
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < kWSIters; ++i) {
            const uint32_t idx = tid + i * kThreads;
            if (idx < kTileN * kGroups) {
                sWS[(idx & 3u) * kTileN + (idx >> 2u)] = __half2float(__ushort_as_half(psw[i]));
            }
        }
        detail::lds_barrier();
        if (k0 + kTileK < k) fetch(k0 + kTileK);

        #pragma unroll
        for (uint32_t g = 0u; g < kGroups; ++g) {
            const uint32_t gk = g * 32u + kh_off;
            i32x2_t af0[kWM];
            i32x2_t af1[kWM];
            float4 as0[kWM];
            float4 as1[kWM];
            #pragma unroll
            for (uint32_t mt = 0u; mt < kWM; ++mt) {
                const uint32_t m_row = (wm_id * kWM + mt) * 16u + lane16;
                const uint8_t* ap = sA + m_row * kPitch + gk;
                const uint2 av0 = *reinterpret_cast<const uint2*>(ap);
                const uint2 av1 = *reinterpret_cast<const uint2*>(ap + 16u);
                af0[mt] = i32x2_t{static_cast<int32_t>(av0.x), static_cast<int32_t>(av0.y)};
                af1[mt] = i32x2_t{static_cast<int32_t>(av1.x), static_cast<int32_t>(av1.y)};
                const uint32_t m_base = (wm_id * kWM + mt) * 16u + kh_off;
                as0[mt] = *reinterpret_cast<const float4*>(sAS + g * kTileM + m_base);
                as1[mt] = *reinterpret_cast<const float4*>(sAS + g * kTileM + m_base + 4u);
            }
            #pragma unroll
            for (uint32_t nt = 0u; nt < kWN; ++nt) {
                const uint32_t n_row = (wn_id * kWN + nt) * 16u + lane16;
                const uint8_t* bp = sB + n_row * kPitch + gk;
                const uint2 bv0 = *reinterpret_cast<const uint2*>(bp);
                const uint2 bv1 = *reinterpret_cast<const uint2*>(bp + 16u);
                const i32x2_t bf0{static_cast<int32_t>(bv0.x), static_cast<int32_t>(bv0.y)};
                const i32x2_t bf1{static_cast<int32_t>(bv1.x), static_cast<int32_t>(bv1.y)};
                const float ws = sWS[g * kTileN + n_row];
                #pragma unroll
                for (uint32_t mt = 0u; mt < kWM; ++mt) {
                    i32x8_t step{0, 0, 0, 0, 0, 0, 0, 0};
                    step = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, af0[mt], true, bf0, step, false);
                    step = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, af1[mt], true, bf1, step, false);
                    acc[mt][nt][0] = __builtin_fmaf(static_cast<float>(step[0]), ws * as0[mt].x, acc[mt][nt][0]);
                    acc[mt][nt][1] = __builtin_fmaf(static_cast<float>(step[1]), ws * as0[mt].y, acc[mt][nt][1]);
                    acc[mt][nt][2] = __builtin_fmaf(static_cast<float>(step[2]), ws * as0[mt].z, acc[mt][nt][2]);
                    acc[mt][nt][3] = __builtin_fmaf(static_cast<float>(step[3]), ws * as0[mt].w, acc[mt][nt][3]);
                    acc[mt][nt][4] = __builtin_fmaf(static_cast<float>(step[4]), ws * as1[mt].x, acc[mt][nt][4]);
                    acc[mt][nt][5] = __builtin_fmaf(static_cast<float>(step[5]), ws * as1[mt].y, acc[mt][nt][5]);
                    acc[mt][nt][6] = __builtin_fmaf(static_cast<float>(step[6]), ws * as1[mt].z, acc[mt][nt][6]);
                    acc[mt][nt][7] = __builtin_fmaf(static_cast<float>(step[7]), ws * as1[mt].w, acc[mt][nt][7]);
                }
            }
        }
    }

    if constexpr (kSiluQuantOut) {
        static_assert((kWN & 1u) == 0u);
        uint8_t* dst_codes = static_cast<uint8_t*>(output);
        #pragma unroll
        for (uint32_t ng = 0u; ng < kWN / 2u; ++ng) {
            const uint32_t nt0 = ng * 2u;
            const uint32_t col0 = n0 + (wn_id * kWN + nt0) * 16u + lane16;
            const uint32_t grp = (n0 + (wn_id * kWN + nt0) * 16u) >> 5u;
            if (col0 + 16u < out_features) {
                #pragma unroll
                for (uint32_t mt = 0u; mt < kWM; ++mt) {
                    const uint32_t row_base = m0 + (wm_id * kWM + mt) * 16u + kh_off;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint32_t row = row_base + j;
                        if (row >= rows) continue;
                        const float x0 = __bfloat162float(__float2bfloat16(acc[mt][nt0][j]));
                        const float xs0 = x0 * silu_scale_in;
                        const float v0 =
                            __bfloat162float(__float2bfloat16(__fdividef(xs0, 1.0f + __expf(-xs0))));
                        const float x1 = __bfloat162float(__float2bfloat16(acc[mt][nt0 + 1u][j]));
                        const float xs1 = x1 * silu_scale_in;
                        const float v1 =
                            __bfloat162float(__float2bfloat16(__fdividef(xs1, 1.0f + __expf(-xs1))));
                        float amax = fmaxf(fabsf(v0), fabsf(v1));
                        amax = fmaxf(amax, __shfl_xor(amax, 1u, 16u));
                        amax = fmaxf(amax, __shfl_xor(amax, 2u, 16u));
                        amax = fmaxf(amax, __shfl_xor(amax, 4u, 16u));
                        amax = fmaxf(amax, __shfl_xor(amax, 8u, 16u));
                        const bool nz = (amax > 0.0f && isfinite(amax));
                        const float scale = nz ? (amax * (1.0f / kInt8Max)) : 1.0f;
                        const float inv = nz ? __fdividef(kInt8Max, amax) : 0.0f;
                        const std::size_t row_off = static_cast<std::size_t>(row) * output_row_stride;
                        dst_codes[row_off + col0] = static_cast<uint8_t>(int8_code(v0 * inv));
                        dst_codes[row_off + col0 + 16u] = static_cast<uint8_t>(int8_code(v1 * inv));
                        if (lane16 == 0u) {
                            out_scales[static_cast<std::size_t>(row) * out_scales_row_stride + grp] =
                                scale;
                        }
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (uint32_t mt = 0u; mt < kWM; ++mt) {
            const uint32_t row_base = m0 + (wm_id * kWM + mt) * 16u + kh_off;
            #pragma unroll
            for (uint32_t nt = 0u; nt < kWN; ++nt) {
                const uint32_t col = n0 + (wn_id * kWN + nt) * 16u + lane16;
                if (col >= out_features) continue;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t row = row_base + j;
                    if (row < rows) {
                        store_int8_w32_out<kOutBf16>(
                            output, static_cast<std::size_t>(row) * output_row_stride + col,
                            acc[mt][nt][j]);
                    }
                }
            }
        }
    }
#else
    (void)act_codes;
    (void)act_codes_row_stride;
    (void)act_scales;
    (void)act_scales_row_stride;
    (void)weight_codes;
    (void)weight_scales;
    (void)output;
    (void)output_row_stride;
    (void)rows;
    (void)out_features;
    (void)k;
    (void)out_scales;
    (void)out_scales_row_stride;
    (void)silu_scale_in;
#endif
}

template <bool kApplySilu>
__global__ __launch_bounds__(256) void quant_bf16_to_int8_g32_kernel(
    const bf16_t* __restrict__ src, uint32_t src_row_stride,
    uint8_t* __restrict__ dst_codes, uint32_t dst_codes_row_stride,
    float* __restrict__ dst_scales, uint32_t dst_scales_row_stride,
    float scale_in, uint32_t rows, uint32_t k) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const uint32_t groups_per_row = k >> 5u;
    const uint32_t g_idx = blockIdx.x * 64u + (threadIdx.x >> 2u);
    if (g_idx >= rows * groups_per_row) return;
    const uint32_t lane4 = threadIdx.x & 3u;
    const uint32_t row = g_idx / groups_per_row;
    const uint32_t grp = g_idx % groups_per_row;
    const uint32_t col = grp * 32u + lane4 * 8u;

    const uint4 raw = *reinterpret_cast<const uint4*>(
        src + static_cast<std::size_t>(row) * src_row_stride + col);
    auto decode = [&](uint32_t bits) -> float {
        const float x = __uint_as_float(bits);
        if constexpr (kApplySilu) {
            const float xs = x * scale_in;
            const float y = __fdividef(xs, 1.0f + __expf(-xs));
            return __bfloat162float(__float2bfloat16(y));
        } else {
            return x;
        }
    };
    const float v0 = decode((raw.x & 0xFFFFu) << 16u);
    const float v1 = decode(raw.x & 0xFFFF0000u);
    const float v2 = decode((raw.y & 0xFFFFu) << 16u);
    const float v3 = decode(raw.y & 0xFFFF0000u);
    const float v4 = decode((raw.z & 0xFFFFu) << 16u);
    const float v5 = decode(raw.z & 0xFFFF0000u);
    const float v6 = decode((raw.w & 0xFFFFu) << 16u);
    const float v7 = decode(raw.w & 0xFFFF0000u);

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
        fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
    amax = fmaxf(amax, __shfl_xor(amax, 1u, 4u));
    amax = fmaxf(amax, __shfl_xor(amax, 2u, 4u));
    const bool nz = (amax > 0.0f && isfinite(amax));
    const float scale = nz ? (amax * (1.0f / kInt8Max)) : 1.0f;
    const float inv = nz ? __fdividef(kInt8Max, amax) : 0.0f;

    *reinterpret_cast<uint2*>(
        dst_codes + static_cast<std::size_t>(row) * dst_codes_row_stride + col) =
        make_uint2(pack_i8x4(v0, v1, v2, v3, inv), pack_i8x4(v4, v5, v6, v7, inv));
    if (lane4 == 0u) {
        dst_scales[static_cast<std::size_t>(row) * dst_scales_row_stride + grp] = scale;
    }
#else
    (void)src;
    (void)src_row_stride;
    (void)dst_codes;
    (void)dst_codes_row_stride;
    (void)dst_scales;
    (void)dst_scales_row_stride;
    (void)scale_in;
    (void)rows;
    (void)k;
#endif
}

__global__ __launch_bounds__(64u, 4) void linear_int8_w32_w8a8_pq_splitk_kernel(
    const uint8_t* __restrict__ act_codes, uint32_t act_row_stride,
    const float* __restrict__ act_scales, uint32_t act_scales_row_stride,
    const uint8_t* __restrict__ weight_codes, const fp16_t* __restrict__ weight_scales,
    float* __restrict__ partial, uint32_t rows, uint32_t out_features, uint32_t k,
    uint32_t splits) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr uint32_t kTileM = 16u;
    constexpr uint32_t kTileN = 32u;
    constexpr uint32_t kTileK = 64u;
    constexpr uint32_t kPitch = 72u;
    constexpr uint32_t kGroups = 2u;

    __shared__ alignas(16) uint8_t sA[kTileM * kPitch];
    __shared__ alignas(16) uint8_t sB[kTileN * kPitch];
    __shared__ alignas(16) float sAS[kTileM * kGroups];
    __shared__ alignas(16) float sWS[kTileN * kGroups];

    const uint32_t tid = threadIdx.x;
    const uint32_t wn_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t khalf = lane >> 4u;

    const uint32_t n0 = blockIdx.x * kTileN;
    const uint32_t m0 = blockIdx.y * kTileM;
    const uint32_t split_id = blockIdx.z;
    if (m0 >= rows || n0 >= out_features) return;

    const uint32_t total_groups = k >> 5u;
    const uint32_t k_tiles = k / kTileK;
    const uint32_t k_begin = (k_tiles * split_id / splits) * kTileK;
    const uint32_t k_end = (k_tiles * (split_id + 1u) / splits) * kTileK;

    const uint32_t tr_a = tid >> 3u;
    const uint32_t ka_off = (tid & 7u) * 8u;
    const uint32_t tr_b = tid >> 2u;
    const uint32_t kb_off = (tid & 3u) * 16u;
    const uint32_t sr_a = tid >> 1u;
    const uint32_t sg_a = tid & 1u;
    const uint32_t sr_b = tid >> 1u;
    const uint32_t sg_b = tid & 1u;
    const uint16_t* ws_u16 = reinterpret_cast<const uint16_t*>(weight_scales);

    uint2 pa0 = make_uint2(0u, 0u);
    uint2 pa1 = make_uint2(0u, 0u);
    uint4 pb0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pb1 = make_uint4(0u, 0u, 0u, 0u);
    float psa = 0.0f;
    uint16_t psw = 0u;

    auto fetch = [&](uint32_t k0) {
        const uint32_t rg0 = m0 + tr_a;
        const uint32_t rg1 = m0 + tr_a + 8u;
        const uint32_t ka = k0 + ka_off;
        pa0 = (rg0 < rows && ka < k)
                  ? *reinterpret_cast<const uint2*>(
                        act_codes + static_cast<std::size_t>(rg0) * act_row_stride + ka)
                  : make_uint2(0u, 0u);
        pa1 = (rg1 < rows && ka < k)
                  ? *reinterpret_cast<const uint2*>(
                        act_codes + static_cast<std::size_t>(rg1) * act_row_stride + ka)
                  : make_uint2(0u, 0u);
        const uint32_t ng0 = n0 + tr_b;
        const uint32_t ng1 = n0 + tr_b + 16u;
        const uint32_t kb = k0 + kb_off;
        pb0 = (ng0 < out_features && kb < k)
                  ? *reinterpret_cast<const uint4*>(
                        weight_codes + static_cast<std::size_t>(ng0) * k + kb)
                  : make_uint4(0u, 0u, 0u, 0u);
        pb1 = (ng1 < out_features && kb < k)
                  ? *reinterpret_cast<const uint4*>(
                        weight_codes + static_cast<std::size_t>(ng1) * k + kb)
                  : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t g0 = k0 >> 5u;
        if (tid < kTileM * kGroups) {
            const uint32_t rga = m0 + sr_a;
            const uint32_t gga = g0 + sg_a;
            psa = (rga < rows && gga < total_groups)
                      ? act_scales[static_cast<std::size_t>(rga) * act_scales_row_stride + gga]
                      : 0.0f;
        }
        const uint32_t ngb = n0 + sr_b;
        const uint32_t ggb = g0 + sg_b;
        psw = (ngb < out_features && ggb < total_groups)
                  ? ws_u16[static_cast<std::size_t>(ngb) * total_groups + ggb]
                  : 0u;
    };

    const uint32_t a_row = lane16;
    const uint32_t b_row = wn_id * 16u + lane16;
    const uint32_t m_base = khalf * 8u;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (k_begin < k_end) {
        fetch(k_begin);
        for (uint32_t k0 = k_begin; k0 < k_end; k0 += kTileK) {
            if (k0 > k_begin) __syncthreads();
            *reinterpret_cast<uint2*>(sA + tr_a * kPitch + ka_off) = pa0;
            *reinterpret_cast<uint2*>(sA + (tr_a + 8u) * kPitch + ka_off) = pa1;
            uint8_t* d0 = sB + tr_b * kPitch + kb_off;
            *reinterpret_cast<uint2*>(d0) = make_uint2(pb0.x, pb0.y);
            *reinterpret_cast<uint2*>(d0 + 8u) = make_uint2(pb0.z, pb0.w);
            uint8_t* d1 = sB + (tr_b + 16u) * kPitch + kb_off;
            *reinterpret_cast<uint2*>(d1) = make_uint2(pb1.x, pb1.y);
            *reinterpret_cast<uint2*>(d1 + 8u) = make_uint2(pb1.z, pb1.w);
            if (tid < kTileM * kGroups) sAS[tid] = psa;
            sWS[tid] = __half2float(__ushort_as_half(psw));
            __syncthreads();
            if (k0 + kTileK < k_end) fetch(k0 + kTileK);

            #pragma unroll
            for (uint32_t g = 0u; g < kGroups; ++g) {
                const uint32_t g_k = g * 32u;
                const uint2 av0 =
                    *reinterpret_cast<const uint2*>(sA + a_row * kPitch + g_k + khalf * 8u);
                const uint2 av1 =
                    *reinterpret_cast<const uint2*>(sA + a_row * kPitch + g_k + 16u + khalf * 8u);
                const i32x2_t af0{static_cast<int32_t>(av0.x), static_cast<int32_t>(av0.y)};
                const i32x2_t af1{static_cast<int32_t>(av1.x), static_cast<int32_t>(av1.y)};
                const uint2 bv0 =
                    *reinterpret_cast<const uint2*>(sB + b_row * kPitch + g_k + khalf * 8u);
                const uint2 bv1 =
                    *reinterpret_cast<const uint2*>(sB + b_row * kPitch + g_k + 16u + khalf * 8u);
                const i32x2_t bf0{static_cast<int32_t>(bv0.x), static_cast<int32_t>(bv0.y)};
                const i32x2_t bf1{static_cast<int32_t>(bv1.x), static_cast<int32_t>(bv1.y)};
                i32x8_t step{0, 0, 0, 0, 0, 0, 0, 0};
                step = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, af0, true, bf0, step, false);
                step = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, af1, true, bf1, step, false);
                const float ws = sWS[b_row * kGroups + g];
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    acc[j] = __builtin_fmaf(
                        static_cast<float>(step[j]), ws * sAS[(m_base + j) * kGroups + g], acc[j]);
                }
            }
        }
    }
    const uint32_t col = n0 + b_row;
    if (col < out_features) {
        const std::size_t split_base = static_cast<std::size_t>(split_id) * rows * out_features;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row = m0 + m_base + j;
            if (row < rows) {
                partial[split_base + static_cast<std::size_t>(row) * out_features + col] = acc[j];
            }
        }
    }
#else
    (void)act_codes;
    (void)act_row_stride;
    (void)act_scales;
    (void)act_scales_row_stride;
    (void)weight_codes;
    (void)weight_scales;
    (void)partial;
    (void)rows;
    (void)out_features;
    (void)k;
    (void)splits;
#endif
}

template <bool kOutBf16>
__global__ __launch_bounds__(256u) void linear_int8_w32_w8a8_splitk_reduce_kernel(
    const float* __restrict__ partial, void* __restrict__ output, uint32_t output_row_stride,
    uint32_t rows, uint32_t out_features, uint32_t splits) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    const uint32_t total = rows * out_features;
    if (idx >= total) return;
    const uint32_t row = idx / out_features;
    const uint32_t col = idx - row * out_features;
    float sum = 0.0f;
    for (uint32_t s = 0u; s < splits; ++s) {
        sum += partial[static_cast<std::size_t>(s) * total + idx];
    }
    store_int8_w32_out<kOutBf16>(
        output, static_cast<std::size_t>(row) * output_row_stride + col, sum);
}

template <bool kPreQuant, bool kOutBf16>
inline hipError_t dispatch_linear_int8_w32_w8a8(
    const void* act_ptr, uint32_t act_row_stride,
    const float* act_scales, uint32_t act_scales_row_stride,
    const uint8_t* weight_codes, const fp16_t* weight_scales,
    void* output, uint32_t output_row_stride,
    uint32_t rows, uint32_t out_features, uint32_t k, hipStream_t stream,
    int32_t* split_k_scratch = nullptr, std::size_t split_k_scratch_bytes = 0u) {
    if constexpr (kPreQuant) {
        const std::size_t required = int8_w32_splitk_workspace_bytes(rows, out_features, k);
        if (split_k_scratch != nullptr && required != 0u && required <= split_k_scratch_bytes) {
            const uint32_t grid_n = (out_features + 31u) / 32u;
            const uint32_t grid_m = (rows + 15u) / 16u;
            const uint32_t splits = int8_w32_splitk_splits(rows, out_features, k);
            if (splits > 1u) {
                float* partial_f32 = reinterpret_cast<float*>(split_k_scratch);
                const dim3 grid(grid_n, grid_m, splits);
                linear_int8_w32_w8a8_pq_splitk_kernel<<<grid, 64u, 0, stream>>>(
                    static_cast<const uint8_t*>(act_ptr), act_row_stride, act_scales,
                    act_scales_row_stride, weight_codes, weight_scales, partial_f32, rows,
                    out_features, k, splits);
                const hipError_t err = hipGetLastError();
                if (err != hipSuccess) return err;
                const uint32_t total = rows * out_features;
                linear_int8_w32_w8a8_splitk_reduce_kernel<kOutBf16>
                    <<<(total + 255u) / 256u, 256u, 0, stream>>>(
                        partial_f32, output, output_row_stride, rows, out_features, splits);
                return hipGetLastError();
            }
        }
        const bool aligned16 =
            (reinterpret_cast<uintptr_t>(act_ptr) & 15u) == 0u && (act_row_stride & 15u) == 0u;
        if (aligned16 && rows >= 128u) {
            if (rows >= 1024u) {
                constexpr uint32_t kTileM = 128u;
                constexpr uint32_t kTileN = 64u;
                const dim3 grid((out_features + kTileN - 1u) / kTileN, (rows + kTileM - 1u) / kTileM);
                linear_int8_w32_w8a8_pq_k128_kernel<kTileM, kTileN, 128u, 4u, 2u, kOutBf16>
                    <<<grid, 256u, 0, stream>>>(
                        static_cast<const uint8_t*>(act_ptr), act_row_stride, act_scales,
                        act_scales_row_stride, weight_codes, weight_scales, output, output_row_stride,
                        rows, out_features, k);
            } else {
                constexpr uint32_t kTileM = 64u;
                constexpr uint32_t kTileN = 128u;
                const dim3 grid((out_features + kTileN - 1u) / kTileN, (rows + kTileM - 1u) / kTileM);
                linear_int8_w32_w8a8_pq_k128_kernel<kTileM, kTileN, 128u, 4u, 2u, kOutBf16>
                    <<<grid, 256u, 0, stream>>>(
                        static_cast<const uint8_t*>(act_ptr), act_row_stride, act_scales,
                        act_scales_row_stride, weight_codes, weight_scales, output, output_row_stride,
                        rows, out_features, k);
            }
            return hipGetLastError();
        }
    }
    if (rows <= 512u) {
        constexpr uint32_t kTileM = 16u;
        constexpr uint32_t kTileN = 128u;
        const dim3 grid((out_features + kTileN - 1u) / kTileN, (rows + kTileM - 1u) / kTileM);
        linear_int8_w32_w8a8_kernel<kPreQuant, kTileM, kTileN, kOutBf16>
            <<<grid, 128u, 0, stream>>>(act_ptr, act_row_stride, act_scales, act_scales_row_stride,
                                        weight_codes, weight_scales, output, output_row_stride,
                                        rows, out_features, k);
    } else if (out_features >= 256u && out_features <= 512u) {
        constexpr uint32_t kTileM = 32u;
        constexpr uint32_t kTileN = 256u;
        const dim3 grid((out_features + kTileN - 1u) / kTileN, (rows + kTileM - 1u) / kTileM);
        linear_int8_w32_w8a8_kernel<kPreQuant, kTileM, kTileN, kOutBf16>
            <<<grid, 256u, 0, stream>>>(act_ptr, act_row_stride, act_scales, act_scales_row_stride,
                                        weight_codes, weight_scales, output, output_row_stride,
                                        rows, out_features, k);
    } else {
        constexpr uint32_t kTileM = 32u;
        constexpr uint32_t kTileN = 128u;
        const dim3 grid((out_features + kTileN - 1u) / kTileN, (rows + kTileM - 1u) / kTileM);
        linear_int8_w32_w8a8_kernel<kPreQuant, kTileM, kTileN, kOutBf16>
            <<<grid, 256u, 0, stream>>>(act_ptr, act_row_stride, act_scales, act_scales_row_stride,
                                        weight_codes, weight_scales, output, output_row_stride,
                                        rows, out_features, k);
    }
    return hipGetLastError();
}

#if !defined(SHELF_GPU_MCU_HSACO)
}
#endif

hipError_t launch_linear_int8_w32_w8a8_prequant_silu_quant(
    const uint8_t* act_codes, uint32_t act_codes_row_stride,
    const float* act_scales, uint32_t act_scales_row_stride,
    const uint8_t* weight_codes, const fp16_t* weight_scales,
    uint8_t* dst_codes, uint32_t dst_codes_row_stride,
    float* dst_scales, uint32_t dst_scales_row_stride,
    float silu_scale_in, uint32_t rows, uint32_t out_features, uint32_t k, hipStream_t stream) {
    if (act_codes == nullptr || act_scales == nullptr || weight_codes == nullptr ||
        weight_scales == nullptr || dst_codes == nullptr || dst_scales == nullptr) {
        return hipErrorInvalidValue;
    }
    if (rows == 0u || out_features == 0u || k == 0u || (k % kBlock) != 0u ||
        (out_features % kBlock) != 0u) {
        return hipErrorInvalidValue;
    }
    if ((reinterpret_cast<uintptr_t>(weight_codes) & 15u) != 0u ||
        act_codes_row_stride < k || act_scales_row_stride < (k >> 5u) ||
        dst_codes_row_stride < out_features || dst_scales_row_stride < (out_features >> 5u)) {
        return hipErrorInvalidValue;
    }
    if (!detail::device_supports_gfx12_wmma() || rows <= 512u ||
        (reinterpret_cast<uintptr_t>(act_codes) & 15u) != 0u || (act_codes_row_stride & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(dst_codes) & 7u) != 0u || (dst_codes_row_stride & 7u) != 0u) {
        return hipErrorNotSupported;
    }
    if (rows >= 1024u) {
        constexpr uint32_t kTileM = 128u;
        constexpr uint32_t kTileN = 64u;
        const dim3 grid(1u + (out_features - 1u) / kTileN, 1u + (rows - 1u) / kTileM);
        linear_int8_w32_w8a8_pq_k128_kernel<kTileM, kTileN, 128u, 4u, 2u, true, true>
            <<<grid, 256u, 0, stream>>>(
                act_codes, act_codes_row_stride, act_scales, act_scales_row_stride,
                weight_codes, weight_scales, dst_codes, dst_codes_row_stride,
                rows, out_features, k, dst_scales, dst_scales_row_stride, silu_scale_in);
    } else {
        constexpr uint32_t kTileM = 64u;
        constexpr uint32_t kTileN = 128u;
        const dim3 grid(1u + (out_features - 1u) / kTileN, 1u + (rows - 1u) / kTileM);
        linear_int8_w32_w8a8_pq_k128_kernel<kTileM, kTileN, 128u, 4u, 2u, true, true>
            <<<grid, 256u, 0, stream>>>(
                act_codes, act_codes_row_stride, act_scales, act_scales_row_stride,
                weight_codes, weight_scales, dst_codes, dst_codes_row_stride,
                rows, out_features, k, dst_scales, dst_scales_row_stride, silu_scale_in);
    }
    return hipGetLastError();
}

hipError_t launch_quantize_bf16_to_int8_g32(
    const bf16_t* src, uint32_t src_row_stride,
    uint8_t* dst_codes, uint32_t dst_codes_row_stride,
    float* dst_scales, uint32_t dst_scales_row_stride,
    uint32_t rows, uint32_t k, hipStream_t stream) {
    if (src == nullptr || dst_codes == nullptr || dst_scales == nullptr) {
        return hipErrorInvalidValue;
    }
    if (rows == 0u || k == 0u || (k % kBlock) != 0u) return hipErrorInvalidValue;
    if (src_row_stride < k || dst_codes_row_stride < k || dst_scales_row_stride < (k >> 5u)) {
        return hipErrorInvalidValue;
    }
    if ((reinterpret_cast<uintptr_t>(src) & 15u) != 0u || (src_row_stride & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(dst_codes) & 7u) != 0u || (dst_codes_row_stride & 7u) != 0u) {
        return hipErrorInvalidValue;
    }
    const uint64_t total_groups = static_cast<uint64_t>(rows) * (k >> 5u);
    const uint64_t grid64 = (total_groups + 63ull) / 64ull;
    if (total_groups > UINT32_MAX) return hipErrorInvalidValue;
    quant_bf16_to_int8_g32_kernel<false><<<static_cast<uint32_t>(grid64), 256u, 0, stream>>>(
        src, src_row_stride, dst_codes, dst_codes_row_stride, dst_scales, dst_scales_row_stride,
        1.0f, rows, k);
    return hipGetLastError();
}

hipError_t launch_silu_scale_quant_int8_g32(
    const bf16_t* src, uint32_t src_row_stride,
    uint8_t* dst_codes, uint32_t dst_codes_row_stride,
    float* dst_scales, uint32_t dst_scales_row_stride,
    float scale_in, uint32_t rows, uint32_t k, hipStream_t stream) {
    if (src == nullptr || dst_codes == nullptr || dst_scales == nullptr) {
        return hipErrorInvalidValue;
    }
    if (rows == 0u || k == 0u || (k % kBlock) != 0u) return hipErrorInvalidValue;
    if (src_row_stride < k || dst_codes_row_stride < k || dst_scales_row_stride < (k >> 5u)) {
        return hipErrorInvalidValue;
    }
    if ((reinterpret_cast<uintptr_t>(src) & 15u) != 0u || (src_row_stride & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(dst_codes) & 7u) != 0u || (dst_codes_row_stride & 7u) != 0u) {
        return hipErrorInvalidValue;
    }
    const uint64_t total_groups = static_cast<uint64_t>(rows) * (k >> 5u);
    const uint64_t grid64 = (total_groups + 63ull) / 64ull;
    if (total_groups > UINT32_MAX) return hipErrorInvalidValue;
    quant_bf16_to_int8_g32_kernel<true><<<static_cast<uint32_t>(grid64), 256u, 0, stream>>>(
        src, src_row_stride, dst_codes, dst_codes_row_stride, dst_scales, dst_scales_row_stride,
        scale_in, rows, k);
    return hipGetLastError();
}

hipError_t launch_linear_int8_w32(
    const bf16_t* hidden, uint32_t hidden_row_stride,
    const uint8_t* weight_codes, const fp16_t* weight_scales,
    void* output, uint32_t output_row_stride, Int8W32GemmOutputDType output_dtype,
    uint32_t rows, uint32_t out_features, uint32_t k, hipStream_t stream, bool prefill_w8a8) {
    if (hidden == nullptr || weight_codes == nullptr || weight_scales == nullptr ||
        output == nullptr)
        return hipErrorInvalidValue;
    if (rows == 0u || out_features == 0u || k == 0u) return hipErrorInvalidValue;
    if ((k % kBlock) != 0u || hidden_row_stride < k || output_row_stride < out_features)
        return hipErrorInvalidValue;
    if (output_dtype == Int8W32GemmOutputDType::BF16) {
        const bool w8a8_ok =
            prefill_w8a8 && rows > kMaxRows && detail::device_supports_gfx12_wmma() &&
            (reinterpret_cast<uintptr_t>(hidden) & 7u) == 0u &&
            (hidden_row_stride & 3u) == 0u &&
            (reinterpret_cast<uintptr_t>(weight_codes) & 15u) == 0u;
        if (w8a8_ok) {
            return dispatch_linear_int8_w32_w8a8<false, true>(
                hidden, hidden_row_stride, nullptr, 0u, weight_codes, weight_scales, output,
                output_row_stride, rows, out_features, k, stream);
        }
        return launch_linear_int8_w32_impl<true>(
            hidden, hidden_row_stride, weight_codes, weight_scales, output, output_row_stride,
            rows, out_features, k, stream);
    }
    return launch_linear_int8_w32_impl<false>(
        hidden, hidden_row_stride, weight_codes, weight_scales, output, output_row_stride,
        rows, out_features, k, stream);
}

hipError_t launch_linear_int8_w32_w8a8_prequant(
    const uint8_t* act_codes, uint32_t act_codes_row_stride,
    const float* act_scales, uint32_t act_scales_row_stride,
    const uint8_t* weight_codes, const fp16_t* weight_scales,
    void* output, uint32_t output_row_stride, Int8W32GemmOutputDType output_dtype,
    uint32_t rows, uint32_t out_features, uint32_t k, hipStream_t stream,
    int32_t* split_k_scratch, std::size_t split_k_scratch_bytes) {
    if (act_codes == nullptr || act_scales == nullptr || weight_codes == nullptr ||
        weight_scales == nullptr || output == nullptr) {
        return hipErrorInvalidValue;
    }
    if (rows == 0u || out_features == 0u || k == 0u) return hipErrorInvalidValue;
    if ((k % kBlock) != 0u || act_codes_row_stride < k ||
        act_scales_row_stride < (k / kBlock) || output_row_stride < out_features) {
        return hipErrorInvalidValue;
    }
    if ((reinterpret_cast<uintptr_t>(act_codes) & 7u) != 0u ||
        (act_codes_row_stride & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(weight_codes) & 15u) != 0u) {
        return hipErrorInvalidValue;
    }
    if (!detail::device_supports_gfx12_wmma()) return hipErrorNotSupported;
    if (output_dtype == Int8W32GemmOutputDType::BF16) {
        return dispatch_linear_int8_w32_w8a8<true, true>(
            act_codes, act_codes_row_stride, act_scales, act_scales_row_stride,
            weight_codes, weight_scales, output, output_row_stride,
            rows, out_features, k, stream, split_k_scratch, split_k_scratch_bytes);
    }
    return dispatch_linear_int8_w32_w8a8<true, false>(
        act_codes, act_codes_row_stride, act_scales, act_scales_row_stride,
        weight_codes, weight_scales, output, output_row_stride,
        rows, out_features, k, stream, split_k_scratch, split_k_scratch_bytes);
}

hipError_t launch_lm_head_int8_w32(
    const bf16_t* hidden, uint32_t hidden_row_stride,
    const uint8_t* weight_codes, const fp16_t* weight_scales,
    float* logits, uint32_t logits_row_stride,
    uint32_t rows, uint32_t vocab, uint32_t k, hipStream_t stream) {
    if (hidden == nullptr || weight_codes == nullptr || weight_scales == nullptr ||
        logits == nullptr)
        return hipErrorInvalidValue;
    if (rows == 0u || rows > kMaxRows || vocab == 0u || k == 0u) return hipErrorInvalidValue;
    if ((k % kChunk) != 0u || hidden_row_stride < k || logits_row_stride < vocab)
        return hipErrorInvalidValue;
    return launch_linear_int8_w32_impl<false>(
        hidden, hidden_row_stride, weight_codes, weight_scales, logits, logits_row_stride,
        rows, vocab, k, stream);
}

hipError_t launch_quantize_bf16_to_int8_w32(
    const bf16_t* src, uint32_t src_row_stride,
    uint8_t* codes, fp16_t* scales,
    uint32_t rows, uint32_t k, hipStream_t stream) {
    if (src == nullptr || codes == nullptr || scales == nullptr) return hipErrorInvalidValue;
    if (rows == 0u || k == 0u || (k % kBlock) != 0u || src_row_stride < k)
        return hipErrorInvalidValue;
    const std::size_t work = static_cast<std::size_t>(rows) * (k / kBlock);
    if (work == 0u) return hipErrorInvalidValue;
    constexpr uint32_t kThreadsPerBlock = 256u;
    uint32_t grid = static_cast<uint32_t>((work + kThreadsPerBlock - 1u) / kThreadsPerBlock);
    if (grid > 65535u) grid = 65535u;
    quantize_bf16_to_int8_w32_kernel<<<grid, kThreadsPerBlock, 0, stream>>>(
        src, src_row_stride, codes, scales, rows, k);
    return hipGetLastError();
}

#if defined(SHELF_GPU_MCU_HSACO)
}
#endif
}  // namespace shelf::kernel
