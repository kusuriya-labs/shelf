#include <shelf/kernels/optimized/gdn/conv1d.h>
#include <shelf/kernels/optimized/gdn/detail/gdn_prepare_device.h>
#if defined(SHELF_GPU_MCU_HSACO)
#include <shelf/components/gpu_mcu/infrastructure/mcu_chain.h>
#include <shelf/components/gpu_mcu/workers/moe_exl3_abi.h>
#endif
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace shelf::kernel {

namespace {

using bf16 = __hip_bfloat16;

constexpr uint32_t kConvThreads = 256;
static_assert(kConvThreads == kGdnConv1dThreads);
constexpr uint32_t kConvRowTile = 32;

uint32_t conv_row_tile() {
    const char* e = std::getenv("SHELF_GDN_CONV1D_TILE");
    if (e == nullptr) return kConvRowTile;
    const long v = std::strtol(e, nullptr, 10);
    if (v <= 0) return 0;
    return v < 3 ? 3u : (v > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(v));
}

}  // namespace

uint32_t gdn_conv1d_row_tile() { return conv_row_tile(); }

extern "C" __global__ __launch_bounds__(kConvThreads)
void shelf_gdn_conv1d_bf16_f32(
    const bf16* __restrict__ input,
    float* __restrict__ output,
    const bf16* __restrict__ conv_weight,
    bf16* __restrict__ conv_state,
    const ::shelf::runtime::DeviceRequestDescriptor* __restrict__ requests,
    uint32_t actual_rows,
    uint32_t input_row_stride,
    uint32_t output_row_stride,
    uint32_t conv_dim,
    uint32_t state_index,
    uint32_t max_sequences,
    uint64_t conv_slot_stride,
    uint64_t conv_layer_stride,
    uint64_t conv_history_stride,
    uint32_t row_tile,
    bf16* __restrict__ conv_history_store,
    uint64_t conv_history_row_stride,
    uint32_t capture_rows,
    uint32_t capture_verify_only,
    const int32_t* __restrict__ row_parent) {
    const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_dim) return;
    const ::shelf::runtime::DeviceRequestDescriptor req = requests[blockIdx.y];
    const uint32_t slot = req.request_handle.slot;
    if (slot >= max_sequences || req.row_begin >= actual_rows) return;
    const uint32_t available = actual_rows - req.row_begin;
    const uint32_t count = req.row_count < available ? req.row_count : available;

    const uint32_t t0 = blockIdx.z * row_tile;
    if (t0 >= count) return;
    const uint32_t remaining = count - t0;
    const uint32_t t_end = remaining < row_tile ? remaining : row_tile;
    const uint32_t row0 = req.row_begin + t0;

    bf16* state_row = conv_state
                    + static_cast<size_t>(slot) * conv_slot_stride
                    + static_cast<size_t>(state_index) * conv_layer_stride;
    const bf16* w = conv_weight + static_cast<size_t>(ch) * 4u;

    float s0 = 0.f;
    float s1 = 0.f;
    float s2 = 0.f;
    if (row_parent == nullptr) {
        if (t0 == 0u) {
            s0 = __bfloat162float(state_row[ch]);
            s1 = __bfloat162float(state_row[conv_history_stride + ch]);
            s2 = __bfloat162float(state_row[static_cast<size_t>(2) * conv_history_stride + ch]);
        } else {
            s0 = __bfloat162float(
                input[static_cast<size_t>(row0 - 3u) * input_row_stride + ch]);
            s1 = __bfloat162float(
                input[static_cast<size_t>(row0 - 2u) * input_row_stride + ch]);
            s2 = __bfloat162float(
                input[static_cast<size_t>(row0 - 1u) * input_row_stride + ch]);
        }
    }
    const float w0 = __bfloat162float(w[0]);
    const float w1 = __bfloat162float(w[1]);
    const float w2 = __bfloat162float(w[2]);
    const float w3 = __bfloat162float(w[3]);

    for (uint32_t t = 0; t < t_end; ++t) {
        const uint32_t row = row0 + t;
        if (row_parent != nullptr) {
            const int32_t parent = row_parent[row];
            if (t > 0u && parent == static_cast<int32_t>(row) - 1) {
            } else if (parent < 0) {
                s0 = __bfloat162float(state_row[ch]);
                s1 = __bfloat162float(state_row[conv_history_stride + ch]);
                s2 = __bfloat162float(
                    state_row[static_cast<size_t>(2) * conv_history_stride + ch]);
            } else if (conv_history_store != nullptr &&
                       static_cast<uint32_t>(parent) < capture_rows) {
                const bf16* hp = conv_history_store
                               + static_cast<size_t>(parent) * conv_history_row_stride
                               + static_cast<size_t>(state_index) * conv_layer_stride;
                s0 = __bfloat162float(hp[ch]);
                s1 = __bfloat162float(hp[conv_history_stride + ch]);
                s2 = __bfloat162float(hp[static_cast<size_t>(2) * conv_history_stride + ch]);
            } else {
                s0 = 0.f;
                s1 = 0.f;
                s2 = 0.f;
            }
        }
        const float x = __bfloat162float(
            input[static_cast<size_t>(row) * input_row_stride + ch]);
        const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        s0 = s1;
        s1 = s2;
        s2 = x;
        output[static_cast<size_t>(row) * output_row_stride + ch] = y;
        const bool verify_only = capture_verify_only != 0u;
        const bool local_history = verify_only && capture_rows < actual_rows && row_parent == nullptr;
        const uint32_t hist_row = local_history ? row - req.row_begin : row;
        if (conv_history_store != nullptr && hist_row < capture_rows &&
            (!verify_only ||
             req.execution_class ==
                 ::shelf::runtime::ExecutionClass::SPEC_VERIFY)) {
            bf16* hp = conv_history_store
                     + static_cast<size_t>(hist_row) * conv_history_row_stride
                     + static_cast<size_t>(state_index) * conv_layer_stride;
            hp[ch] = __float2bfloat16(s0);
            hp[conv_history_stride + ch] = __float2bfloat16(s1);
            hp[static_cast<size_t>(2) * conv_history_stride + ch] = __float2bfloat16(s2);
        }
    }

    if (t0 == 0u) {
        if (t_end < count) {
            const size_t end = static_cast<size_t>(req.row_begin) + count;
            s0 = __bfloat162float(input[(end - 3u) * input_row_stride + ch]);
            s1 = __bfloat162float(input[(end - 2u) * input_row_stride + ch]);
            s2 = __bfloat162float(input[(end - 1u) * input_row_stride + ch]);
        }
        state_row[ch] = __float2bfloat16(s0);
        state_row[conv_history_stride + ch] = __float2bfloat16(s1);
        state_row[static_cast<size_t>(2) * conv_history_stride + ch] = __float2bfloat16(s2);
    }
}

hipError_t launch_gdn_conv1d_bf16_f32(
    const GdnConv1dArgs& args,
    hipStream_t stream) {
    if (args.input == nullptr || args.output == nullptr ||
        args.conv_weight == nullptr || args.conv_state == nullptr ||
        args.requests == nullptr)
        return hipErrorInvalidValue;
    if (args.num_requests == 0u || args.actual_rows == 0u || args.conv_dim == 0u)
        return hipErrorInvalidValue;
    if (args.conv_history != 3u)
        return hipErrorNotSupported;
    const uint32_t row_tile =
        args.row_parent != nullptr ? 0u : gdn_conv1d_row_tile();
    const uint32_t tiled_rows =
        args.max_request_rows != 0u ? args.max_request_rows : args.actual_rows;
    const uint32_t tiles = gdn_conv1d_tiles(row_tile, tiled_rows);
    const uint32_t blocks_x = gdn_conv1d_blocks_x(args.conv_dim);
    dim3 grid(blocks_x, args.num_requests, tiles);
    shelf_gdn_conv1d_bf16_f32<<<grid, kConvThreads, 0, stream>>>(
        reinterpret_cast<const bf16*>(args.input), args.output,
        reinterpret_cast<const bf16*>(args.conv_weight),
        reinterpret_cast<bf16*>(args.conv_state), args.requests,
        args.actual_rows, args.input_row_stride, args.output_row_stride,
        args.conv_dim, args.state_index, args.max_sequences,
        args.conv_slot_stride, args.conv_layer_stride, args.conv_history_stride,
        gdn_conv1d_resolved_row_tile(row_tile, args.actual_rows),
        reinterpret_cast<bf16*>(args.conv_history_store), args.conv_history_row_stride,
        args.capture_rows, args.capture_verify_only, args.row_parent);
    return hipGetLastError();
}

namespace {

__device__ __forceinline__ float conv_bf16_bits_to_f32(uint16_t bits) {
    return __builtin_bit_cast(float, static_cast<uint32_t>(bits) << 16u);
}

__device__ __forceinline__ uint16_t conv_f32_to_bf16_bits(float v) {
    return __builtin_bit_cast(uint16_t, __float2bfloat16(v));
}

__device__ __forceinline__ void conv_unpack_bf16x4(uint2 u, float (&dst)[4]) {
    dst[0] = conv_bf16_bits_to_f32(static_cast<uint16_t>(u.x & 0xFFFFu));
    dst[1] = conv_bf16_bits_to_f32(static_cast<uint16_t>(u.x >> 16u));
    dst[2] = conv_bf16_bits_to_f32(static_cast<uint16_t>(u.y & 0xFFFFu));
    dst[3] = conv_bf16_bits_to_f32(static_cast<uint16_t>(u.y >> 16u));
}

__device__ __forceinline__ uint2 conv_pack_bf16x4(const float (&src)[4]) {
    const uint32_t b0 = conv_f32_to_bf16_bits(src[0]);
    const uint32_t b1 = conv_f32_to_bf16_bits(src[1]);
    const uint32_t b2 = conv_f32_to_bf16_bits(src[2]);
    const uint32_t b3 = conv_f32_to_bf16_bits(src[3]);
    return make_uint2(b0 | (b1 << 16u), b2 | (b3 << 16u));
}

}

__device__ __forceinline__ void gdn_conv1d_silu_qk_fused_body(
    const bf16* __restrict__ input,
    const bf16* __restrict__ conv_weight,
    bf16* __restrict__ conv_state,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    bf16* __restrict__ v_out,
    const ::shelf::runtime::DeviceRequestDescriptor* __restrict__ requests,
    uint32_t actual_rows,
    uint32_t input_row_stride,
    uint32_t q_out_stride,
    uint32_t k_out_stride,
    uint32_t v_out_stride,
    uint32_t conv_dim,
    uint32_t qk_dim,
    uint32_t state_index,
    uint32_t max_sequences,
    uint64_t conv_slot_stride,
    uint64_t conv_layer_stride,
    uint64_t conv_history_stride,
    uint32_t row_tile,
    float q_eps,
    float k_eps,
    float q_scale) {
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t head = blockIdx.x * 8u + wave;
    const uint32_t total_heads = conv_dim >> 7u;
    if (head >= total_heads) return;

    const ::shelf::runtime::DeviceRequestDescriptor req = requests[blockIdx.y];
    const uint32_t slot = req.request_handle.slot;
    if (slot >= max_sequences || req.row_begin >= actual_rows) return;
    const uint32_t available = actual_rows - req.row_begin;
    const uint32_t count = req.row_count < available ? req.row_count : available;

    const uint32_t t0 = blockIdx.z * row_tile;
    if (t0 >= count) return;
    const uint32_t remaining = count - t0;
    const uint32_t t_end = remaining < row_tile ? remaining : row_tile;
    const uint32_t row0 = req.row_begin + t0;

    const uint32_t ch = head * 128u + lane * 4u;
    const uint32_t qk_heads = qk_dim >> 7u;
    const bool is_q = head < qk_heads;
    const bool is_k = !is_q && head < (qk_heads << 1u);

    bf16* state_row = conv_state
                    + static_cast<size_t>(slot) * conv_slot_stride
                    + static_cast<size_t>(state_index) * conv_layer_stride;

    const uint4 wraw0 = *reinterpret_cast<const uint4*>(conv_weight + static_cast<size_t>(ch) * 4u);
    const uint4 wraw1 = *reinterpret_cast<const uint4*>(conv_weight + static_cast<size_t>(ch + 2u) * 4u);
    float w0[4], w1[4], w2[4], w3[4];
    float wc0[4], wc1[4], wc2[4], wc3[4];
    conv_unpack_bf16x4(make_uint2(wraw0.x, wraw0.y), wc0);
    conv_unpack_bf16x4(make_uint2(wraw0.z, wraw0.w), wc1);
    conv_unpack_bf16x4(make_uint2(wraw1.x, wraw1.y), wc2);
    conv_unpack_bf16x4(make_uint2(wraw1.z, wraw1.w), wc3);
    w0[0] = wc0[0]; w1[0] = wc0[1]; w2[0] = wc0[2]; w3[0] = wc0[3];
    w0[1] = wc1[0]; w1[1] = wc1[1]; w2[1] = wc1[2]; w3[1] = wc1[3];
    w0[2] = wc2[0]; w1[2] = wc2[1]; w2[2] = wc2[2]; w3[2] = wc2[3];
    w0[3] = wc3[0]; w1[3] = wc3[1]; w2[3] = wc3[2]; w3[3] = wc3[3];

    float s0[4], s1[4], s2[4];
    if (t0 == 0u) {
        conv_unpack_bf16x4(*reinterpret_cast<const uint2*>(state_row + ch), s0);
        conv_unpack_bf16x4(*reinterpret_cast<const uint2*>(state_row + conv_history_stride + ch), s1);
        conv_unpack_bf16x4(*reinterpret_cast<const uint2*>(state_row + static_cast<size_t>(2u) * conv_history_stride + ch), s2);
    } else {
        conv_unpack_bf16x4(*reinterpret_cast<const uint2*>(input + static_cast<size_t>(row0 - 3u) * input_row_stride + ch), s0);
        conv_unpack_bf16x4(*reinterpret_cast<const uint2*>(input + static_cast<size_t>(row0 - 2u) * input_row_stride + ch), s1);
        conv_unpack_bf16x4(*reinterpret_cast<const uint2*>(input + static_cast<size_t>(row0 - 1u) * input_row_stride + ch), s2);
    }

    for (uint32_t t = 0u; t < t_end; ++t) {
        const uint32_t row = row0 + t;
        float x[4];
        conv_unpack_bf16x4(*reinterpret_cast<const uint2*>(input + static_cast<size_t>(row) * input_row_stride + ch), x);
        float a[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float y = w0[j] * s0[j] + w1[j] * s1[j] + w2[j] * s2[j] + w3[j] * x[j];
            s0[j] = s1[j];
            s1[j] = s2[j];
            s2[j] = x[j];
            a[j] = detail::gdn_silu_f32(y);
        }
        const uint2 b_bits = conv_pack_bf16x4(a);
        if (is_q || is_k) {
            float f[4];
            conv_unpack_bf16x4(b_bits, f);
            const float partial = f[0] * f[0] + f[1] * f[1] + f[2] * f[2] + f[3] * f[3];
            const float sum = detail::gdn_l2_warp_reduce_sum(partial);
            if (is_q) {
                const float inv = rsqrtf(sum + q_eps);
                *reinterpret_cast<float4*>(q_out + static_cast<size_t>(row) * q_out_stride + ch) =
                    make_float4((f[0] * inv) * q_scale, (f[1] * inv) * q_scale,
                                (f[2] * inv) * q_scale, (f[3] * inv) * q_scale);
            } else {
                const float inv = rsqrtf(sum + k_eps);
                *reinterpret_cast<float4*>(k_out + static_cast<size_t>(row) * k_out_stride + (ch - qk_dim)) =
                    make_float4(f[0] * inv, f[1] * inv, f[2] * inv, f[3] * inv);
            }
        } else {
            *reinterpret_cast<uint2*>(v_out + static_cast<size_t>(row) * v_out_stride + (ch - (qk_dim << 1u))) = b_bits;
        }
    }

    if (t0 == 0u) {
        if (t_end < count) {
            const size_t end = static_cast<size_t>(req.row_begin) + count;
            conv_unpack_bf16x4(*reinterpret_cast<const uint2*>(input + (end - 3u) * input_row_stride + ch), s0);
            conv_unpack_bf16x4(*reinterpret_cast<const uint2*>(input + (end - 2u) * input_row_stride + ch), s1);
            conv_unpack_bf16x4(*reinterpret_cast<const uint2*>(input + (end - 1u) * input_row_stride + ch), s2);
        }
        *reinterpret_cast<uint2*>(state_row + ch) = conv_pack_bf16x4(s0);
        *reinterpret_cast<uint2*>(state_row + conv_history_stride + ch) = conv_pack_bf16x4(s1);
        *reinterpret_cast<uint2*>(state_row + static_cast<size_t>(2u) * conv_history_stride + ch) = conv_pack_bf16x4(s2);
    }
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gdn_conv1d_silu_qk_fused(
    const bf16* __restrict__ input,
    const bf16* __restrict__ conv_weight,
    bf16* __restrict__ conv_state,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    bf16* __restrict__ v_out,
    const ::shelf::runtime::DeviceRequestDescriptor* __restrict__ requests,
    uint32_t actual_rows,
    uint32_t input_row_stride,
    uint32_t q_out_stride,
    uint32_t k_out_stride,
    uint32_t v_out_stride,
    uint32_t conv_dim,
    uint32_t qk_dim,
    uint32_t state_index,
    uint32_t max_sequences,
    uint64_t conv_slot_stride,
    uint64_t conv_layer_stride,
    uint64_t conv_history_stride,
    uint32_t row_tile,
    float q_eps,
    float k_eps,
    float q_scale) {
    gdn_conv1d_silu_qk_fused_body(
        input, conv_weight, conv_state, q_out, k_out, v_out, requests,
        actual_rows, input_row_stride, q_out_stride, k_out_stride, v_out_stride,
        conv_dim, qk_dim, state_index, max_sequences, conv_slot_stride,
        conv_layer_stride, conv_history_stride, row_tile, q_eps, k_eps, q_scale);
}

#if defined(SHELF_GPU_MCU_HSACO)
extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_gdn_conv1d_silu_qk_fused(const GdnConv1dSiluQkFusedArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    gdn_conv1d_silu_qk_fused_body(
        reinterpret_cast<const bf16*>(a->input),
        reinterpret_cast<const bf16*>(a->conv_weight),
        reinterpret_cast<bf16*>(a->conv_state),
        a->q_out, a->k_out, reinterpret_cast<bf16*>(a->v_out),
        a->requests, a->actual_rows, a->input_row_stride,
        a->q_out_stride, a->k_out_stride, a->v_out_stride,
        a->conv_dim, a->qk_dim, a->state_index, a->max_sequences,
        a->conv_slot_stride, a->conv_layer_stride, a->conv_history_stride,
        a->actual_rows, a->q_eps, a->k_eps, a->q_scale);
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}
#endif

hipError_t launch_gdn_conv1d_silu_qk_fused(
    const GdnConv1dSiluQkFusedArgs& args,
    hipStream_t stream) {
    if (args.input == nullptr || args.conv_weight == nullptr || args.conv_state == nullptr ||
        args.q_out == nullptr || args.k_out == nullptr || args.v_out == nullptr ||
        args.requests == nullptr)
        return hipErrorInvalidValue;
    if (args.num_requests == 0u || args.actual_rows == 0u || args.conv_dim == 0u ||
        args.qk_dim == 0u || args.group_size != 128u || args.conv_history != 3u)
        return hipErrorInvalidValue;
    if ((args.conv_dim & 127u) != 0u || (args.qk_dim & 127u) != 0u || args.qk_dim > args.conv_dim / 2u)
        return hipErrorInvalidValue;
    if (args.input_row_stride < args.conv_dim || args.q_out_stride < args.qk_dim ||
        args.k_out_stride < args.qk_dim || args.v_out_stride < args.conv_dim - 2u * args.qk_dim)
        return hipErrorInvalidValue;
    if ((args.input_row_stride & 3u) != 0u || (args.q_out_stride & 3u) != 0u ||
        (args.k_out_stride & 3u) != 0u || (args.v_out_stride & 3u) != 0u ||
        (args.conv_history_stride & 3u) != 0u || (args.conv_layer_stride & 3u) != 0u ||
        (args.conv_slot_stride & 3u) != 0u)
        return hipErrorInvalidValue;
    if (((reinterpret_cast<uintptr_t>(args.input) | reinterpret_cast<uintptr_t>(args.conv_state) |
          reinterpret_cast<uintptr_t>(args.v_out)) & 7u) != 0u ||
        ((reinterpret_cast<uintptr_t>(args.conv_weight) | reinterpret_cast<uintptr_t>(args.q_out) |
          reinterpret_cast<uintptr_t>(args.k_out)) & 15u) != 0u)
        return hipErrorInvalidValue;

    const uint32_t row_tile = gdn_conv1d_row_tile();
    const uint32_t tiled_rows =
        args.max_request_rows != 0u ? args.max_request_rows : args.actual_rows;
    const uint32_t tiles = gdn_conv1d_tiles(row_tile, tiled_rows);
    const uint32_t total_heads = args.conv_dim >> 7u;
    const uint32_t blocks_x = (total_heads + 7u) >> 3u;
    dim3 grid(blocks_x, args.num_requests, tiles);
    shelf_gdn_conv1d_silu_qk_fused<<<grid, kConvThreads, 0, stream>>>(
        reinterpret_cast<const bf16*>(args.input),
        reinterpret_cast<const bf16*>(args.conv_weight),
        reinterpret_cast<bf16*>(args.conv_state),
        args.q_out, args.k_out, reinterpret_cast<bf16*>(args.v_out),
        args.requests, args.actual_rows,
        args.input_row_stride, args.q_out_stride, args.k_out_stride, args.v_out_stride,
        args.conv_dim, args.qk_dim, args.state_index, args.max_sequences,
        args.conv_slot_stride, args.conv_layer_stride, args.conv_history_stride,
        gdn_conv1d_resolved_row_tile(row_tile, args.actual_rows),
        args.q_eps, args.k_eps, args.q_scale);
    return hipGetLastError();
}

}  // namespace shelf::kernel
