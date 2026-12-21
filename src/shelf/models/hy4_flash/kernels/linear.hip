#include <shelf/models/hy4_flash/kernels/linear.h>
#include <shelf/models/hy4_flash/kernels/moe_graph_plan.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/decode.h>
#include <shelf/quantization/exl3/exl3_int8.h>

hipError_t shelf_hy4_wmma(const int8_t *, const float *, const uint32_t *, float *, int, int, int, int,
                          hipStream_t, int);

hipError_t shelf_hy4_wmma_experts(const int8_t *, const float *, const Hy4ExpertProjection *, const Hy4Route *,
                                  const Hy4ExpertBatch *, int, float *, bool, int, int, hipStream_t);
hipError_t shelf_hy4_wmma_decode(const int8_t *codes, const float *scales, const Hy4ExpertProjection *matrices,
                                 const Hy4Route *routes, const int *count, float *partial, int capacity,
                                 int k, int n, int projections, hipStream_t stream, const Hy4ExpertBatch *batches,
                                 const int *num_batches, bool prefill, bool nmajor = false);
namespace {
using namespace shelf::kernel::exl3_detail;
using namespace shelf::kernel::exl3_detail::mul24;

__global__ void rotate_input(const uint16_t *input, const uint16_t *suh, int8_t *codes, float *scales,
                             int width, int padded, const Hy4ExpertProjection *group = nullptr, int stride = 0,
                             const Hy4Route *routes = nullptr) {
    if (group)
        suh = group[(routes ? routes[blockIdx.y].expert : blockIdx.y) * stride].suh;
    const unsigned lane = threadIdx.x;
    const int base = blockIdx.x * 128 + lane * 4;
    float v[4];
    if (!group && base + 3 < width && (width & 3) == 0) {
        const uint2 raw = *reinterpret_cast<const uint2 *>(input + size_t(blockIdx.y) * width + base);
        const uint2 hs = *reinterpret_cast<const uint2 *>(suh + base);
        v[0] = bf16_bits_to_f32(uint16_t(raw.x & 0xffffu)) * f16_bits_to_f32(uint16_t(hs.x & 0xffffu));
        v[1] = bf16_bits_to_f32(uint16_t(raw.x >> 16)) * f16_bits_to_f32(uint16_t(hs.x >> 16));
        v[2] = bf16_bits_to_f32(uint16_t(raw.y & 0xffffu)) * f16_bits_to_f32(uint16_t(hs.y & 0xffffu));
        v[3] = bf16_bits_to_f32(uint16_t(raw.y >> 16)) * f16_bits_to_f32(uint16_t(hs.y >> 16));
    } else {
        for (int i = 0; i < 4; ++i)
            v[i] = base + i < width ? bf16_bits_to_f32(input[size_t(blockIdx.y) * width + base + i]) *
                                          f16_bits_to_f32(suh[base + i])
                                    : 0.0f;
    }
    fwht128(v[0], v[1], v[2], v[3], lane);
    float peak = 0;
    for (float &x : v) {
        x *= kInvSqrt128;
        peak = fmaxf(peak, fabsf(x));
    }
    for (int mask = 16; mask; mask /= 2)
        peak = fmaxf(peak, __shfl_xor(peak, mask, 32));
    const float scale = peak / 127.0f;
    if (lane == 0)
        scales[size_t(blockIdx.y) * (padded / 128) + blockIdx.x] = scale;
    uint32_t packed = 0;
    for (int i = 0; i < 4; ++i) {
        int8_t q = scale ? int8_t(rintf(v[i] / scale)) : 0;
        packed |= uint32_t(uint8_t(q)) << (8 * i);
    }
    *reinterpret_cast<uint32_t *>(codes + size_t(blockIdx.y) * padded + base) = packed;
}

template <int RowsPerBlock>
__global__ void rotate_output(const float *partial, const uint16_t *svh, uint16_t *output, int width,
                              int padded, const Hy4ExpertProjection *group = nullptr, int stride = 0,
                              float *logits = nullptr, const Hy4Route *routes = nullptr, int splits = 1,
                              const int *count = nullptr, int total_rows = 0) {
    const int row = int(blockIdx.y) * RowsPerBlock + (RowsPerBlock > 1 ? int(threadIdx.x >> 5) : 0);
    if (total_rows && row >= total_rows)
        return;
    if (count && row >= *count)
        return;
    const unsigned lane = RowsPerBlock > 1 ? (threadIdx.x & 31u) : threadIdx.x;
    const int stride_rows = total_rows ? total_rows : int(gridDim.y);
    if (group)
        svh = group[(routes ? routes[row].expert : row) * stride].svh;
    const int base = blockIdx.x * 128 + lane * 4;
    float4 acc = *reinterpret_cast<const float4 *>(partial + size_t(row) * padded + base);
    for (int s = 1; s < splits; ++s) {
        float4 add = *reinterpret_cast<const float4 *>(partial + (size_t(s) * stride_rows + row) * padded + base);
        acc.x += add.x;
        acc.y += add.y;
        acc.z += add.z;
        acc.w += add.w;
    }
    float v[4] = {acc.x, acc.y, acc.z, acc.w};
    fwht128(v[0], v[1], v[2], v[3], lane);
    if (base + 3 < width && (width & 3) == 0) {
        const uint2 hs = *reinterpret_cast<const uint2 *>(svh + base);
        float s0 = v[0] * kInvSqrt128 * f16_bits_to_f32(uint16_t(hs.x & 0xffffu));
        float s1 = v[1] * kInvSqrt128 * f16_bits_to_f32(uint16_t(hs.x >> 16));
        float s2 = v[2] * kInvSqrt128 * f16_bits_to_f32(uint16_t(hs.y & 0xffffu));
        float s3 = v[3] * kInvSqrt128 * f16_bits_to_f32(uint16_t(hs.y >> 16));
        size_t offset = size_t(row) * width + base;
        if (logits) {
            *reinterpret_cast<float4 *>(logits + offset) = float4{s0, s1, s2, s3};
        } else {
            uint2 packed;
            packed.x = uint32_t(f32_to_bf16_rne_device(s0)) | (uint32_t(f32_to_bf16_rne_device(s1)) << 16);
            packed.y = uint32_t(f32_to_bf16_rne_device(s2)) | (uint32_t(f32_to_bf16_rne_device(s3)) << 16);
            *reinterpret_cast<uint2 *>(output + offset) = packed;
        }
    } else {
        for (int i = 0; i < 4 && base + i < width; ++i) {
            float value = v[i] * kInvSqrt128 * f16_bits_to_f32(svh[base + i]);
            size_t offset = size_t(row) * width + base + i;
            if (logits)
                logits[offset] = value;
            else
                output[offset] = f32_to_bf16_rne_device(value);
        }
    }
}
__global__ void gather_rotate_pair(const uint16_t *input, const Hy4Route *routes, const int *d_count,
                                   const Hy4ExpertProjection *group, int stride, int8_t *codes, float *scales,
                                   int8_t *codes1, float *scales1, int width, int padded) {
    if (int(blockIdx.y) >= *d_count)
        return;
    const int src = routes[blockIdx.y].row;
    const int expert = routes[blockIdx.y].expert;
    const uint16_t *suh0 = group[size_t(expert) * stride].suh;
    const uint16_t *suh1 = group[size_t(expert) * stride + 1].suh;
    const unsigned lane = threadIdx.x;
    const int base = blockIdx.x * 128 + lane * 4;
    float v0[4], v1[4];
    if (base + 3 < width && (width & 3) == 0) {
        const uint2 raw = *reinterpret_cast<const uint2 *>(input + size_t(src) * width + base);
        const uint2 h0 = *reinterpret_cast<const uint2 *>(suh0 + base);
        const uint2 h1 = *reinterpret_cast<const uint2 *>(suh1 + base);
        const float x0 = bf16_bits_to_f32(uint16_t(raw.x & 0xffffu));
        const float x1 = bf16_bits_to_f32(uint16_t(raw.x >> 16));
        const float x2 = bf16_bits_to_f32(uint16_t(raw.y & 0xffffu));
        const float x3 = bf16_bits_to_f32(uint16_t(raw.y >> 16));
        v0[0] = x0 * f16_bits_to_f32(uint16_t(h0.x & 0xffffu));
        v0[1] = x1 * f16_bits_to_f32(uint16_t(h0.x >> 16));
        v0[2] = x2 * f16_bits_to_f32(uint16_t(h0.y & 0xffffu));
        v0[3] = x3 * f16_bits_to_f32(uint16_t(h0.y >> 16));
        v1[0] = x0 * f16_bits_to_f32(uint16_t(h1.x & 0xffffu));
        v1[1] = x1 * f16_bits_to_f32(uint16_t(h1.x >> 16));
        v1[2] = x2 * f16_bits_to_f32(uint16_t(h1.y & 0xffffu));
        v1[3] = x3 * f16_bits_to_f32(uint16_t(h1.y >> 16));
    } else {
        for (int i = 0; i < 4; ++i) {
            float value = base + i < width ? bf16_bits_to_f32(input[size_t(src) * width + base + i]) : 0.0f;
            v0[i] = value * f16_bits_to_f32(suh0[base + i]);
            v1[i] = value * f16_bits_to_f32(suh1[base + i]);
        }
    }
    fwht128(v0[0], v0[1], v0[2], v0[3], lane);
    fwht128(v1[0], v1[1], v1[2], v1[3], lane);
    float peak0 = 0, peak1 = 0;
    for (int i = 0; i < 4; ++i) {
        v0[i] *= kInvSqrt128;
        v1[i] *= kInvSqrt128;
        peak0 = fmaxf(peak0, fabsf(v0[i]));
        peak1 = fmaxf(peak1, fabsf(v1[i]));
    }
    for (int mask = 16; mask; mask /= 2) {
        peak0 = fmaxf(peak0, __shfl_xor(peak0, mask, 32));
        peak1 = fmaxf(peak1, __shfl_xor(peak1, mask, 32));
    }
    const float scale0 = peak0 / 127.0f;
    const float scale1 = peak1 / 127.0f;
    if (!lane) {
        scales[size_t(blockIdx.y) * (padded / 128) + blockIdx.x] = scale0;
        scales1[size_t(blockIdx.y) * (padded / 128) + blockIdx.x] = scale1;
    }
    uint32_t packed0 = 0, packed1 = 0;
    for (int i = 0; i < 4; ++i) {
        int8_t q0 = scale0 ? int8_t(rintf(v0[i] / scale0)) : 0;
        int8_t q1 = scale1 ? int8_t(rintf(v1[i] / scale1)) : 0;
        packed0 |= uint32_t(uint8_t(q0)) << (8 * i);
        packed1 |= uint32_t(uint8_t(q1)) << (8 * i);
    }
    *reinterpret_cast<uint32_t *>(codes + size_t(blockIdx.y) * padded + base) = packed0;
    *reinterpret_cast<uint32_t *>(codes1 + size_t(blockIdx.y) * padded + base) = packed1;
}

__global__ void rotate_output_swiglu_quant(const float *partial0, const float *partial1,
                                           const Hy4ExpertProjection *matrices, int stride, int8_t *codes,
                                           float *scales, int padded, const Hy4Route *routes, const int *d_count) {
    if (int(blockIdx.y) >= *d_count)
        return;
    const auto &mat = matrices[size_t(routes[blockIdx.y].expert) * stride];
    const uint16_t *svh0 = mat.svh, *svh1 = (&mat)[1].svh, *suh2 = (&mat)[2].suh;
    const int base = blockIdx.x * 128 + threadIdx.x * 4;
    size_t row_off = size_t(blockIdx.y) * padded + base;
    float4 p0 = *reinterpret_cast<const float4 *>(partial0 + row_off);
    float4 p1 = *reinterpret_cast<const float4 *>(partial1 + row_off);
    float v0[4] = {p0.x, p0.y, p0.z, p0.w};
    float v1[4] = {p1.x, p1.y, p1.z, p1.w};
    fwht128(v0[0], v0[1], v0[2], v0[3], threadIdx.x);
    fwht128(v1[0], v1[1], v1[2], v1[3], threadIdx.x);
    const uint2 h_sv0 = *reinterpret_cast<const uint2 *>(svh0 + base);
    const uint2 h_sv1 = *reinterpret_cast<const uint2 *>(svh1 + base);
    const uint2 h_su2 = *reinterpret_cast<const uint2 *>(suh2 + base);
    const float s0[4] = {f16_bits_to_f32(uint16_t(h_sv0.x & 0xffffu)), f16_bits_to_f32(uint16_t(h_sv0.x >> 16)),
                         f16_bits_to_f32(uint16_t(h_sv0.y & 0xffffu)), f16_bits_to_f32(uint16_t(h_sv0.y >> 16))};
    const float s1[4] = {f16_bits_to_f32(uint16_t(h_sv1.x & 0xffffu)), f16_bits_to_f32(uint16_t(h_sv1.x >> 16)),
                         f16_bits_to_f32(uint16_t(h_sv1.y & 0xffffu)), f16_bits_to_f32(uint16_t(h_sv1.y >> 16))};
    const float u2[4] = {f16_bits_to_f32(uint16_t(h_su2.x & 0xffffu)), f16_bits_to_f32(uint16_t(h_su2.x >> 16)),
                         f16_bits_to_f32(uint16_t(h_su2.y & 0xffffu)), f16_bits_to_f32(uint16_t(h_su2.y >> 16))};
    float v[4];
    for (int i = 0; i < 4; ++i) {
        float g = round_bf16(v0[i] * kInvSqrt128 * s0[i]);
        float u = round_bf16(v1[i] * kInvSqrt128 * s1[i]);
        g = fminf(g, 10.f);
        u = fminf(10.f, fmaxf(-10.f, u));
        uint16_t bits = f32_to_bf16_rne_device(round_bf16(g / (1.f + expf(-g))) * u);
        v[i] = bf16_bits_to_f32(bits) * u2[i];
    }
    fwht128(v[0], v[1], v[2], v[3], threadIdx.x);
    float peak = 0;
    for (float &x : v) {
        x *= kInvSqrt128;
        peak = fmaxf(peak, fabsf(x));
    }
    for (int mask = 16; mask; mask /= 2)
        peak = fmaxf(peak, __shfl_xor(peak, mask, 32));
    const float scale = peak / 127.0f;
    if (!threadIdx.x)
        scales[size_t(blockIdx.y) * (padded / 128) + blockIdx.x] = scale;
    uint32_t packed = 0;
    for (int i = 0; i < 4; ++i) {
        int8_t q = scale ? int8_t(rintf(v[i] / scale)) : 0;
        packed |= uint32_t(uint8_t(q)) << (8 * i);
    }
    *reinterpret_cast<uint32_t *>(codes + row_off) = packed;
}
}

hipError_t shelf_hy4_linear_workspace(const uint16_t *input, const uint16_t *suh, const uint16_t *svh,
                                       const uint32_t *trellis, int8_t *codes, float *scales, float *partial,
                                       uint16_t *output, int rows, int input_width, int output_width,
                                       int padded_input, int padded_output, int bits, hipStream_t stream,
                                       int splits, int8_t *expanded, float *f32_output) {
    if (!input || !suh || !svh || !trellis || !codes || !scales || !partial || (!output && !f32_output) || rows < 1 ||
        rows > 65535 || input_width < 1 || output_width < 1 || padded_input < input_width ||
        padded_output < output_width || padded_input % 128 || padded_output % 128 ||
        (bits != 3 && bits != 4 && bits != 5 && bits != 6))
        return hipErrorInvalidValue;
    if (splits < 1 || splits > padded_input / 128)
        return hipErrorInvalidValue;
    auto status = hipSuccess;
    const bool use_fused = rows <= 16 &&
                           ((splits == 1 && output_width == padded_output) ||
                            (rows <= 6 && (rows == 1 || padded_input <= 3072) &&
                             size_t(rows) * ((padded_input / 128 + splits - 1) / splits) * 132 <= 48u * 1024u));
    if (use_fused) {
        const bool out_fused = !f32_output && splits == 1 && output_width == padded_output;
        status = shelf_hy4_linear_fused_gemm(input, suh, out_fused ? svh : nullptr, trellis, partial,
                                             out_fused ? output : nullptr, rows, input_width, output_width,
                                             padded_input, padded_output, bits, splits, stream);
        if (status != hipSuccess)
            return status;
        if (out_fused)
            return hipSuccess;
    } else {
        rotate_input<<<dim3(padded_input / 128, rows), 32, 0, stream>>>(input, suh, codes, scales, input_width,
                                                                        padded_input);
        status = hipGetLastError();
        if (status != hipSuccess)
            return status;
        if (expanded && (padded_input / 128) % splits == 0) {
            status = shelf::kernel::launch_exl3_mul24_recon_wmma(reinterpret_cast<const uint16_t *>(trellis),
                                                                 bits, expanded, padded_output, padded_input, stream, true);
            if (status == hipSuccess) {
                if (((reinterpret_cast<uintptr_t>(codes) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(expanded) & 7u) == 0u) &&
                    ((padded_input & 15u) == 0u) && ((padded_output % 128) == 0))
                    return shelf_hy4_prefill_wmma_fused(codes, scales, padded_input, padded_input / 32,
                                                        expanded, svh, f32_output ? nullptr : output, f32_output,
                                                        rows, output_width, padded_output, padded_input, stream, splits);
                status = shelf_hy4_prefill_wmma(codes, scales, padded_input, padded_input / 32,
                                                expanded, partial, rows, padded_output,
                                                padded_input, stream, splits);
            }
        } else {
            status = shelf_hy4_wmma(codes, scales, trellis, partial, rows, padded_input, padded_output, bits, stream, splits);
        }
        if (status != hipSuccess)
            return status;
    }
    if (rows >= 4)
        rotate_output<4><<<dim3(padded_output / 128, (rows + 3) / 4), 128, 0, stream>>>(
            partial, svh, f32_output ? nullptr : output, output_width, padded_output, nullptr, 0, f32_output, nullptr,
            splits, nullptr, rows);
    else
        rotate_output<1><<<dim3(padded_output / 128, rows), 32, 0, stream>>>(
            partial, svh, f32_output ? nullptr : output, output_width, padded_output, nullptr, 0, f32_output, nullptr,
            splits, nullptr, rows);
    return hipGetLastError();
}

extern "C" hipError_t shelf_hy4_linear(const uint16_t *input, const uint16_t *suh, const uint16_t *svh,
                                       const uint32_t *trellis, int8_t *codes, float *scales, float *partial,
                                       uint16_t *output, int rows, int input_width, int output_width,
                                       int padded_input, int padded_output, int bits, hipStream_t stream,
                                       int splits) {
    return shelf_hy4_linear_workspace(input, suh, svh, trellis, codes, scales, partial, output, rows, input_width,
                                      output_width, padded_input, padded_output, bits, stream, splits, nullptr);
}

extern "C" hipError_t shelf_hy4_expert_linear(const uint16_t *x, const Hy4ExpertProjection *matrices,
                                              int stride, int8_t *codes, float *scales, float *partial,
                                              uint16_t *y, int rows, const Hy4Route *routes,
                                              const Hy4ExpertBatch *batches, int num_batches, int mixed, int k,
                                              int n, hipStream_t stream) {
    if (!x || !matrices || !codes || !scales || !partial || !y || rows < 1 || rows > 65535 || stride < 1)
        return hipErrorInvalidValue;
    if (!routes || !batches || num_batches < 1 || num_batches > rows || stride != 3)
        return hipErrorInvalidValue;
    if (k < 1 || k % 128 || n < 1 || n % 64)
        return hipErrorInvalidValue;
    rotate_input<<<dim3(k / 128, rows), 32, 0, stream>>>(x, nullptr, codes, scales, k, k, matrices, stride, routes);
    auto status = hipGetLastError();
    if (status != hipSuccess)
        return status;
    status = shelf_hy4_wmma_experts(codes, scales, matrices, routes, batches, num_batches, partial, mixed, k, n, stream);
    if (status != hipSuccess)
        return status;
    status = hipGetLastError();
    if (status != hipSuccess)
        return status;
    if (rows >= 4)
        rotate_output<4><<<dim3(n / 128, (rows + 3) / 4), 128, 0, stream>>>(
            partial, nullptr, y, n, n, matrices, stride, nullptr, routes, 1, nullptr, rows);
    else
        rotate_output<1><<<dim3(n / 128, rows), 32, 0, stream>>>(
            partial, nullptr, y, n, n, matrices, stride, nullptr, routes, 1, nullptr, rows);
    return hipGetLastError();
}

__global__ void rotate_output_argmax_tiles(const float *partial, const uint16_t *svh, float *tile_vals,
                                           int *tile_ids, int vocab_width, int vocab_offset, int num_tiles) {
    const int base = blockIdx.x * 128 + threadIdx.x * 4;
    float4 acc = *reinterpret_cast<const float4 *>(partial + size_t(blockIdx.y) * vocab_width + base);
    float v[4] = {acc.x, acc.y, acc.z, acc.w};
    fwht128(v[0], v[1], v[2], v[3], threadIdx.x);
    const uint2 hs = *reinterpret_cast<const uint2 *>(svh + base);
    const float s[4] = {
        v[0] * kInvSqrt128 * f16_bits_to_f32(uint16_t(hs.x & 0xffffu)),
        v[1] * kInvSqrt128 * f16_bits_to_f32(uint16_t(hs.x >> 16)),
        v[2] * kInvSqrt128 * f16_bits_to_f32(uint16_t(hs.y & 0xffffu)),
        v[3] * kInvSqrt128 * f16_bits_to_f32(uint16_t(hs.y >> 16)),
    };
    float best = -INFINITY;
    int id = -1;
    for (int i = 0; i < 4; ++i) {
        if (s[i] > best) {
            best = s[i];
            id = vocab_offset + base + i;
        }
    }
    for (int mask = 16; mask; mask >>= 1) {
        float ov = __shfl_xor(best, mask, 32);
        int oi = __shfl_xor(id, mask, 32);
        if (ov > best || (ov == best && oi < id)) {
            best = ov;
            id = oi;
        }
    }
    if (!threadIdx.x) {
        const size_t idx = size_t(blockIdx.y) * num_tiles + blockIdx.x;
        tile_vals[idx] = best;
        tile_ids[idx] = id;
    }
}

__global__ void argmax_tiles_reduce(const float *tile_vals, const int *tile_ids, int *tokens, int num_tiles,
                                    float *best_vals, int *best_ids) {
    __shared__ float vals[256];
    __shared__ int ids[256];
    const int tid = threadIdx.x, row = blockIdx.x;
    const size_t base = size_t(row) * num_tiles;
    float best = -INFINITY;
    int id = -1;
    for (int t = tid; t < num_tiles; t += 256) {
        float v = tile_vals[base + t];
        int i = tile_ids[base + t];
        if (v > best || (v == best && i < id)) {
            best = v;
            id = i;
        }
    }
    vals[tid] = best;
    ids[tid] = id;
    __syncthreads();
    for (int d = 128; d; d >>= 1) {
        if (tid < d && (vals[tid + d] > vals[tid] || (vals[tid + d] == vals[tid] && ids[tid + d] < ids[tid]))) {
            vals[tid] = vals[tid + d];
            ids[tid] = ids[tid + d];
        }
        __syncthreads();
    }
    if (!tid) {
        if (best_vals && best_ids) {
            best_vals[row] = vals[0];
            best_ids[row] = ids[0];
        } else {
            tokens[row] = ids[0];
        }
    }
}

hipError_t shelf_hy4_head(const uint16_t *x, const uint16_t *suh, const uint16_t *svh, const uint32_t *trellis,
                          int8_t *codes, float *scales, float *partial, float *logits, int rows, hipStream_t stream,
                          int vocab_width) {
    if (!x || !suh || !svh || !trellis || !codes || !scales || !partial || !logits || rows < 1 || rows > 192 ||
        vocab_width < 128 || vocab_width % 128)
        return hipErrorInvalidValue;
    rotate_input<<<dim3(24, rows), 32, 0, stream>>>(x, suh, codes, scales, 3072, 3072);
    auto status = hipGetLastError();
    if (status != hipSuccess)
        return status;
    status = shelf_hy4_wmma(codes, scales, trellis, partial, rows, 3072, vocab_width, 6, stream, 1);
    if (status != hipSuccess)
        return status;
    if (rows >= 4)
        rotate_output<4><<<dim3(vocab_width / 128, (rows + 3) / 4), 128, 0, stream>>>(
            partial, svh, nullptr, vocab_width, vocab_width, nullptr, 0, logits, nullptr, 1, nullptr, rows);
    else
        rotate_output<1><<<dim3(vocab_width / 128, rows), 32, 0, stream>>>(
            partial, svh, nullptr, vocab_width, vocab_width, nullptr, 0, logits, nullptr, 1, nullptr, rows);
    return hipGetLastError();
}

hipError_t shelf_hy4_head_argmax(const uint16_t *x, const uint16_t *suh, const uint16_t *svh,
                                 const uint32_t *trellis, int8_t *codes, float *scales, float *partial,
                                 float *tile_vals, int *tile_ids, int *tokens, int rows, hipStream_t stream,
                                 int vocab_width, int vocab_offset, float *best_vals, int *best_ids) {
    if (!x || !suh || !svh || !trellis || !codes || !scales || !partial || !tile_vals || !tile_ids ||
        (!tokens && (!best_vals || !best_ids)) || rows < 1 || rows > 192 || vocab_width < 128 || vocab_width % 128)
        return hipErrorInvalidValue;
    const int num_tiles = vocab_width / 128;
    rotate_input<<<dim3(24, rows), 32, 0, stream>>>(x, suh, codes, scales, 3072, 3072);
    auto status = hipGetLastError();
    if (status != hipSuccess)
        return status;
    status = shelf_hy4_wmma(codes, scales, trellis, partial, rows, 3072, vocab_width, 6, stream, 1);
    if (status != hipSuccess)
        return status;
    rotate_output_argmax_tiles<<<dim3(num_tiles, rows), 32, 0, stream>>>(
        partial, svh, tile_vals, tile_ids, vocab_width, vocab_offset, num_tiles);
    status = hipGetLastError();
    if (status != hipSuccess)
        return status;
    argmax_tiles_reduce<<<rows, 256, 0, stream>>>(tile_vals, tile_ids, tokens, num_tiles, best_vals, best_ids);
    return hipGetLastError();
}

namespace {
__global__ void logits_argmax_tiles(const float *logits, float *tile_vals, int *tile_ids, int vocab_width,
                                    int vocab_offset, int num_tiles) {
    const int base = blockIdx.x * 128 + threadIdx.x * 4;
    const float4 v = *reinterpret_cast<const float4 *>(logits + size_t(blockIdx.y) * vocab_width + base);
    const float s[4] = {v.x, v.y, v.z, v.w};
    float best = -INFINITY;
    int id = -1;
    for (int i = 0; i < 4; ++i) {
        if (s[i] > best) {
            best = s[i];
            id = vocab_offset + base + i;
        }
    }
    for (int mask = 16; mask; mask >>= 1) {
        float ov = __shfl_xor(best, mask, 32);
        int oi = __shfl_xor(id, mask, 32);
        if (ov > best || (ov == best && oi < id)) {
            best = ov;
            id = oi;
        }
    }
    if (!threadIdx.x) {
        const size_t idx = size_t(blockIdx.y) * num_tiles + blockIdx.x;
        tile_vals[idx] = best;
        tile_ids[idx] = id;
    }
}

__global__ void trellis_to_nmajor_kernel(const uint4 *src_kmajor, uint4 *dst_nmajor, int k_tiles, int n_tiles,
                                         int vecs_per_tile) {
    const int nt = blockIdx.x;
    const int kt = blockIdx.y;
    const size_t src_base = (size_t(kt) * n_tiles + nt) * vecs_per_tile;
    const size_t dst_base = (size_t(nt) * k_tiles + kt) * vecs_per_tile;
    for (int i = threadIdx.x; i < vecs_per_tile; i += blockDim.x)
        dst_nmajor[dst_base + i] = src_kmajor[src_base + i];
}
}

hipError_t shelf_hy4_rotate_input(const uint16_t *x, const uint16_t *suh, int8_t *codes, float *scales,
                                  int rows, int width, hipStream_t stream) {
    if (!x || !suh || !codes || !scales || (reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(suh)) % 8 ||
        reinterpret_cast<uintptr_t>(codes) % 4 || rows < 1 || rows > 192 || width < 128 || width % 128)
        return hipErrorInvalidValue;
    rotate_input<<<dim3(width / 128, rows), 32, 0, stream>>>(x, suh, codes, scales, width, width);
    return hipGetLastError();
}

hipError_t shelf_hy4_logits_argmax(const float *logits, float *tile_vals, int *tile_ids, int *tokens, int rows,
                                   hipStream_t stream, int vocab_width, int vocab_offset, float *best_vals,
                                   int *best_ids) {
    if (!logits || reinterpret_cast<uintptr_t>(logits) % alignof(float4) || !tile_vals || !tile_ids ||
        (bool(best_vals) != bool(best_ids)) || (!tokens && !best_ids) || rows < 1 || rows > 192 ||
        vocab_width < 128 || vocab_width % 128 || vocab_offset < 0 || vocab_offset > INT_MAX - (vocab_width - 1))
        return hipErrorInvalidValue;
    const int num_tiles = vocab_width / 128;
    logits_argmax_tiles<<<dim3(num_tiles, rows), 32, 0, stream>>>(
        logits, tile_vals, tile_ids, vocab_width, vocab_offset, num_tiles);
    auto status = hipGetLastError();
    if (status != hipSuccess)
        return status;
    argmax_tiles_reduce<<<rows, 256, 0, stream>>>(tile_vals, tile_ids, tokens, num_tiles, best_vals, best_ids);
    return hipGetLastError();
}

hipError_t shelf_hy4_trellis_to_nmajor(const uint32_t *src_kmajor, uint32_t *dst_nmajor, int k_tiles,
                                       int n_tiles, int words_per_tile, hipStream_t stream) {
    if (!src_kmajor || !dst_nmajor || (reinterpret_cast<uintptr_t>(src_kmajor) |
        reinterpret_cast<uintptr_t>(dst_nmajor)) % alignof(uint4) || k_tiles < 1 || n_tiles < 1 ||
        words_per_tile < 4 || words_per_tile % 4)
        return hipErrorInvalidValue;
    trellis_to_nmajor_kernel<<<dim3(n_tiles, k_tiles), 32, 0, stream>>>(
        reinterpret_cast<const uint4 *>(src_kmajor), reinterpret_cast<uint4 *>(dst_nmajor),
        k_tiles, n_tiles, words_per_tile / 4);
    return hipGetLastError();
}

namespace {
template<bool Decode>
__global__ void combine_cpu(const uint16_t *values, const Hy4Route *routes, const uint16_t *cold,
                            const int *offsets, const int *inverse, const int32_t *ids, const int *owners,
                            uint16_t *output) {
    const int row = blockIdx.y, col = blockIdx.x * 256 + threadIdx.x;
    int hot = Decode ? offsets[row] : 0;
    float sum = 0;
    for (int i = row * 16; i < (row + 1) * 16; ++i) {
        int j = -1;
        if constexpr (Decode) {
            if (owners[ids[i]] == 0) {
                j = inverse ? inverse[hot] : hot;
                ++hot;
            }
        } else {
            j = inverse[i];
        }
        const float term = j < 0 ? bf16_bits_to_f32(cold[i * 1536 + col])
                                 : round_bf16(routes[j].weight * bf16_bits_to_f32(values[j * 1536 + col]));
        sum = round_bf16(sum + term);
    }
    output[row * 1536 + col] = f32_to_bf16_rne_device(sum);
}
}
hipError_t shelf_hy4_combine_cpu(const uint16_t *values, const Hy4Route *routes, const uint16_t *cold,
                                 const int *offsets, const int *inverse, const int32_t *ids, const int *owners,
                                 uint16_t *output, int rows, hipStream_t stream) {
    if (!values || !routes || !cold || !output || rows < 1 || (offsets ? (!ids || !owners) : !inverse))
        return hipErrorInvalidValue;
    if (offsets)
        combine_cpu<true><<<dim3(6, rows), 256, 0, stream>>>(values, routes, cold, offsets, inverse, ids, owners, output);
    else
        combine_cpu<false><<<dim3(6, rows), 256, 0, stream>>>(values, routes, cold, nullptr, inverse, nullptr, nullptr, output);
    return hipGetLastError();
}

hipError_t shelf_hy4_expert_decode(const uint16_t *latent, const Hy4ExpertProjection *matrices,
                                   const Hy4Route *routes, const int *count, int capacity, int intermediate,
                                   int8_t *codes, float *scales, float *partial, uint16_t *output,
                                   hipStream_t stream, const Hy4ExpertBatch *batches, const int *num_batches,
                                   bool prefill, bool nmajor) {
    if (!latent || !matrices || !routes || !count || !codes || !scales || !partial || !output ||
        (prefill && !batches) || bool(batches) != bool(num_batches) ||
        capacity < 1 || capacity > 16 * (prefill ? shelf::hy4::expert_tile_rows : shelf::hy4::Hy4GroupedPlan::max_rows) ||
        (intermediate != 768 && intermediate != 1536))
        return hipErrorInvalidValue;
    constexpr int width = 1536;
    auto codes1 = codes + capacity * width;
    auto scales1 = scales + capacity * (width / 128);
    auto partial1 = partial + capacity * intermediate;
    gather_rotate_pair<<<dim3(width / 128, capacity), 32, 0, stream>>>(
        latent, routes, count, matrices, 3, codes, scales, codes1, scales1, width, width);
    auto status = hipGetLastError();
    if (status != hipSuccess)
        return status;
    status = shelf_hy4_wmma_decode(codes, scales, matrices, routes, count, partial, capacity,
                                   width, intermediate, 2, stream, batches, num_batches, prefill, nmajor);
    if (status != hipSuccess)
        return status;
    rotate_output_swiglu_quant<<<dim3(intermediate / 128, capacity), 32, 0, stream>>>(
        partial, partial1, matrices, 3, codes, scales, intermediate, routes, count);
    status = hipGetLastError();
    if (status != hipSuccess)
        return status;
    status = shelf_hy4_wmma_decode(codes, scales, matrices + 2, routes, count, partial, capacity,
                                   intermediate, width, 1, stream, batches, num_batches, prefill, nmajor);
    if (status != hipSuccess)
        return status;
    if (capacity >= 4)
        rotate_output<4><<<dim3(width / 128, (capacity + 3) / 4), 128, 0, stream>>>(
            partial, nullptr, output, width, width, matrices + 2, 3, nullptr, routes, 1, count, capacity);
    else
        rotate_output<1><<<dim3(width / 128, capacity), 32, 0, stream>>>(
            partial, nullptr, output, width, width, matrices + 2, 3, nullptr, routes, 1, count, capacity);
    return hipGetLastError();
}

hipError_t shelf_hy4_expert_decode(const uint16_t *latent, const Hy4ExpertProjection *matrices,
                                   const Hy4Route *routes, const int *count, int capacity, int intermediate,
                                   int8_t *codes, float *scales, float *partial, uint16_t *output,
                                   hipStream_t stream, const Hy4ExpertBatch *batches, const int *num_batches) {
    return shelf_hy4_expert_decode(latent, matrices, routes, count, capacity, intermediate, codes,
                                        scales, partial, output, stream, batches, num_batches, false);
}
