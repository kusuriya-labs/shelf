#include <shelf/kernels/fused/exl3/group_body.h>
#include <shelf/models/hy4_flash/kernels/linear.h>
#include <shelf/models/hy4_flash/kernels/moe_graph_plan.h>

namespace {
template <int Bits, int Tiles, bool Pipe = false, bool ShufflePrev = false>
__global__ __launch_bounds__(128) void batch(const int8_t *codes, const float *scales, const uint32_t *weight, float *partial,
                      int rows, int k, int n, int blocks) {
    shelf::kernel::exl3_detail::mul24::group_body<Bits, Tiles, Pipe, 4, false, true, ShufflePrev>(
        codes, scales, k, k / 128, weight, partial, rows, nullptr, n, k, (k / 128 + gridDim.z - 1) / gridDim.z,
        blocks, blockIdx.x, blockIdx.z);
}
template <int Bits>
void launch(const int8_t *codes, const float *scales, const uint32_t *weight, float *partial, int rows, int k,
            int n, hipStream_t stream, int splits) {
    if (Bits == 6 && rows > 48 && rows <= 192) {
        int blocks = (rows + 47) / 48;
        batch<Bits, 3, false, false><<<dim3(blocks * (n / 64), 1, splits), 128, 0, stream>>>(
            codes, scales, weight, partial, rows, k, n, blocks);
    } else if (rows >= 32) {
        int blocks = (rows + 31) / 32;
        batch<Bits, 2, false, Bits == 4><<<dim3(blocks * (n / 64), 1, splits), 128, 0, stream>>>(
            codes, scales, weight, partial, rows, k, n, blocks);
    } else {
        int blocks = (rows + 15) / 16;
        batch<Bits, 1, false, Bits == 4><<<dim3(blocks * (n / 64), 1, splits), 128, 0, stream>>>(
            codes, scales, weight, partial, rows, k, n, blocks);
    }
}
}
namespace {
template <int Bits>
__global__ void __launch_bounds__(128u) gemm_fused_4w(
    const uint16_t *input, const uint16_t *suh, const uint32_t *trellis, float *partial,
    int rows, int input_width, int padded_input, int padded_output, int splits) {
    using namespace shelf::kernel::exl3_detail;
    using namespace shelf::kernel::exl3_detail::mul24;
    extern __shared__ uint8_t shared[];
    auto codes = reinterpret_cast<int8_t *>(shared);
    const uint32_t groups = padded_input / 128u;
    const uint32_t gps = (groups + splits - 1u) / splits;
    const uint32_t code_stride = gps * 128u;
    auto scales = reinterpret_cast<float *>(shared + size_t(rows) * code_stride);
    const uint32_t lane = threadIdx.x & 31u, wave = threadIdx.x >> 5u;
    const uint32_t tiles = padded_output / 64u;
    const uint32_t tile = blockIdx.x % tiles, split = blockIdx.x / tiles;
    const uint32_t g0 = split * gps, g1 = groups < g0 + gps ? groups : g0 + gps;
    const uint32_t active_groups = g1 > g0 ? g1 - g0 : 0u;
    for (uint32_t part = wave; part < uint32_t(rows) * active_groups; part += 4u) {
        const int m = int(part / active_groups);
        const uint32_t g = g0 + part % active_groups;
        const uint32_t local_group = g - g0;
        float v[4];
        const int base = int(g * 128u) + int(lane * 4u);
        if (base + 3 < input_width && (input_width & 3) == 0) {
            const uint2 raw = *reinterpret_cast<const uint2 *>(input + size_t(m) * input_width + base);
            const uint2 hs = *reinterpret_cast<const uint2 *>(suh + base);
            v[0] = bf16_bits_to_f32(uint16_t(raw.x & 0xffffu)) * f16_bits_to_f32(uint16_t(hs.x & 0xffffu));
            v[1] = bf16_bits_to_f32(uint16_t(raw.x >> 16)) * f16_bits_to_f32(uint16_t(hs.x >> 16));
            v[2] = bf16_bits_to_f32(uint16_t(raw.y & 0xffffu)) * f16_bits_to_f32(uint16_t(hs.y & 0xffffu));
            v[3] = bf16_bits_to_f32(uint16_t(raw.y >> 16)) * f16_bits_to_f32(uint16_t(hs.y >> 16));
        } else {
            for (int i = 0; i < 4; ++i)
                v[i] = base + i < input_width ? bf16_bits_to_f32(input[size_t(m) * input_width + base + i]) *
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
        uint32_t packed = 0;
        for (int i = 0; i < 4; ++i) {
            int8_t q = scale ? int8_t(rintf(v[i] / scale)) : 0;
            packed |= uint32_t(uint8_t(q)) << (8 * i);
        }
        *reinterpret_cast<uint32_t *>(codes + size_t(m) * code_stride + local_group * 128u + lane * 4u) = packed;
        if (!lane)
            scales[size_t(m) * gps + local_group] = scale;
    }
    __syncthreads();
    trellis += size_t(g0) * 128u * padded_output * Bits / 32u;
    float *yprime = partial + size_t(split) * rows * padded_output;
    shelf::kernel::exl3_detail::mul24::group_body<Bits, 1, false, 4, false, true, Bits == 4>(
        codes, scales, code_stride, gps, trellis, yprime, rows, nullptr, padded_output, code_stride, active_groups, 1u,
        tile, 0u);
}

template <int Bits, bool OutFused, bool Pair = false, int CompactRows = 0>
__global__ void __launch_bounds__(256u) gemm_fused(
    const uint16_t *input, const uint16_t *suh, const uint16_t *svh, uint16_t *output, const uint32_t *trellis,
    float *partial, int rows, int input_width, int output_width, int padded_input, int padded_output, int row_chunk,
    int splits, const uint16_t *up_suh = nullptr, const uint32_t *up_trellis = nullptr) {
    if constexpr (CompactRows > 0) {
        rows = row_chunk = CompactRows;
        input_width = padded_input = 3072;
        output_width = padded_output = 1536;
        splits = 8;
    }
    if constexpr (Pair) {
        if (blockIdx.z) {
            suh = up_suh;
            trellis = up_trellis;
            partial += size_t(rows) * padded_output * splits;
        }
    }
    using namespace shelf::kernel::exl3_detail;
    using namespace shelf::kernel::exl3_detail::mul24;
    extern __shared__ uint8_t shared[];
    auto codes = reinterpret_cast<int8_t *>(shared);
    const uint32_t groups = padded_input / 128u;
    const uint32_t gps = (groups + splits - 1u) / splits;
    const uint32_t local_groups = CompactRows > 0 ? gps : groups;
    const uint32_t code_stride = local_groups * 128;
    auto scales = reinterpret_cast<float *>(shared + size_t(row_chunk) * code_stride);
    const uint32_t lane = threadIdx.x & 31u, wave = threadIdx.x >> 5u;
    constexpr uint32_t waves = 8u;
    const uint32_t tiles = padded_output / 128u;
    const uint32_t tile = blockIdx.x % tiles, split = blockIdx.x / tiles;
    const uint32_t g0 = split * gps, g1 = groups < g0 + gps ? groups : g0 + gps;
    const int row0 = CompactRows > 0 ? 0 : int(blockIdx.y) * row_chunk;
    const int cr = CompactRows > 0 ? CompactRows : min(rows - row0, row_chunk);
    auto rotate = [&](int m, uint32_t g) {
        const uint32_t local_group = CompactRows > 0 ? g - g0 : g;
        float v[4];
        for (int i = 0; i < 4; ++i) {
            int c = int(g * 128u) + int(lane * 4u) + i;
            v[i] = c < input_width ? bf16_bits_to_f32(input[size_t(row0 + m) * input_width + c]) *
                                         f16_bits_to_f32(suh[c])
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
        uint32_t packed = 0;
        for (int i = 0; i < 4; ++i) {
            int8_t q = scale ? int8_t(rintf(v[i] / scale)) : 0;
            packed |= uint32_t(uint8_t(q)) << (8 * i);
        }
        *reinterpret_cast<uint32_t *>(codes + size_t(m) * code_stride + local_group * 128 + lane * 4) = packed;
        if (!lane)
            scales[size_t(m) * local_groups + local_group] = scale;
    };
    if constexpr (CompactRows > 0) {
        for (uint32_t part = wave; part < uint32_t(CompactRows * 3); part += waves)
            rotate(part / 3, g0 + part % 3);
    } else {
        for (int m = 0; m < cr; ++m)
            for (uint32_t g = g0 + wave; g < g1; g += waves)
                rotate(m, g);
    }
    __syncthreads();
    shelf::kernel::PlamoExl3Projection ep{};
    if constexpr (OutFused) {
        ep.svh = svh;
        ep.out = reinterpret_cast<shelf::bf16_t *>(output) + size_t(row0) * output_width;
        ep.out_stride = output_width;
    }
    float *yprime = partial + (size_t(row0) + size_t(split) * (rows - cr)) * padded_output;
    if constexpr (CompactRows > 0) {
        trellis += size_t(g0) * 128 * padded_output * Bits / 32;
        yprime += size_t(split) * cr * padded_output;
    }
    shelf::kernel::exl3_detail::mul24::group_body<Bits, 1, OutFused, waves, OutFused, true, Bits == 4 && !OutFused>(
        codes, scales, code_stride, local_groups, trellis, yprime, cr, nullptr, padded_output, code_stride, gps, 1u,
        tile, CompactRows > 0 ? 0 : split, &ep);
}
__global__ void shared_swiglu(const float *partial, const uint16_t *gate_svh, const uint16_t *up_svh,
                              uint16_t *output) {
    using namespace shelf::kernel::exl3_detail;
    using namespace shelf::kernel::exl3_detail::mul24;
    int row = blockIdx.y, col = blockIdx.x * 128 + threadIdx.x * 4;
    size_t plane = size_t(gridDim.y) * 1536;
    auto gate = partial + row * 1536 + col;
    auto up = gate + 8 * plane;
    float g[4], u[4];
    for (int i = 0; i < 4; ++i) {
        g[i] = gate[i];
        u[i] = up[i];
        for (int split = 1; split < 8; ++split) {
            g[i] += gate[split * plane + i];
            u[i] += up[split * plane + i];
        }
    }
    fwht128(g[0], g[1], g[2], g[3], threadIdx.x);
    fwht128(u[0], u[1], u[2], u[3], threadIdx.x);
    for (int i = 0; i < 4; ++i) {
        float a = round_bf16(g[i] * kInvSqrt128 * f16_bits_to_f32(gate_svh[col + i]));
        float b = round_bf16(u[i] * kInvSqrt128 * f16_bits_to_f32(up_svh[col + i]));
        output[row * 1536 + col + i] = f32_to_bf16_rne_device(round_bf16(a / (1.f + expf(-a))) * b);
    }
}

template <int Bits, int CompactRows>
void launch_shared_gate_up(const uint16_t *input, const Hy4ExpertProjection &gate, const Hy4ExpertProjection &up,
                           float *partial, int rows, hipStream_t stream) {
    gemm_fused<Bits, false, true, CompactRows><<<dim3(12 * 8, 1, 2), 256, CompactRows * 3 * 132, stream>>>(
        input, gate.suh, nullptr, nullptr, gate.trellis, partial, rows, 3072, 1536, 3072, 1536, rows, 8,
        up.suh, up.trellis);
}

template <int Bits>
void launch_shared_pair(const uint16_t *input, Hy4ExpertProjection gate, Hy4ExpertProjection up,
                        float *partial, int rows, hipStream_t stream) {
    switch (rows) {
    case 1:
        launch_shared_gate_up<Bits, 1>(input, gate, up, partial, rows, stream);
        break;
    case 3:
        launch_shared_gate_up<Bits, 3>(input, gate, up, partial, rows, stream);
        break;
    case 4:
        launch_shared_gate_up<Bits, 4>(input, gate, up, partial, rows, stream);
        break;
    case 5:
        launch_shared_gate_up<Bits, 5>(input, gate, up, partial, rows, stream);
        break;
    case 6:
        launch_shared_gate_up<Bits, 6>(input, gate, up, partial, rows, stream);
        break;
    case 16:
        launch_shared_gate_up<Bits, 16>(input, gate, up, partial, rows, stream);
        break;
    default:
        gemm_fused<Bits, false, true><<<dim3(12 * 8, 1, 2), 256, size_t(rows) * (3072 + 24 * sizeof(float)), stream>>>(
            input, gate.suh, nullptr, nullptr, gate.trellis, partial, rows, 3072, 1536, 3072, 1536, rows, 8,
            up.suh, up.trellis);
        break;
    }
}

template <int Bits>
void launch_fused_linear(const uint16_t *input, const uint16_t *suh, const uint16_t *svh,
                         const uint32_t *trellis, float *partial, uint16_t *output, int rows,
                         int input_width, int output_width, int padded_input, int padded_output,
                         int splits, hipStream_t stream) {
    const bool out_fused = svh && output && output_width == padded_output && splits == 1;
    const uint32_t groups = padded_input / 128u;
    const uint32_t gps = (groups + splits - 1u) / splits;
    const size_t compact_shared = size_t(rows) * gps * 132u;
    if (!out_fused && !(Bits == 4 && rows == 6 && splits == 8 && input_width == 3072 && output_width == 1536) &&
        compact_shared <= 48u * 1024u) {
        const dim3 grid4((padded_output / 64u) * splits, 1);
        gemm_fused_4w<Bits><<<grid4, 128, compact_shared, stream>>>(
            input, suh, trellis, partial, rows, input_width, padded_input, padded_output, splits);
        return;
    }
    const size_t per_row = size_t(padded_input) + size_t(groups) * 4u;
    const size_t budget = out_fused ? 56u * 1024u : 64u * 1024u;
    int row_chunk = rows < 16 ? rows : 16;
    while (row_chunk > 1 && size_t(row_chunk) * per_row > budget)
        row_chunk /= 2;
    const size_t shared = size_t(row_chunk) * per_row;
    const uint32_t tiles = padded_output / 128u;
    const dim3 grid(tiles * splits, (rows + row_chunk - 1) / row_chunk);
    if constexpr (Bits == 4) {
        if (rows == 6 && splits == 8 && input_width == 3072 && padded_input == 3072 &&
            output_width == 1536 && padded_output == 1536) {
            gemm_fused<4, false, false, 6><<<grid, 256, rows * gps * 132, stream>>>(
                input, suh, svh, output, trellis, partial, rows, input_width, output_width, padded_input,
                padded_output, row_chunk, splits);
            return;
        }
    }
    if (out_fused)
        gemm_fused<Bits, true><<<grid, 256, shared, stream>>>(
            input, suh, svh, output, trellis, partial, rows, input_width, output_width, padded_input,
            padded_output, row_chunk, splits);
    else
        gemm_fused<Bits, false><<<grid, 256, shared, stream>>>(
            input, suh, svh, output, trellis, partial, rows, input_width, output_width, padded_input,
            padded_output, row_chunk, splits);
}

}
hipError_t shelf_hy4_shared_gate_up(const uint16_t *input, Hy4ExpertProjection gate, Hy4ExpertProjection up,
                                    float *partial, uint16_t *output, int rows, hipStream_t stream) {
    auto supported = [](const Hy4ExpertProjection &matrix) {
        return matrix.suh && matrix.svh && matrix.trellis &&
               (matrix.bits == 3 || matrix.bits == 4 || matrix.bits == 5) &&
               matrix.k == 3072 && matrix.n == 1536;
    };
    if (!input || !output || !partial || rows < 1 || rows > 16 || !supported(gate) || !supported(up) ||
        gate.bits != up.bits)
        return hipErrorInvalidValue;
    if (gate.bits == 3)
        launch_shared_pair<3>(input, gate, up, partial, rows, stream);
    else if (gate.bits == 4)
        launch_shared_pair<4>(input, gate, up, partial, rows, stream);
    else
        launch_shared_pair<5>(input, gate, up, partial, rows, stream);
    auto status = hipGetLastError();
    if (status != hipSuccess) return status;
    shared_swiglu<<<dim3(12, rows), 32, 0, stream>>>(partial, gate.svh, up.svh, output);
    return hipGetLastError();
}
hipError_t shelf_hy4_linear_fused_gemm(const uint16_t *input, const uint16_t *suh, const uint16_t *svh,
                                       const uint32_t *trellis, float *partial, uint16_t *output, int rows,
                                       int input_width, int output_width, int padded_input, int padded_output,
                                       int bits, int splits, hipStream_t stream) {
    if (!input || !suh || !trellis || !partial || rows < 1 || rows > 16 || input_width < 1 || output_width < 1 ||
        padded_input < input_width || padded_output < output_width || padded_input % 128 || padded_output % 128 ||
        splits < 1 || splits > padded_input / 128 || (bits != 3 && bits != 4 && bits != 5 && bits != 6))
        return hipErrorInvalidValue;
    if (bits == 3)
        launch_fused_linear<3>(input, suh, svh, trellis, partial, output, rows, input_width, output_width,
                               padded_input, padded_output, splits, stream);
    else if (bits == 4)
        launch_fused_linear<4>(input, suh, svh, trellis, partial, output, rows, input_width, output_width,
                               padded_input, padded_output, splits, stream);
    else if (bits == 5)
        launch_fused_linear<5>(input, suh, svh, trellis, partial, output, rows, input_width, output_width,
                               padded_input, padded_output, splits, stream);
    else
        launch_fused_linear<6>(input, suh, svh, trellis, partial, output, rows, input_width, output_width,
                               padded_input, padded_output, splits, stream);
    return hipGetLastError();
}
hipError_t shelf_hy4_wmma(const int8_t *codes, const float *scales, const uint32_t *weight, float *partial,
                          int rows, int k, int n, int bits, hipStream_t stream, int splits) {
    if (bits == 3)
        launch<3>(codes, scales, weight, partial, rows, k, n, stream, splits);
    else if (bits == 4)
        launch<4>(codes, scales, weight, partial, rows, k, n, stream, splits);
    else if (bits == 5)
        launch<5>(codes, scales, weight, partial, rows, k, n, stream, splits);
    else if (bits == 6)
        launch<6>(codes, scales, weight, partial, rows, k, n, stream, splits);
    else
        return hipErrorInvalidValue;
    return hipGetLastError();
}

namespace {
template <bool Mixed, bool Decode = false, bool Prefill = false, bool KMajor = true>
__global__ void expert_batch(const int8_t *codes, const float *scales, const Hy4ExpertProjection *matrices,
                             const Hy4Route *routes, const Hy4ExpertBatch *batches, float *partial, int k,
                             int n, const int *count = nullptr, int capacity = 0) {
    Hy4ExpertBatch batch;
    if constexpr (Decode) {
        if (int(blockIdx.y) >= *count)
            return;
        batch = batches ? batches[blockIdx.y] : Hy4ExpertBatch{int(blockIdx.y), 1};
        size_t plane = size_t(blockIdx.z) * capacity;
        codes += plane * k;
        scales += plane * (k / 128);
        partial += plane * n;
        matrices += blockIdx.z;
    } else {
        batch = batches[blockIdx.y];
    }
    size_t first = batch.first;
    auto matrix = matrices[3 * routes[first].expert];
    auto weight = matrix.trellis;
    if constexpr (Prefill) {
        if (matrix.bits == 4) {
            shelf::kernel::exl3_detail::mul24::group_body<4, 2, false, 4, false, KMajor, true>(
                codes + first * k, scales + first * (k / 128), k, k / 128, weight, partial + first * n, batch.count,
                nullptr, n, k, k / 128, 1, blockIdx.x, 0);
        } else {
            shelf::kernel::exl3_detail::mul24::group_body<3, 2, false, 4, false, KMajor>(
                codes + first * k, scales + first * (k / 128), k, k / 128, weight, partial + first * n, batch.count,
                nullptr, n, k, k / 128, 1, blockIdx.x, 0);
        }
        return;
    }
    if constexpr (Decode) {
        if (matrix.bits == 4 && ((k == 1536 && (n == 1536 || n == 768)) || (k == 768 && n == 1536))) {
            const int sd = k / 128;
            if (batch.count == 1)
                shelf::kernel::exl3_detail::mul24::group_body<4, 1, false, 4, false, KMajor>(
                    codes + first * k, scales + first * sd, k, sd, weight, partial + first * n, 1,
                    nullptr, n, k, sd, 1, blockIdx.x, 0);
            else
                shelf::kernel::exl3_detail::mul24::group_body<4, 1, false, 4, false, KMajor, true>(
                    codes + first * k, scales + first * sd, k, sd, weight, partial + first * n, batch.count,
                    nullptr, n, k, sd, 1, blockIdx.x, 0);
            return;
        }
    }
    if (Mixed && matrix.bits == 3)
        shelf::kernel::exl3_detail::mul24::group_body<3, 1, false, 4, false, KMajor>(
            codes + first * k, scales + first * (k / 128), k, k / 128, weight, partial + first * n, batch.count,
            nullptr, n, k, k / 128, 1, blockIdx.x, 0);
    else
        shelf::kernel::exl3_detail::mul24::group_body<4, 1, false, 4, false, KMajor>(
            codes + first * k, scales + first * (k / 128), k, k / 128, weight, partial + first * n, batch.count,
            nullptr, n, k, k / 128, 1, blockIdx.x, 0);
}
}
hipError_t shelf_hy4_wmma_experts(const int8_t *codes, const float *scales, const Hy4ExpertProjection *matrices,
                                  const Hy4Route *routes, const Hy4ExpertBatch *batches, int count,
                                  float *partial, bool mixed, int k, int n, hipStream_t stream) {
    if (n % 64)
        return hipErrorInvalidValue;
    if (mixed)
        expert_batch<true><<<dim3(n / 64, count), 128, 0, stream>>>(codes, scales, matrices, routes, batches, partial, k, n);
    else
        expert_batch<false><<<dim3(n / 64, count), 128, 0, stream>>>(codes, scales, matrices, routes, batches, partial, k, n);
    return hipGetLastError();
}

hipError_t shelf_hy4_wmma_decode(const int8_t *codes, const float *scales, const Hy4ExpertProjection *matrices,
                                 const Hy4Route *routes, const int *count, float *partial, int capacity,
                                 int k, int n, int projections, hipStream_t stream, const Hy4ExpertBatch *batches,
                                 const int *num_batches, bool prefill, bool nmajor = false) {
    if (prefill) {
        if (nmajor)
            expert_batch<true, true, true, false><<<dim3(n / 64, std::min(capacity, 512 + capacity / 32), projections), 128, 0, stream>>>(
                codes, scales, matrices, routes, batches, partial, k, n, num_batches, capacity);
        else
            expert_batch<true, true, true, true><<<dim3(n / 64, std::min(capacity, 512 + capacity / 32), projections), 128, 0, stream>>>(
                codes, scales, matrices, routes, batches, partial, k, n, num_batches, capacity);
        return hipGetLastError();
    }
    const int groups = batches ? std::min(capacity, 512 + capacity / 16) : capacity;
    if (nmajor)
        expert_batch<true, true, false, false><<<dim3(n / 64, groups, projections), 128, 0, stream>>>(
            codes, scales, matrices, routes, batches, partial, k, n, batches ? num_batches : count, capacity);
    else
        expert_batch<true, true, false, true><<<dim3(n / 64, groups, projections), 128, 0, stream>>>(
            codes, scales, matrices, routes, batches, partial, k, n, batches ? num_batches : count, capacity);
    return hipGetLastError();
}

namespace {
using PrefillF32x4 = float __attribute__((ext_vector_type(4)));
using PrefillF32x8 = float __attribute__((ext_vector_type(8)));
using PrefillI32x2 = int32_t __attribute__((ext_vector_type(2)));
using PrefillI32x8 = int32_t __attribute__((ext_vector_type(8)));
using PrefillU32x2 = uint32_t __attribute__((ext_vector_type(2)));
using PrefillU32x4 = uint32_t __attribute__((ext_vector_type(4)));

struct PrefillTrellisWords {
    uint32_t w0;
    uint32_t w1;
    uint32_t w2;
};

__device__ __forceinline__ void hy4_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

template <uint32_t kRateX2>
__device__ __forceinline__ PrefillTrellisWords load_prefill_trellis_words(
    const uint32_t *tile, uint32_t lane, uint32_t i0, uint32_t i1, uint32_t i2) {
    PrefillTrellisWords tw;
    if constexpr (kRateX2 == 8u) {
        (void)i0;
        (void)i1;
        (void)i2;
        tw.w0 = 0u;
        tw.w1 = tile[lane];
        tw.w2 = 0u;
    } else {
        (void)lane;
        tw.w0 = tile[i0];
        tw.w1 = tile[i1];
        tw.w2 = tile[i2];
    }
    return tw;
}

template <uint32_t kRateX2>
__device__ __forceinline__ PrefillI32x2 decode_prefill_trellis_words(
    PrefillTrellisWords tw, uint32_t lane, uint32_t off) {
    if constexpr (kRateX2 == 8u) {
        (void)off;
        const uint32_t w0 = static_cast<uint32_t>(__shfl(static_cast<int>(tw.w1), (lane + 31u) & 31u, 32));
        const uint32_t w1 = tw.w1;
        auto decode4 = [&](uint32_t r) -> uint32_t {
            const uint32_t state = (r == 0u ? w1 : __builtin_amdgcn_alignbit(w0, w1, r)) & 0xFFFFu;
            return __builtin_amdgcn_udot4(__umul24(state, 0xDCD12Du), 0x01010101u, 3u, false) >> 2u;
        };
        const uint32_t b0 = decode4(28u);
        const uint32_t b1 = decode4(24u);
        const uint32_t p01 = __builtin_amdgcn_perm(b1, b0, 0x00000400u);
        const uint32_t b2 = decode4(20u);
        const uint32_t b3 = decode4(16u);
        const uint32_t p23 = __builtin_amdgcn_perm(b3, b2, 0x00000400u);
        PrefillI32x2 out;
        out[0] = static_cast<int32_t>(__builtin_amdgcn_perm(p23, p01, 0x05040100u) ^ 0x80808080u);
        const uint32_t b4 = decode4(12u);
        const uint32_t b5 = decode4(8u);
        const uint32_t p45 = __builtin_amdgcn_perm(b5, b4, 0x00000400u);
        const uint32_t b6 = decode4(4u);
        const uint32_t b7 = decode4(0u);
        const uint32_t p67 = __builtin_amdgcn_perm(b7, b6, 0x00000400u);
        out[1] = static_cast<int32_t>(__builtin_amdgcn_perm(p67, p45, 0x05040100u) ^ 0x80808080u);
        return out;
    } else {
        (void)lane;
        auto decode3 = [&](uint32_t i) -> uint32_t {
            const uint32_t pos = off + i * 3u;
            const uint32_t e = pos + 16u;
            const uint32_t wl = (e - 1u) >> 5u;
            const uint32_t r = 32u - (e - 32u * wl);
            const uint32_t lo = wl == 0u ? tw.w0 : (wl == 1u ? tw.w1 : tw.w2);
            const uint32_t hi = wl == 0u ? 0u : (wl == 1u ? tw.w0 : tw.w1);
            const uint32_t state = __builtin_amdgcn_alignbit(hi, lo, r) & 0xFFFFu;
            return __builtin_amdgcn_udot4(__umul24(state, 0xDCD12Du), 0x01010101u, 3u, false) >> 2u;
        };
        const uint32_t b0 = decode3(0u);
        const uint32_t b1 = decode3(1u);
        const uint32_t p01 = __builtin_amdgcn_perm(b1, b0, 0x00000400u);
        const uint32_t b2 = decode3(2u);
        const uint32_t b3 = decode3(3u);
        const uint32_t p23 = __builtin_amdgcn_perm(b3, b2, 0x00000400u);
        PrefillI32x2 out;
        out[0] = static_cast<int32_t>(__builtin_amdgcn_perm(p23, p01, 0x05040100u) ^ 0x80808080u);
        const uint32_t b4 = decode3(4u);
        const uint32_t b5 = decode3(5u);
        const uint32_t p45 = __builtin_amdgcn_perm(b5, b4, 0x00000400u);
        const uint32_t b6 = decode3(6u);
        const uint32_t b7 = decode3(7u);
        const uint32_t p67 = __builtin_amdgcn_perm(b7, b6, 0x00000400u);
        out[1] = static_cast<int32_t>(__builtin_amdgcn_perm(p67, p45, 0x05040100u) ^ 0x80808080u);
        return out;
    }
}

__device__ __forceinline__ int8_t quantize_prefill(float value, float scale) {
    if (scale == 0.f || !isfinite(value))
        return 0;
    return int8_t(fminf(127.f, fmaxf(-127.f, rintf(value / scale))));
}

__global__ void __launch_bounds__(128u) prefill_gather_rotate_pair(
    const uint16_t *__restrict__ input, const Hy4Route *__restrict__ routes, const int *__restrict__ d_count,
    const Hy4ExpertProjection *__restrict__ matrices, int8_t *__restrict__ codes0, float *__restrict__ scales0,
    int8_t *__restrict__ codes1, float *__restrict__ scales1, int width) {
    using namespace shelf::kernel::exl3_detail;
    using namespace shelf::kernel::exl3_detail::mul24;
    const int row = int(blockIdx.y) * 4 + int(threadIdx.x >> 5u);
    if (row >= *d_count)
        return;
    const Hy4Route route = routes[row];
    const uint16_t *suh0 = matrices[size_t(route.expert) * 3u].suh;
    const uint16_t *suh1 = matrices[size_t(route.expert) * 3u + 1u].suh;
    const uint32_t lane = threadIdx.x & 31u;
    const int base = int(blockIdx.x) * 128 + int(lane) * 4;
    const uint2 raw = *reinterpret_cast<const uint2 *>(input + size_t(route.row) * width + base);
    const uint2 h0 = *reinterpret_cast<const uint2 *>(suh0 + base);
    const uint2 h1 = *reinterpret_cast<const uint2 *>(suh1 + base);
    const float x0 = bf16_bits_to_f32(uint16_t(raw.x & 0xffffu));
    const float x1 = bf16_bits_to_f32(uint16_t(raw.x >> 16));
    const float x2 = bf16_bits_to_f32(uint16_t(raw.y & 0xffffu));
    const float x3 = bf16_bits_to_f32(uint16_t(raw.y >> 16));
    float v0[4] = {
        x0 * f16_bits_to_f32(uint16_t(h0.x & 0xffffu)),
        x1 * f16_bits_to_f32(uint16_t(h0.x >> 16)),
        x2 * f16_bits_to_f32(uint16_t(h0.y & 0xffffu)),
        x3 * f16_bits_to_f32(uint16_t(h0.y >> 16)),
    };
    float v1[4] = {
        x0 * f16_bits_to_f32(uint16_t(h1.x & 0xffffu)),
        x1 * f16_bits_to_f32(uint16_t(h1.x >> 16)),
        x2 * f16_bits_to_f32(uint16_t(h1.y & 0xffffu)),
        x3 * f16_bits_to_f32(uint16_t(h1.y >> 16)),
    };
    fwht128(v0[0], v0[1], v0[2], v0[3], lane);
    fwht128(v1[0], v1[1], v1[2], v1[3], lane);
    float peak0 = 0.f;
    float peak1 = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v0[i] *= kInvSqrt128;
        v1[i] *= kInvSqrt128;
        peak0 = fmaxf(peak0, fabsf(v0[i]));
        peak1 = fmaxf(peak1, fabsf(v1[i]));
    }
    for (int mask = 16; mask; mask >>= 1) {
        peak0 = fmaxf(peak0, __shfl_xor(peak0, mask, 32));
        peak1 = fmaxf(peak1, __shfl_xor(peak1, mask, 32));
    }
    const float scale0 = isfinite(peak0) ? peak0 / 127.0f : 0.f;
    const float scale1 = isfinite(peak1) ? peak1 / 127.0f : 0.f;
    if (!lane) {
        const size_t sidx = size_t(row) * (width / 128) + blockIdx.x;
        scales0[sidx] = scale0;
        scales1[sidx] = scale1;
    }
    uint32_t packed0 = 0u;
    uint32_t packed1 = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int8_t q0 = quantize_prefill(v0[i], scale0);
        const int8_t q1 = quantize_prefill(v1[i], scale1);
        packed0 |= uint32_t(uint8_t(q0)) << (8 * i);
        packed1 |= uint32_t(uint8_t(q1)) << (8 * i);
    }
    const size_t cidx = size_t(row) * width + base;
    *reinterpret_cast<uint32_t *>(codes0 + cidx) = packed0;
    *reinterpret_cast<uint32_t *>(codes1 + cidx) = packed1;
}

template <uint32_t kGroups>
union PrefillStageSmem {
    PrefillI32x2 xbuf[kGroups * 16u * 16u];
    float accum[2u * 16u * 128u];
};

template <uint32_t kGroups, uint32_t kRateX2, bool kNMajor, bool kFusedUpSwiglu>
__device__ __forceinline__ void prefill_expert_gemm_body(
    PrefillStageSmem<kGroups> &stage,
    const int8_t *__restrict__ codes,
    const float *__restrict__ scales,
    const uint32_t *__restrict__ trellis,
    const uint16_t *__restrict__ svh,
    const uint16_t *__restrict__ gate_bf16,
    const uint16_t *__restrict__ down_suh,
    uint16_t *__restrict__ out_bf16,
    int8_t *__restrict__ down_codes,
    float *__restrict__ down_scales,
    uint32_t first,
    uint32_t active_rows,
    uint32_t k,
    uint32_t n) {
    using namespace shelf::kernel::exl3_detail;
    using namespace shelf::kernel::exl3_detail::mul24;
    constexpr uint32_t kOutBlock = 128u;
    constexpr uint32_t kRowTile = 16u;
    constexpr uint32_t kRows = kRowTile * kGroups;
    constexpr uint32_t kLoadRowsPerPass = 32u;
    constexpr uint32_t kLoadPasses = kRows / kLoadRowsPerPass;
    constexpr uint32_t kBatch = 2u;
    constexpr uint32_t kEpilogueGroups = 2u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t lane_high = lane >> 4u;
    const uint32_t n0 = blockIdx.x * kOutBlock;
    const uint32_t active_groups = __builtin_amdgcn_readfirstlane((active_rows + kRowTile - 1u) / kRowTile);

    PrefillF32x8 acc[kGroups];
#pragma unroll
    for (uint32_t g = 0u; g < kGroups; ++g)
        acc[g] = PrefillF32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint32_t n_tiles_total = n >> 4u;
    const uint32_t k_chunks = k >> 7u;
    const uint32_t k_tiles = k >> 4u;
    const uint32_t n_tile = blockIdx.x * 8u + warp;

    constexpr uint32_t kWords = 4u * kRateX2;
    constexpr uint32_t kBits = 128u * kRateX2;
    const uint32_t base_bit = (lane * 4u * kRateX2 + kRateX2 / 2u + kBits - 16u) % kBits;
    const uint32_t off = base_bit & 31u;
    const uint32_t i0 = base_bit >> 5u;
    const uint32_t i1 = (i0 + 1u) % kWords;
    const uint32_t i2 = (i0 + 2u) % kWords;

    const uint32_t sub = tid & 7u;
    const uint32_t row_base = tid >> 3u;
    uint32_t valid_masks = 0u;
#pragma unroll
    for (uint32_t p = 0u; p < kLoadPasses; ++p) {
        if (p * kLoadRowsPerPass + row_base < active_rows)
            valid_masks |= (1u << p);
    }
#pragma unroll
    for (uint32_t g = 0u; g < kGroups; ++g) {
        if (g * kRowTile + lane16 < active_rows)
            valid_masks |= (1u << (8u + g));
    }

    const uint64_t pass_code_stride = static_cast<uint64_t>(kLoadRowsPerPass) * k;
    const uint64_t xcodes_row_offset = (static_cast<uint64_t>(first) + row_base) * k + sub * 16u;
    const uint32_t row_tile_scale_stride = kRowTile * k_chunks;
    const size_t scale_offset = (size_t(first) + lane16) * k_chunks;

    const uint64_t k_tile_step_words = static_cast<uint64_t>(kNMajor ? 1u : n_tiles_total) * kWords;
    const uint32_t *tile_ptr =
        trellis + (kNMajor ? static_cast<uint64_t>(n_tile) * k_tiles : static_cast<uint64_t>(n_tile)) * kWords;

    uint32_t w4_cur[kRateX2 == 8u ? 8u : 1u];
    uint32_t w4_next[kRateX2 == 8u ? 8u : 1u];
    if constexpr (kRateX2 == 8u) {
        const uint32_t *wp = tile_ptr + lane;
#pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s)
            w4_cur[s] = wp[s * k_tile_step_words];
    }

    for (uint32_t kc = 0u; kc < k_chunks; ++kc) {
        PrefillU32x4 vload[kLoadPasses];
        const uint64_t xcodes_offset = xcodes_row_offset + kc * 128u;
#pragma unroll
        for (uint32_t p = 0u; p < kLoadPasses; ++p) {
            if (p * kLoadRowsPerPass >= active_rows)
                break;
            vload[p] = (valid_masks & (1u << p)) != 0u
                           ? *reinterpret_cast<const PrefillU32x4 *>(codes + (xcodes_offset + p * pass_code_stride))
                           : PrefillU32x4{0u, 0u, 0u, 0u};
        }
        PrefillTrellisWords tw_cur;
        if constexpr (kRateX2 == 8u) {
            if (kc + 1u < k_chunks) {
                const uint32_t *wp = tile_ptr + 8u * k_tile_step_words + lane;
#pragma unroll
                for (uint32_t s = 0u; s < 8u; ++s)
                    w4_next[s] = wp[s * k_tile_step_words];
            }
        } else {
            tw_cur = load_prefill_trellis_words<kRateX2>(tile_ptr, lane, i0, i1, i2);
        }
        if (kc != 0u)
            hy4_lds_barrier();
#pragma unroll
        for (uint32_t p = 0u; p < kLoadPasses; ++p) {
            if (p * kLoadRowsPerPass >= active_rows)
                break;
            const uint32_t r = p * kLoadRowsPerPass + row_base;
            const uint32_t r_swiz = r & 15u;
            const uint32_t q0 = sub * 2u;
            stage.xbuf[r * 16u + (q0 ^ r_swiz)] =
                PrefillI32x2{static_cast<int32_t>(vload[p][0]), static_cast<int32_t>(vload[p][1])};
            stage.xbuf[r * 16u + ((q0 + 1u) ^ r_swiz)] =
                PrefillI32x2{static_cast<int32_t>(vload[p][2]), static_cast<int32_t>(vload[p][3])};
        }
        hy4_lds_barrier();

        PrefillI32x8 acci[kGroups];
#pragma unroll
        for (uint32_t g = 0u; g < kGroups; ++g)
            acci[g] = PrefillI32x8{0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll 2
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            PrefillTrellisWords tw_next;
            if constexpr (kRateX2 != 8u) {
                if (ks < 7u)
                    tw_next = load_prefill_trellis_words<kRateX2>(
                        tile_ptr + static_cast<uint64_t>(ks + 1u) * k_tile_step_words, lane, i0, i1, i2);
            }
            const PrefillTrellisWords tw =
                kRateX2 == 8u ? PrefillTrellisWords{0u, w4_cur[ks], 0u} : tw_cur;
            const PrefillI32x2 a = decode_prefill_trellis_words<kRateX2>(tw, lane, off);
            const uint32_t swiz = (ks * 2u + lane_high) ^ lane16;
#pragma unroll
            for (uint32_t gb = 0u; gb < kGroups; gb += kBatch) {
                if (gb >= active_groups)
                    break;
                PrefillI32x2 b[kBatch];
#pragma unroll
                for (uint32_t gi = 0u; gi < kBatch; ++gi)
                    b[gi] = stage.xbuf[((gb + gi) * kRowTile + lane16) * 16u + swiz];
#pragma unroll
                for (uint32_t gi = 0u; gi < kBatch; ++gi) {
                    if (gb + gi >= active_groups)
                        break;
                    acci[gb + gi] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, a, true, b[gi], acci[gb + gi], false);
                }
            }
            if constexpr (kRateX2 != 8u) {
                if (ks < 7u)
                    tw_cur = tw_next;
            }
        }
        if (kc + 1u < k_chunks) {
            if constexpr (kRateX2 == 8u) {
#pragma unroll
                for (uint32_t s = 0u; s < 8u; ++s)
                    w4_cur[s] = w4_next[s];
            }
            tile_ptr += 8u * k_tile_step_words;
        }

#pragma unroll
        for (uint32_t g = 0u; g < kGroups; ++g) {
            if (g >= active_groups)
                break;
            const float row_scale =
                (valid_masks & (1u << (8u + g))) != 0u ? scales[scale_offset + g * row_tile_scale_stride + kc] : 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j)
                acc[g][j] += static_cast<float>(acci[g][j]) * row_scale;
        }
    }

    hy4_lds_barrier();
    const float gs = ::shelf::quantization::exl3::kExl3Int8GridStep;
    const uint32_t lane16_swiz = lane16 & 7u;
    const uint32_t col = n0 + lane * 4u;
    const PrefillU32x2 svh_p = *reinterpret_cast<const PrefillU32x2 *>(svh + col);
    const float s_svh[4] = {
        f16_bits_to_f32(uint16_t(svh_p[0] & 0xffffu)),
        f16_bits_to_f32(uint16_t(svh_p[0] >> 16)),
        f16_bits_to_f32(uint16_t(svh_p[1] & 0xffffu)),
        f16_bits_to_f32(uint16_t(svh_p[1] >> 16)),
    };
    float s_dsuh[4] = {};
    if constexpr (kFusedUpSwiglu) {
        const PrefillU32x2 suh_p = *reinterpret_cast<const PrefillU32x2 *>(down_suh + col);
        s_dsuh[0] = f16_bits_to_f32(uint16_t(suh_p[0] & 0xffffu));
        s_dsuh[1] = f16_bits_to_f32(uint16_t(suh_p[0] >> 16));
        s_dsuh[2] = f16_bits_to_f32(uint16_t(suh_p[1] & 0xffffu));
        s_dsuh[3] = f16_bits_to_f32(uint16_t(suh_p[1] >> 16));
    }
    const uint32_t n_chunks = n >> 7u;

#pragma unroll
    for (uint32_t g0 = 0u; g0 < kGroups; g0 += kEpilogueGroups) {
        if (g0 >= active_groups)
            break;
#pragma unroll
        for (uint32_t gi = 0u; gi < kEpilogueGroups; ++gi) {
            const uint32_t g = g0 + gi;
            if (g >= active_groups)
                break;
            const uint32_t gr = gi * kRowTile + lane16;
            const uint32_t base_c4 = warp * 4u + lane_high * 2u;
            const uint32_t s0 = (base_c4 + 0u) ^ lane16_swiz;
            const uint32_t s1 = (base_c4 + 1u) ^ lane16_swiz;
            *reinterpret_cast<PrefillF32x4 *>(stage.accum + gr * kOutBlock + (s0 << 2u)) =
                PrefillF32x4{acc[g][0] * gs, acc[g][1] * gs, acc[g][2] * gs, acc[g][3] * gs};
            *reinterpret_cast<PrefillF32x4 *>(stage.accum + gr * kOutBlock + (s1 << 2u)) =
                PrefillF32x4{acc[g][4] * gs, acc[g][5] * gs, acc[g][6] * gs, acc[g][7] * gs};
        }
        hy4_lds_barrier();
        const uint32_t rem = active_rows > g0 * kRowTile ? active_rows - g0 * kRowTile : 0u;
        const uint32_t batch_rows = rem < kEpilogueGroups * kRowTile ? rem : kEpilogueGroups * kRowTile;
#pragma unroll
        for (uint32_t ri = 0u; ri < kEpilogueGroups * 2u; ++ri) {
            const uint32_t r_local = warp * (kEpilogueGroups * 2u) + ri;
            if (r_local >= batch_rows)
                continue;
            const uint32_t r_swiz = r_local & 7u;
            const uint32_t c4 = lane ^ r_swiz;
            const PrefillF32x4 vv =
                *reinterpret_cast<const PrefillF32x4 *>(stage.accum + r_local * kOutBlock + (c4 << 2u));
            float v[4] = {vv[0], vv[1], vv[2], vv[3]};
            fwht128(v[0], v[1], v[2], v[3], lane);
            const size_t out_row = size_t(first) + g0 * kRowTile + r_local;
            const size_t out_off = out_row * n + col;
            if constexpr (kFusedUpSwiglu) {
                const PrefillU32x2 gp = *reinterpret_cast<const PrefillU32x2 *>(gate_bf16 + out_off);
                const float g_in[4] = {
                    bf16_bits_to_f32(uint16_t(gp[0] & 0xffffu)),
                    bf16_bits_to_f32(uint16_t(gp[0] >> 16)),
                    bf16_bits_to_f32(uint16_t(gp[1] & 0xffffu)),
                    bf16_bits_to_f32(uint16_t(gp[1] >> 16)),
                };
                float a[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float gval = fminf(g_in[i], 10.f);
                    const float uval = fminf(10.f, fmaxf(-10.f, round_bf16(v[i] * kInvSqrt128 * s_svh[i])));
                    const uint16_t bits = f32_to_bf16_rne_device(round_bf16(gval / (1.f + expf(-gval))) * uval);
                    a[i] = bf16_bits_to_f32(bits) * s_dsuh[i];
                }
                fwht128(a[0], a[1], a[2], a[3], lane);
                float peak = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    a[i] *= kInvSqrt128;
                    peak = fmaxf(peak, fabsf(a[i]));
                }
                for (int mask = 16; mask; mask >>= 1)
                    peak = fmaxf(peak, __shfl_xor(peak, mask, 32));
                const float qscale = isfinite(peak) ? peak / 127.0f : 0.f;
                if (lane == 0u)
                    down_scales[out_row * n_chunks + blockIdx.x] = qscale;
                uint32_t packed = 0u;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int8_t q = quantize_prefill(a[i], qscale);
                    packed |= uint32_t(uint8_t(q)) << (8 * i);
                }
                *reinterpret_cast<uint32_t *>(down_codes + out_off) = packed;
            } else {
                const uint32_t b0 = f32_to_bf16_rne_device(v[0] * kInvSqrt128 * s_svh[0]);
                const uint32_t b1 = f32_to_bf16_rne_device(v[1] * kInvSqrt128 * s_svh[1]);
                const uint32_t b2 = f32_to_bf16_rne_device(v[2] * kInvSqrt128 * s_svh[2]);
                const uint32_t b3 = f32_to_bf16_rne_device(v[3] * kInvSqrt128 * s_svh[3]);
                *reinterpret_cast<PrefillU32x2 *>(out_bf16 + out_off) =
                    PrefillU32x2{b0 | (b1 << 16u), b2 | (b3 << 16u)};
            }
        }
        if (g0 + kEpilogueGroups < active_groups)
            hy4_lds_barrier();
    }
}

template <uint32_t kGroups, bool kNMajor, bool kFusedUpSwiglu>
__global__ void __launch_bounds__(256u) prefill_expert_gemm(
    const int8_t *__restrict__ codes,
    const float *__restrict__ scales,
    const Hy4ExpertProjection *__restrict__ matrices,
    int proj_offset,
    const Hy4Route *__restrict__ routes,
    const Hy4ExpertBatch *__restrict__ batches,
    const int *__restrict__ num_batches,
    const uint16_t *__restrict__ gate_bf16,
    uint16_t *__restrict__ out_bf16,
    int8_t *__restrict__ down_codes,
    float *__restrict__ down_scales,
    uint32_t k,
    uint32_t n) {
    if (int(blockIdx.y) >= *num_batches)
        return;
    const Hy4ExpertBatch batch = batches[blockIdx.y];
    const size_t expert = size_t(routes[batch.first].expert);
    const Hy4ExpertProjection matrix = matrices[expert * 3u + size_t(proj_offset)];
    const uint16_t *down_suh = kFusedUpSwiglu ? matrices[expert * 3u + 2u].suh : nullptr;
    __shared__ __align__(16) PrefillStageSmem<kGroups> stage;
    if (matrix.bits == 4u) {
        prefill_expert_gemm_body<kGroups, 8u, kNMajor, kFusedUpSwiglu>(
            stage, codes, scales, matrix.trellis, matrix.svh, gate_bf16, down_suh, out_bf16, down_codes, down_scales,
            uint32_t(batch.first), uint32_t(batch.count), k, n);
        return;
    }
    prefill_expert_gemm_body<kGroups, 6u, kNMajor, kFusedUpSwiglu>(
        stage, codes, scales, matrix.trellis, matrix.svh, gate_bf16, down_suh, out_bf16, down_codes, down_scales,
        uint32_t(batch.first), uint32_t(batch.count), k, n);
}

template <uint32_t kGroups, bool kNMajor>
hipError_t launch_prefill_experts_impl(
    const uint16_t *latent, const Hy4ExpertProjection *matrices, const Hy4Route *routes, const int *count,
    int capacity, int intermediate, int8_t *codes0, float *scales0, int8_t *codes1, float *scales1,
    uint16_t *output, hipStream_t stream, const Hy4ExpertBatch *batches, const int *num_batches) {
    constexpr int width = 1536;
    constexpr int kCap = int(kGroups * 16u);
    const int max_batches = std::min(capacity, 512 + capacity / kCap);
    prefill_gather_rotate_pair<<<dim3(width / 128, (capacity + 3) / 4), 128, 0, stream>>>(
        latent, routes, count, matrices, codes0, scales0, codes1, scales1, width);
    hipError_t status = hipGetLastError();
    if (status != hipSuccess)
        return status;
    prefill_expert_gemm<kGroups, kNMajor, false><<<dim3(intermediate / 128, max_batches), 256, 0, stream>>>(
        codes0, scales0, matrices, 0, routes, batches, num_batches, nullptr, output, nullptr, nullptr,
        uint32_t(width), uint32_t(intermediate));
    status = hipGetLastError();
    if (status != hipSuccess)
        return status;
    prefill_expert_gemm<kGroups, kNMajor, true><<<dim3(intermediate / 128, max_batches), 256, 0, stream>>>(
        codes1, scales1, matrices, 1, routes, batches, num_batches, output, nullptr, codes0, scales0,
        uint32_t(width), uint32_t(intermediate));
    status = hipGetLastError();
    if (status != hipSuccess)
        return status;
    prefill_expert_gemm<kGroups, kNMajor, false><<<dim3(width / 128, max_batches), 256, 0, stream>>>(
        codes0, scales0, matrices, 2, routes, batches, num_batches, nullptr, output, nullptr, nullptr,
        uint32_t(intermediate), uint32_t(width));
    return hipGetLastError();
}
}

namespace shelf::hy4 {
hipError_t shelf_hy4_expert_prefill(const uint16_t *latent, const Hy4ExpertProjection *matrices,
                                    const Hy4Route *routes, const int *count, int capacity, int intermediate,
                                    int8_t *codes0, float *scales0, int8_t *codes1, float *scales1,
                                    uint16_t *output, hipStream_t stream, const Hy4ExpertBatch *batches,
                                    const int *num_batches, int cap, bool nmajor) {
    if (capacity == 0)
        return hipSuccess;
    if (((reinterpret_cast<uintptr_t>(latent) | reinterpret_cast<uintptr_t>(output)) & 7u) ||
        ((reinterpret_cast<uintptr_t>(codes0) | reinterpret_cast<uintptr_t>(codes1)) & 15u))
        return hipErrorInvalidValue;
    if (!latent || !matrices || !routes || !count || !codes0 || !scales0 || !codes1 || !scales1 || !output ||
        !batches || !num_batches || capacity < 1 || capacity > 16 * expert_tile_rows ||
        (intermediate != 768 && intermediate != 1536) || (cap != 64 && cap != 96 && cap != 128))
        return hipErrorInvalidValue;
    if (cap == 64) {
        return nmajor
                   ? launch_prefill_experts_impl<4u, true>(latent, matrices, routes, count, capacity, intermediate,
                                                           codes0, scales0, codes1, scales1, output, stream, batches,
                                                           num_batches)
                   : launch_prefill_experts_impl<4u, false>(latent, matrices, routes, count, capacity, intermediate,
                                                            codes0, scales0, codes1, scales1, output, stream, batches,
                                                            num_batches);
    }
    if (cap == 96) {
        return nmajor
                   ? launch_prefill_experts_impl<6u, true>(latent, matrices, routes, count, capacity, intermediate,
                                                           codes0, scales0, codes1, scales1, output, stream, batches,
                                                           num_batches)
                   : launch_prefill_experts_impl<6u, false>(latent, matrices, routes, count, capacity, intermediate,
                                                            codes0, scales0, codes1, scales1, output, stream, batches,
                                                            num_batches);
    }
    return nmajor
               ? launch_prefill_experts_impl<8u, true>(latent, matrices, routes, count, capacity, intermediate, codes0,
                                                       scales0, codes1, scales1, output, stream, batches, num_batches)
               : launch_prefill_experts_impl<8u, false>(latent, matrices, routes, count, capacity, intermediate, codes0,
                                                        scales0, codes1, scales1, output, stream, batches, num_batches);
}
}
