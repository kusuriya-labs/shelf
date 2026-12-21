#include <shelf/models/hy4_flash/kernels/absorbed.h>
#include <shelf/models/hy4_flash/kernels/mla_prefill.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/decode.h>
#include <shelf/quantization/exl3/exl3_int8.h>

namespace shelf::hy4 {
namespace {
using namespace shelf::kernel::exl3_detail;
using namespace shelf::kernel::exl3_detail::mul24;

template <int Bits>
__global__ void fold(const uint32_t *trellis, const uint16_t *svh, _Float16 *result, int n) {
    __shared__ float shared[128];
    constexpr unsigned kWords = 8u * Bits;
    constexpr unsigned kTotalBits = 256u * Bits;
    int out = blockIdx.x * 128 + threadIdx.x, k = blockIdx.y;
    unsigned t = (k % 16) / 8 * 128 + (out % 16) * 8 + k % 8;
    unsigned bit = ((t + 1) * Bits + kTotalBits - 16) % kTotalBits;
    auto tile = trellis + (size_t(k / 16) * (n / 16) + out / 16) * kWords;
    uint64_t pair = uint64_t(tile[bit / 32]) << 32 | tile[(bit / 32 + 1) % kWords];
    unsigned value = __umul24((pair >> (48 - bit % 32)) & 65535, 0xdcd12du);
    int bytes = __builtin_amdgcn_udot4(value, 0x01010101, 0, false);
    float weight = float((bytes - 509) >> 2) * quantization::exl3::kExl3Int8GridStep;
    weight = fwht128_smem(weight, shared, threadIdx.x) * kInvSqrt128 * f16_bits_to_f32(svh[out]);
    result[size_t(out) * 512 + k] = static_cast<_Float16>(weight);
}
__global__ void quant_latent(Mat latent, const uint16_t *suh, _Float16 *data, const int *meta) {
    if (meta && int(blockIdx.y) >= meta[512] + meta[513])
        return;
    int col = blockIdx.x * 128 + threadIdx.x * 4;
    float v[4], peak = 0;
    for (int i = 0; i < 4; ++i)
        v[i] = bf16_bits_to_f32(latent.p[blockIdx.y * 512 + col + i]) * f16_bits_to_f32(suh[col + i]);
    fwht128(v[0], v[1], v[2], v[3], threadIdx.x);
    for (float &f : v) {
        f *= kInvSqrt128;
        peak = fmaxf(peak, fabsf(f));
    }
    for (int mask = 16; mask; mask /= 2)
        peak = fmaxf(peak, __shfl_xor(peak, mask, 32));
    float scale = peak / 127;
    for (int i = 0; i < 4; ++i)
        data[blockIdx.y * 512 + col + i] = scale ? rintf(v[i] / scale) * scale : 0;
}
}
hipError_t shelf_hy4_fold_kv_weight(const uint32_t *trellis, const uint16_t *svh, _Float16 *result, int n, int bits,
                                    hipStream_t stream) {
    if (!trellis || !svh || !result || n < 128 || n % 128)
        return hipErrorInvalidValue;
    const dim3 grid(n / 128, 512);
    if (bits == 3)
        fold<3><<<grid, 128, 0, stream>>>(trellis, svh, result, n);
    else if (bits == 4)
        fold<4><<<grid, 128, 0, stream>>>(trellis, svh, result, n);
    else if (bits == 5)
        fold<5><<<grid, 128, 0, stream>>>(trellis, svh, result, n);
    else if (bits == 6)
        fold<6><<<grid, 128, 0, stream>>>(trellis, svh, result, n);
    else
        return hipErrorInvalidValue;
    return hipGetLastError();
}
void fold_kv_weights(Residency &gpu, int rank) {
    for (const auto &[key, dest] : gpu.folded[rank]) {
        if (!dest)
            continue;
        auto n = gpu.model.shape_of(key, rank)->at(1);
        const auto &tw = gpu.model.at(key + ".trellis", rank);
        const int bits = tw.spec.shape.size() == 3 && tw.spec.shape[2] % 16 == 0 ? int(tw.spec.shape[2] / 16) : 0;
        checked(shelf_hy4_fold_kv_weight(
            static_cast<const uint32_t *>(gpu.device(tw)),
            static_cast<const uint16_t *>(gpu.device(gpu.model.at(key + ".svh", rank))),
            static_cast<_Float16 *>(dest), n, bits));
    }
    checked(hipDeviceSynchronize());
}
void attend_absorbed(Ops &op, const std::string &projection, Mat latent, Mat rotary, Mat q, Mat gate,
                     const int *positions, int stride, Param sinks, Mat out, bool contiguous, bool sliding,
                     int row_offset, int chunk_rows, const int *meta, const _Float16 *prequant, void *batch_query, void *batch_values) {
    auto folded = static_cast<const _Float16 *>(op.gpu.folded[op.rank].at(projection));
    int heads = q.cols / 256, rows = q.rows;
    auto input = prequant ? prequant : static_cast<_Float16 *>(op.arena.next(size_t(latent.rows) * 512 * 2));
    auto query = batch_query ? batch_query : op.arena.next(size_t(rows) * heads * 512 * 2);
    auto values = batch_values ? batch_values : op.arena.next(size_t(rows) * heads * 512 * 2);
    size_t length = size_t(rows) * heads * ((stride + 15) / 16 * 16);
    auto scores = static_cast<float *>(op.arena.next(length * 4));
    if (!prequant) {
        quant_latent<<<dim3(4, latent.rows), 32, 0, op.stream>>>(
            latent, static_cast<const uint16_t *>(op.param(projection + ".suh").p), const_cast<_Float16 *>(input), meta);
        checked(hipGetLastError());
    }
    checked(shelf_hy4_mla_absorbed(q.p, folded, rotary.p, gate.p, sinks.p, sinks.type == io::SType::F32,
                                   positions, stride, input, query, values, scores, nullptr, out.p, rows, heads,
                                   op.stream, op.params, contiguous, sliding, row_offset, chunk_rows, batch_query != nullptr));
}
void attend_absorbed_batch(Ops &op, const std::string &projection, Mat latent, Mat rotary, Mat q, Mat gate,
                           const int *indices, int stride, const int *row_positions, Param sinks, Mat out,
                           bool sliding, const _Float16 *prequant) {
    auto folded = static_cast<const _Float16 *>(op.gpu.folded[op.rank].at(projection));
    int heads = q.cols / 256, rows = q.rows;
    auto input = prequant ? prequant : static_cast<_Float16 *>(op.arena.next(size_t(latent.rows) * 512 * 2));
    auto query = op.arena.next(size_t(rows) * heads * 512 * 2);
    auto values = op.arena.next(size_t(rows) * heads * 512 * 2);
    size_t length = size_t(rows) * heads * ((stride + 15) / 16 * 16);
    auto scores = static_cast<float *>(op.arena.next(length * 4));
    auto probs = static_cast<uint16_t *>(op.arena.next(length * 2));
    if (!prequant) {
        quant_latent<<<dim3(4, latent.rows), 32, 0, op.stream>>>(
            latent, static_cast<const uint16_t *>(op.param(projection + ".suh").p), const_cast<_Float16 *>(input), nullptr);
        checked(hipGetLastError());
    }
    checked(shelf_hy4_mla_absorbed_batch(q.p, folded, rotary.p, gate.p, sinks.p, sinks.type == io::SType::F32,
                                         indices, stride, input, query, values, scores, probs, out.p, rows, heads,
                                         op.stream, row_positions, sliding));
}
void attend_absorbed_sparse_batch(Ops &op, const std::string &projection, const _Float16 *input,
                                  const uint16_t *rotary, Mat q, Mat gate, const int *indices, int stride,
                                  int id_stride, const int *row_positions, const int *block_map, Param sinks,
                                  Mat out, int sparse_blocks, int block_rows, bool draft) {
    auto folded = static_cast<const _Float16 *>(op.gpu.folded[op.rank].at(projection));
    int heads = q.cols / 256, rows = sparse_blocks * block_rows;
    auto query = op.arena.next(size_t(rows) * heads * 512 * 2);
    auto values = op.arena.next(size_t(rows) * heads * 512 * 2);
    size_t length = size_t(rows) * heads * ((stride + 15) / 16 * 16);
    auto scores = static_cast<float *>(op.arena.next(length * 4));
    auto probs = static_cast<uint16_t *>(op.arena.next(length * 2));
    checked(shelf_hy4_mla_absorbed_sparse_batch(q.p, folded, rotary, gate.p, sinks.p, sinks.type == io::SType::F32,
                                                indices, stride, id_stride, input, query, values, scores, probs,
                                                out.p, sparse_blocks, block_rows, heads, op.stream, row_positions,
                                                block_map, draft));
}

}
