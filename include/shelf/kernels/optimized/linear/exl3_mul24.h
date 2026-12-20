#pragma once
#include <shelf/quantization/exl3/exl3_int8.h>

#include <shelf/kernels/optimized/linear/exl3_family/types.h>

namespace shelf::kernel {

// Prefill rows that keep their per-group activation scales are at most this many per batch (about 1/8 of the rows).
inline constexpr std::size_t exl3_mul24_flag_cap(std::size_t rows) noexcept {
    return (((rows + 7u) / 8u) + 15u) & ~std::size_t{15u};
}

// EXL3-MUL24 linear (rocm_exl3 doc/exl3_int8.md): y = svh * H128( S_FIX * (Q . quant(H128(suh * x))) )
// split into three launches that share one workspace.
//
// 1. rotate_quantize: x (bf16 [rows][input_row_stride]) -> int8 codes [rows][code_row_stride]
//    and one F32 scale per (row, 128-K block): H128 on every K block of suh * x, then
//    scale = amax / 127, code = round-half-even(v / scale) in [-128, 127].
// 2. gemm: yprime (F32 [rows][n]) = S_FIX * sum_g scale[row][g] * (codes . q)[g], with the int8 WMMA
//    accumulating each 128-K group exactly in int32. q is decoded from the resident EXL3 trellis
//    (uint16 [N/16][K/16][16 * bits], tiles in n-major order) on every read; no int8 weight matrix exists in memory.
//    The activation codes are in natural K order (the tile order of the trellis is handled inside the kernel).
// 3. rotate_out: out = H128(sum over the K splits of yprime) * svh, per 128-wide output block.

hipError_t launch_exl3_mul24_gemm(
    const int8_t* codes,
    const float* scales,
    uint32_t code_row_stride_bytes,
    uint32_t scale_row_stride_bytes,
    const uint16_t* trellis,
    uint32_t bits,
    float* yprime,
    uint32_t rows,
    uint32_t n,
    uint32_t k,
    uint32_t splits,
    hipStream_t stream,
    const uint32_t* active_rows = nullptr, bool half = false,
    const ::shelf::quantization::exl3::RateBlock* row_blocks = nullptr);

hipError_t launch_exl3_mul24_fused_linear(
    const uint16_t* input, uint32_t input_row_stride,
    const uint16_t* suh, const uint16_t* svh,
    const uint16_t* trellis, void* out, uint32_t out_row_stride,
    uint32_t rows, uint32_t n, uint32_t k, uint32_t bits, hipStream_t stream);

// K splits for the fused gemm (rows <= 64; 1 above): each split writes its own yprime slice, so yprime must hold
// splits * rows * n floats (scratch_rows is the capacity in rows). Chosen so the grid fills the wave slots. The count is
// the same for every row count of 1..64 (it is clamped down only when splits * rows exceeds the scratch capacity), so a
// row's K-sum order does not depend on how many rows are batched.
uint32_t exl3_mul24_gemm_splits(uint32_t rows, uint32_t n, uint32_t k, uint32_t scratch_rows,
                                uint32_t bits = 0u);

hipError_t launch_exl3_mul24_rotate_out(
    const float* yprime,
    const uint16_t* svh,
    void* out,
    Exl3OutputDType out_dtype,
    uint32_t rows,
    uint32_t n,
    uint32_t out_row_stride,
    uint32_t splits,
    hipStream_t stream);

//   rotate_quantize -> rowscale -> recon (trellis -> int8 [n][k]) -> int8 GEMM (+ fused per-group GEMM for a few
//   rows) -> rotate_out_i32.
// rowscale re-rounds the per-group codes onto one scale per row (the max group scale, rowscale[row]). A row where one
// group holds more than `share` of the scale energy (max_g s_g^2 > share * sum_g s_g^2; a massive-activation token,
// whose other groups would lose most of their resolution) keeps its group codes: it gets a slot (slots[row] >= 0, at most `cap` of them, in row order), its codes and scales are copied to
// codes_f / scales_f (row stride = the same strides), and *count = the number of slots. slots[row] = -1 otherwise.
hipError_t launch_exl3_mul24_rowscale(
    int8_t* codes, const float* scales, float* rowscale, int32_t* slots, uint32_t* count, int8_t* codes_f,
    float* scales_f, uint32_t rows, uint32_t cap, uint32_t k, uint32_t code_row_stride_bytes,
    uint32_t scale_row_stride_bytes, float share, hipStream_t stream);

hipError_t launch_exl3_mul24_recon(
    const uint16_t* trellis, uint32_t bits, int8_t* dense, uint32_t n, uint32_t k, hipStream_t stream);

// Same decode, written for launch_exl3_mul24_prefill_super64: per (n tile, 64-K
// supertile) 1 KiB, a lane's 32 bytes are its four k16 fragments.
hipError_t launch_exl3_mul24_recon_super64(const uint16_t* trellis, uint32_t bits, int8_t* dense,
                                          uint32_t n, uint32_t k, hipStream_t stream);

// Prefill dense INT8 GEMM: C_int32[rows][n] = codes[rows][k] * weights[n][k]^T,
// weights in the super64 plane. n must be a multiple of 256 and k of 64.
hipError_t launch_exl3_mul24_prefill_super64(
    const int8_t* codes, const int8_t* weights_super64, int32_t* yprime,
    uint32_t rows, uint32_t n, uint32_t k, hipStream_t stream);

// Same tile with the rotate-out epilogue (rowscale, H128, svh, BF16 store), so
// the int32 accumulator is never written. Rows with slots[m] >= 0 are skipped
// and must be written by launch_exl3_mul24_rotate_out_i32_flagged.
hipError_t launch_exl3_mul24_prefill_super64_fused(
    const int8_t* codes, const int8_t* weights_super64, const float* rowscale,
    const int32_t* slots, const uint16_t* svh, void* out, uint32_t out_row_stride,
    uint32_t rows, uint32_t n, uint32_t k, hipStream_t stream);

hipError_t launch_exl3_mul24_recon_wmma(
    const uint16_t* trellis, uint32_t bits, int8_t* dense, uint32_t n, uint32_t k, hipStream_t stream, bool input_k_major = false);

hipError_t launch_exl3_mul24_prefill_super64_gemmd(
    const int8_t* codes, uint32_t code_stride, const uint16_t* trellis, uint32_t bits,
    int8_t* weights_dense, uint32_t* ctl, const float* rowscale, const int32_t* slots,
    const uint16_t* svh, void* out, uint32_t out_row_stride, uint32_t rows, uint32_t n,
    uint32_t k, hipStream_t stream);

hipError_t launch_exl3_mul24_prefill_8a8_rb32_gemmd(
    const int8_t* codes, const float* scales, uint32_t code_stride, uint32_t scale_stride_bytes,
    const uint16_t* trellis, uint32_t bits, int8_t* weights_dense, uint32_t* ctl,
    const uint16_t* svh, void* out, uint32_t out_row_stride, uint32_t rows, uint32_t n,
    uint32_t k, hipStream_t stream, bool split_cols = false, bool half = false,
    const ::shelf::quantization::exl3::RateBlock* row_blocks = nullptr,
    void* peer_out = nullptr, bool out_f32 = false, uint64_t dense_bytes = 0u);


// (128 output columns each).

}  // namespace shelf::kernel
