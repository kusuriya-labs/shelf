#include <shelf/quantization/mxfp8/mxfp8.h>

#include <shelf/quantization/codec/e4m3.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace shelf::quantization::mxfp8 {
namespace {

constexpr float kTwoPowNeg127 = 5.877471754111438e-39f;

uint32_t f32_to_bits(float value) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

float bits_to_f32(uint32_t bits) noexcept {
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

float bf16_bits_to_f32(uint16_t bits) noexcept {
    return bits_to_f32(static_cast<uint32_t>(bits) << 16u);
}

float pow2_neg_f32(uint32_t shift) noexcept {
    if (shift == 0u) return 1.0f;
    if (shift >= 127u) return 0.0f;
    return bits_to_f32(static_cast<uint32_t>(127u - shift) << 23u);
}

bool try_fold_e4m3_exact(uint8_t code, uint32_t shift, uint8_t& out_code) noexcept {
    if ((code & 0x7fu) == 0u) {
        out_code = code;
        return true;
    }
    if (shift == 0u) {
        out_code = code;
        return true;
    }
    if (shift > 15u) return false;
    const float orig = codec::e4m3_decode_f32(code);
    const float scaled = orig * pow2_neg_f32(shift);
    const uint8_t encoded = codec::e4m3_encode_u8(scaled);
    const float decoded = codec::e4m3_decode_f32(encoded);
    if (decoded != scaled) return false;
    out_code = encoded;
    return true;
}

}  // namespace

float e8m0_decode_f32(uint8_t byte) noexcept {
    if (byte == kMxfp8E8m0NanByte) return bits_to_f32(0x7FC00000u);
    if (byte == 0u) return kTwoPowNeg127;
    return bits_to_f32(static_cast<uint32_t>(byte) << 23u);
}

uint8_t e8m0_from_f32_scale(float scale) noexcept {
    if (std::isnan(scale)) return kMxfp8E8m0NanByte;
    if (scale <= 0.0f) return 0u;
    if (!std::isfinite(scale)) return 254u;
    const uint32_t bits = f32_to_bits(scale);
    if (bits <= 0x00400000u) return 0u;
    const uint32_t rounded = (bits + 0x7fffffu) & 0x7f800000u;
    const uint32_t exp_u = rounded >> 23u;
    if (exp_u >= 255u) return 254u;
    return static_cast<uint8_t>(exp_u);
}

uint8_t e8m0_scale_byte_from_amax(float amax) noexcept {
    if (std::isnan(amax)) return kMxfp8E8m0NanByte;
    const float a = std::fabs(amax);
    if (a == 0.0f) return 0u;
    if (!std::isfinite(a)) return 254u;
    return e8m0_from_f32_scale(a * (1.0f / kMxfp8E4m3Max));
}

void quantize_f32_to_mxfp8_g32(
    const float* src,
    uint64_t src_stride,
    uint64_t n,
    uint64_t k,
    uint64_t k_padded,
    const float* precomputed_qscales,
    uint64_t qscale_stride,
    uint8_t* codes,
    uint8_t* scales) noexcept {
    if (k_padded == 0u || k > k_padded || k_padded % kMxfp8GroupElements != 0u ||
        src_stride < k || n > SIZE_MAX / k_padded || (src_stride && n > SIZE_MAX / src_stride) ||
        (precomputed_qscales && (qscale_stride < k_padded / kMxfp8GroupElements || n > SIZE_MAX / qscale_stride))) return;
    const uint64_t num_groups = k_padded / kMxfp8GroupElements;
    if (codes != nullptr) std::memset(codes, 0, n * k_padded);
    if (scales != nullptr) std::memset(scales, 0, n * num_groups);
    if (src == nullptr || scales == nullptr) return;

    for (uint64_t row = 0u; row < n; ++row) {
        for (uint64_t g = 0u; g < num_groups; ++g) {
            const uint64_t begin = g * kMxfp8GroupElements;
            const uint64_t end = std::min(begin + kMxfp8GroupElements, k);
            float amax = 0.0f;
            for (uint64_t col = begin; col < end; ++col) {
                const float v = src[row * src_stride + col];
                if (std::isfinite(v)) {
                    const float av = std::fabs(v);
                    if (av > amax) amax = av;
                }
            }
            uint8_t sbyte = e8m0_scale_byte_from_amax(amax);
            if (precomputed_qscales != nullptr) {
                const float qsc = precomputed_qscales[row * qscale_stride + g];
                if (std::isfinite(qsc) && qsc > 0.0f) {
                    const uint8_t qbyte = e8m0_from_f32_scale(qsc);
                    if (qbyte > sbyte && qbyte != kMxfp8E8m0NanByte) {
                        sbyte = qbyte;
                    }
                }
            }
            scales[row * num_groups + g] = sbyte;
            const float sc = e8m0_decode_f32(sbyte);
            const float inv = (sc > 0.0f && amax > 0.0f) ? (1.0f / sc) : 0.0f;
            if (codes == nullptr) continue;
            for (uint64_t col = begin; col < begin + kMxfp8GroupElements; ++col) {
                const float v = col < k ? src[row * src_stride + col] : 0.0f;
                const float scaled = std::isfinite(v) ? (v * inv) : 0.0f;
                codes[row * k_padded + col] = codec::e4m3_encode_u8(scaled);
            }
        }
    }
}

void bf16_to_mxfp8_g32(
    const uint16_t* src_bf16_bits,
    uint64_t src_stride,
    uint64_t n,
    uint64_t k,
    uint64_t k_padded,
    const float* precomputed_qscales,
    uint64_t qscale_stride,
    uint8_t* codes,
    uint8_t* scales) noexcept {
    if (k_padded == 0u || k > k_padded || k_padded % kMxfp8GroupElements != 0u ||
        src_stride < k || n > SIZE_MAX / k_padded || (src_stride && n > SIZE_MAX / src_stride) ||
        (precomputed_qscales && (qscale_stride < k_padded / kMxfp8GroupElements || n > SIZE_MAX / qscale_stride))) return;
    const uint64_t num_groups = k_padded / kMxfp8GroupElements;
    if (codes != nullptr) std::memset(codes, 0, n * k_padded);
    if (scales != nullptr) std::memset(scales, 0, n * num_groups);
    if (src_bf16_bits == nullptr || scales == nullptr) return;

    for (uint64_t row = 0u; row < n; ++row) {
        for (uint64_t g = 0u; g < num_groups; ++g) {
            const uint64_t begin = g * kMxfp8GroupElements;
            const uint64_t end = std::min(begin + kMxfp8GroupElements, k);
            float amax = 0.0f;
            for (uint64_t col = begin; col < end; ++col) {
                const float v = bf16_bits_to_f32(src_bf16_bits[row * src_stride + col]);
                if (std::isfinite(v)) {
                    const float av = std::fabs(v);
                    if (av > amax) amax = av;
                }
            }
            uint8_t sbyte = e8m0_scale_byte_from_amax(amax);
            if (precomputed_qscales != nullptr) {
                const float qsc = precomputed_qscales[row * qscale_stride + g];
                if (std::isfinite(qsc) && qsc > 0.0f) {
                    const uint8_t qbyte = e8m0_from_f32_scale(qsc);
                    if (qbyte > sbyte && qbyte != kMxfp8E8m0NanByte) {
                        sbyte = qbyte;
                    }
                }
            }
            scales[row * num_groups + g] = sbyte;
            const float sc = e8m0_decode_f32(sbyte);
            const float inv = (sc > 0.0f && amax > 0.0f) ? (1.0f / sc) : 0.0f;
            if (codes == nullptr) continue;
            for (uint64_t col = begin; col < begin + kMxfp8GroupElements; ++col) {
                const float v = col < k ? bf16_bits_to_f32(src_bf16_bits[row * src_stride + col]) : 0.0f;
                const float scaled = std::isfinite(v) ? (v * inv) : 0.0f;
                codes[row * k_padded + col] = codec::e4m3_encode_u8(scaled);
            }
        }
    }
}

void dequantize_mxfp8_g32(
    const uint8_t* codes,
    const uint8_t* scales,
    uint64_t n,
    uint64_t k_padded,
    float* dst) noexcept {
    if (codes == nullptr || scales == nullptr || dst == nullptr) return;
    const uint64_t num_groups = k_padded / kMxfp8GroupElements;
    for (uint64_t row = 0u; row < n; ++row) {
        for (uint64_t g = 0u; g < num_groups; ++g) {
            const float sc = e8m0_decode_f32(scales[row * num_groups + g]);
            const uint64_t begin = g * kMxfp8GroupElements;
            for (uint64_t c = 0u; c < kMxfp8GroupElements; ++c) {
                dst[row * k_padded + begin + c] =
                    codec::e4m3_decode_f32(codes[row * k_padded + begin + c]) * sc;
            }
        }
    }
}

bool Mxfp8CanonicalView::validate() const noexcept {
    if (batch == 0u || n == 0u || padded_k == 0u) return false;
    if ((padded_k % kMxfp8GroupElements) != 0u) return false;
    if (codes == nullptr || scales == nullptr) return false;
    if (n > UINT32_MAX - (kMxfp8NativeOutputTile - 1u) || padded_k > UINT32_MAX ||
        batch > SIZE_MAX / padded_k / n) return false;
    const uint64_t total_rows = batch * n;
    if (codes_bytes != total_rows * padded_k) return false;
    if (scales_bytes != total_rows * (padded_k / kMxfp8GroupElements)) return false;
    return true;
}

bool Mxfp8NativeView::validate() const noexcept {
    if (batch == 0u || n == 0u || padded_k == 0u || codes == nullptr || scales == nullptr) {
        return false;
    }
    if ((padded_k % kMxfp8GroupElements) != 0u) return false;
    if (rows == 0u || (rows % kMxfp8NativeOutputTile) != 0u || rows < n) return false;
    if (rows > UINT32_MAX || padded_k > UINT32_MAX || batch > SIZE_MAX / padded_k / rows) return false;
    if (blocks != padded_k / kMxfp8GroupElements) return false;
    if (codes_row_stride_bytes != blocks * kMxfp8NativeBlockBytes) return false;
    if (scale_row_stride_bytes != blocks) return false;
    if (codes_bytes != batch * mxfp8_native_codes_batch_stride_bytes(
                                   static_cast<uint32_t>(rows), static_cast<uint32_t>(padded_k))) {
        return false;
    }
    if (scales_bytes != batch * n * blocks) return false;
    if (row_ref_exact && (row_ref == nullptr || row_ref_bytes != batch * n)) return false;
    return true;
}

Mxfp8NativeView Mxfp8NativeHost::view() const noexcept {
    Mxfp8NativeView v{};
    v.row_ref_exact = row_ref_exact;
    v.batch = batch;
    v.rows = rows;
    v.n = n;
    v.padded_k = padded_k;
    v.blocks = blocks;
    v.codes_row_stride_bytes = codes_row_stride_bytes;
    v.scale_row_stride_bytes = scale_row_stride_bytes;
    v.codes = codes.data();
    v.codes_bytes = codes.size();
    v.scales = scales.data();
    v.scales_bytes = scales.size();
    v.row_ref = row_ref.data();
    v.row_ref_bytes = row_ref.size();
    return v;
}

bool preshuffle_mxfp8_native(const Mxfp8CanonicalView& v, Mxfp8NativeHost& out) {
    if (!v.validate()) return false;
    const uint64_t n = v.n;
    const uint64_t kp = v.padded_k;
    const uint64_t nb = kp / kMxfp8GroupElements;
    const uint64_t tiles = (n + kMxfp8NativeOutputTile - 1u) / kMxfp8NativeOutputTile;

    if (v.batch > SIZE_MAX / kp / (tiles * kMxfp8NativeOutputTile)) return false;
    out.batch = v.batch;
    out.n = n;
    out.padded_k = kp;
    out.blocks = nb;
    out.rows = tiles * kMxfp8NativeOutputTile;
    out.codes_row_stride_bytes = nb * kMxfp8NativeBlockBytes;
    out.scale_row_stride_bytes = nb;
    out.codes.assign(out.batch * tiles * nb * kMxfp8NativeBlockBytes, 0u);
    out.scales.assign(v.scales, v.scales + v.scales_bytes);
    out.row_ref.assign(out.batch * n, 0u);
    out.row_ref_exact = true;

    for (uint64_t b = 0u; b < out.batch; ++b) {
        const uint8_t* src_codes = v.codes + b * n * kp;
        const uint8_t* src_scales = v.scales + b * n * nb;
        for (uint64_t r = 0u; r < n; ++r) {
            uint8_t ref = 0u;
            bool any_nonzero = false;
            for (uint64_t ib = 0u; ib < nb; ++ib) {
                const uint8_t sb = src_scales[r * nb + ib];
                if (sb == kMxfp8E8m0NanByte) {
                    out.row_ref_exact = false;
                    continue;
                }
                bool block_nonzero = false;
                const uint8_t* blk = src_codes + r * kp + ib * kMxfp8GroupElements;
                for (uint32_t j = 0u; j < kMxfp8GroupElements; ++j) {
                    if ((blk[j] & 0x7fu) != 0u) {
                        block_nonzero = true;
                        break;
                    }
                }
                if (block_nonzero) {
                    if (!any_nonzero || sb > ref) ref = sb;
                    any_nonzero = true;
                }
            }
            out.row_ref[b * n + r] = ref;
            if (!out.row_ref_exact || !any_nonzero) continue;
            for (uint64_t ib = 0u; ib < nb && out.row_ref_exact; ++ib) {
                const uint8_t sb = src_scales[r * nb + ib];
                const uint32_t shift = sb <= ref ? static_cast<uint32_t>(ref - sb) : 255u;
                const uint8_t* blk = src_codes + r * kp + ib * kMxfp8GroupElements;
                for (uint32_t j = 0u; j < kMxfp8GroupElements; ++j) {
                    uint8_t folded = 0u;
                    if (!try_fold_e4m3_exact(blk[j], shift, folded)) {
                        out.row_ref_exact = false;
                        break;
                    }
                }
            }
        }
    }

    for (uint64_t b = 0u; b < out.batch; ++b) {
        const uint8_t* src_codes = v.codes + b * n * kp;
        const uint8_t* src_scales = v.scales + b * n * nb;
        uint8_t* dst = out.codes.data() + b * tiles * nb * kMxfp8NativeBlockBytes;
        for (uint64_t t = 0u; t < tiles; ++t) {
            for (uint64_t ib = 0u; ib < nb; ++ib) {
                uint8_t* block = dst + (t * nb + ib) * kMxfp8NativeBlockBytes;
                for (uint32_t ol = 0u; ol < kMxfp8NativeOutputTile; ++ol) {
                    const uint64_t row = t * kMxfp8NativeOutputTile + ol;
                    if (row >= n) continue;
                    const uint8_t* sblk = src_codes + row * kp + ib * kMxfp8GroupElements;
                    const uint8_t ref = out.row_ref[b * n + row];
                    const uint8_t sb = src_scales[row * nb + ib];
                    const uint32_t shift = (out.row_ref_exact && sb <= ref)
                        ? static_cast<uint32_t>(ref - sb)
                        : 0u;
                    for (uint32_t k = 0u; k < kMxfp8GroupElements; ++k) {
                        uint8_t code = sblk[k];
                        if (out.row_ref_exact) {
                            uint8_t folded = 0u;
                            (void)try_fold_e4m3_exact(code, shift, folded);
                            code = folded;
                        }
                        block[mxfp8_native_offset(ol, k)] = code;
                    }
                }
            }
        }
    }
    return out.view().validate();
}

void dequantize_mxfp8_native(const Mxfp8NativeView& v, float* dst) noexcept {
    if (!v.validate() || dst == nullptr) return;
    const uint64_t tiles = v.rows / kMxfp8NativeOutputTile;
    for (uint64_t b = 0u; b < v.batch; ++b) {
        const uint8_t* base_codes = v.codes + b * tiles * v.blocks * kMxfp8NativeBlockBytes;
        const uint8_t* base_scales = v.scales + b * v.n * v.blocks;
        const uint8_t* base_ref = (v.row_ref_exact && v.row_ref != nullptr)
            ? (v.row_ref + b * v.n)
            : nullptr;
        float* out = dst + b * v.n * v.padded_k;
        for (uint64_t r = 0u; r < v.n; ++r) {
            const uint64_t t = r / kMxfp8NativeOutputTile;
            const uint32_t ol = static_cast<uint32_t>(r % kMxfp8NativeOutputTile);
            for (uint64_t ib = 0u; ib < v.blocks; ++ib) {
                const uint8_t* block = base_codes + (t * v.blocks + ib) * kMxfp8NativeBlockBytes;
                const float sc = base_ref != nullptr
                    ? e8m0_decode_f32(base_ref[r])
                    : e8m0_decode_f32(base_scales[r * v.blocks + ib]);
                for (uint32_t k = 0u; k < kMxfp8GroupElements; ++k) {
                    const uint8_t code = block[mxfp8_native_offset(ol, k)];
                    out[r * v.padded_k + ib * kMxfp8GroupElements + k] =
                        codec::e4m3_decode_f32(code) * sc;
                }
            }
        }
    }
}

void reference_matmul_mxfp8_f32(
    const float* x,
    uint64_t rows,
    uint64_t k,
    const Mxfp8NativeView& w,
    float* y) noexcept {
    if (x == nullptr || y == nullptr || !w.validate() || w.batch != 1u || k > w.padded_k ||
        w.n > SIZE_MAX / sizeof(float) / w.padded_k || rows > SIZE_MAX / sizeof(float) / std::max(k, w.n)) return;
    std::vector<float> w_f32(w.n * w.padded_k, 0.0f);
    dequantize_mxfp8_native(w, w_f32.data());
    for (uint64_t r = 0u; r < rows; ++r) {
        const float* xr = x + r * k;
        float* yr = y + r * w.n;
        for (uint64_t o = 0u; o < w.n; ++o) {
            const float* wo = w_f32.data() + o * w.padded_k;
            float acc = 0.0f;
            for (uint64_t c = 0u; c < k; ++c) {
                acc += xr[c] * wo[c];
            }
            yr[o] = acc;
        }
    }
}

}  // namespace shelf::quantization::mxfp8
