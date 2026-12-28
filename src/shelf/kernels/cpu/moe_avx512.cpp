#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include "moe_isa.h"

namespace shelf::cpu_moe::detail {
namespace {
using namespace shelf::quantization::exl3;

inline void hadamard_128_avx512(float* v) {
    __m512 r[8];
    for (int i = 0; i < 8; ++i) r[i] = _mm512_loadu_ps(v + i * 16);
    const __m512i p4 = _mm512_setr_epi32(4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11);
    const __m512i p8 = _mm512_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7);
    for (int i = 0; i < 8; ++i) {
        __m512 t = _mm512_permute_ps(r[i], 0b10110001);
        r[i] = _mm512_mask_sub_ps(_mm512_add_ps(r[i], t), 0xAAAA, t, r[i]);
    }
    for (int i = 0; i < 8; ++i) {
        __m512 t = _mm512_permute_ps(r[i], 0b01001110);
        r[i] = _mm512_mask_sub_ps(_mm512_add_ps(r[i], t), 0xCCCC, t, r[i]);
    }
    for (int i = 0; i < 8; ++i) {
        __m512 t = _mm512_permutexvar_ps(p4, r[i]);
        r[i] = _mm512_mask_sub_ps(_mm512_add_ps(r[i], t), 0xF0F0, t, r[i]);
    }
    for (int i = 0; i < 8; ++i) {
        __m512 t = _mm512_permutexvar_ps(p8, r[i]);
        r[i] = _mm512_mask_sub_ps(_mm512_add_ps(r[i], t), 0xFF00, t, r[i]);
    }
    for (int width = 1; width < 8; width *= 2)
        for (int base = 0; base < 8; base += 2 * width)
            for (int i = 0; i < width; ++i) {
                const __m512 a = r[base + i], b = r[base + width + i];
                r[base + i] = _mm512_add_ps(a, b);
                r[base + width + i] = _mm512_sub_ps(a, b);
            }
    for (int i = 0; i < 8; ++i) _mm512_storeu_ps(v + i * 16, r[i]);
}

inline __m512 bf16_512(__m512 x) {
    const auto bits = _mm512_castps_si512(x);
    const auto odd = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
    const auto rounded = _mm512_add_epi32(bits, _mm512_add_epi32(odd, _mm512_set1_epi32(0x7fff)));
    return _mm512_castsi512_ps(_mm512_and_si512(rounded, _mm512_set1_epi32(int(0xffff0000u))));
}

inline __m512 half16(const uint16_t* p) {
    return _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
}

void prepare_avx512(Matrix m, const float* input, Activation& act, bool hy4) {
    act.resize(m.k);
    const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
    const __m512 inv_sqrt = _mm512_set1_ps(kInvSqrt128);
    for (unsigned k = 0; k < m.k; k += 128) {
        alignas(64) float values[128];
        for (unsigned j = 0; j < 128; j += 16)
            _mm512_store_ps(values + j, _mm512_mul_ps(_mm512_loadu_ps(input + k + j), half16(m.suh + k + j)));
        hadamard_128_avx512(values);
        __m512 peak16 = _mm512_setzero_ps();
        for (unsigned j = 0; j < 128; j += 16) {
            const __m512 v = _mm512_mul_ps(_mm512_load_ps(values + j), inv_sqrt);
            _mm512_store_ps(values + j, v);
            peak16 = _mm512_max_ps(peak16, _mm512_and_ps(v, abs_mask));
        }
        const float scale = _mm512_reduce_max_ps(peak16) / 127.f;
        act.scales[k / 128] = scale;
        const __m512 inv = _mm512_set1_ps(scale > 0 ? 1.f / scale : 0.f);
        const __m512 divisor = _mm512_set1_ps(scale > 0 ? scale : 1.f);
        __m512i sum_x = _mm512_setzero_si512();
        for (unsigned j = 0; j < 128; j += 16) {
            const __m512 v = _mm512_load_ps(values + j);
            const __m512i q = _mm512_cvtps_epi32(hy4 ? _mm512_div_ps(v, divisor) : _mm512_mul_ps(v, inv));
            sum_x = _mm512_add_epi32(sum_x, q);
            const __m128i q8 = _mm512_cvtsepi32_epi8(q);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(act.packed.data() + (k + j) / 4), q8);
        }
        act.bias128[k / 128] = 128 * _mm512_reduce_add_epi32(sum_x);
    }
}

template <int rate_x2>
inline void unpack_tile_words(const uint32_t* tile, __m512i& cur01, __m512i& cur23) {
    if constexpr (rate_x2 == 8) {
        cur01 = _mm512_loadu_si512(tile);
        cur23 = _mm512_loadu_si512(tile + 16);
    } else if constexpr (rate_x2 == 7) {
        const __m512i raw01 = _mm512_loadu_si512(tile);
        const __m512i raw23 = _mm512_loadu_si512(tile + 12);
        const __m512i lo_idx01 = _mm512_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6, 7, 7, 8, 9, 10, 11, 12, 13);
        const __m512i hi_idx01 = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 6, 7, 8, 9, 10, 11, 12, 13, 13);
        const __m512i lo_idx23 = _mm512_setr_epi32(2, 2, 3, 4, 5, 6, 7, 8, 9, 9, 10, 11, 12, 13, 14, 15);
        const __m512i hi_idx23 = _mm512_setr_epi32(2, 3, 4, 5, 6, 7, 8, 8, 9, 10, 11, 12, 13, 14, 15, 15);
        const __m512i sll = _mm512_setr_epi32(32, 24, 20, 16, 12, 8, 4, 32, 32, 24, 20, 16, 12, 8, 4, 32);
        const __m512i srl = _mm512_setr_epi32(4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28, 0);
        const __m512i mask28 = _mm512_set1_epi32(0x0fffffff);
        cur01 = _mm512_and_si512(
            _mm512_or_si512(_mm512_sllv_epi32(_mm512_permutexvar_epi32(lo_idx01, raw01), sll),
                            _mm512_srlv_epi32(_mm512_permutexvar_epi32(hi_idx01, raw01), srl)),
            mask28);
        cur23 = _mm512_and_si512(
            _mm512_or_si512(_mm512_sllv_epi32(_mm512_permutexvar_epi32(lo_idx23, raw23), sll),
                            _mm512_srlv_epi32(_mm512_permutexvar_epi32(hi_idx23, raw23), srl)),
            mask28);
    } else {
        const __m512i raw01 = _mm512_loadu_si512(tile);
        const __m512i raw23 = _mm512_loadu_si512(tile + 8);
        alignas(64) static constexpr uint8_t kIdx01[64] = {
            1, 2, 3, 0,   6, 7, 0, 0,   11, 4, 5, 0,   8, 9, 10, 0,
            13, 14, 15, 0, 18, 19, 12, 0, 23, 16, 17, 0, 20, 21, 22, 0,
            25, 26, 27, 0, 30, 31, 24, 0, 35, 28, 29, 0, 32, 33, 34, 0,
            37, 38, 39, 0, 42, 43, 36, 0, 47, 40, 41, 0, 44, 45, 46, 0
        };
        alignas(64) static constexpr uint8_t kIdx23[64] = {
            17, 18, 19, 0, 22, 23, 16, 0, 27, 20, 21, 0, 24, 25, 26, 0,
            29, 30, 31, 0, 34, 35, 28, 0, 39, 32, 33, 0, 36, 37, 38, 0,
            41, 42, 43, 0, 46, 47, 40, 0, 51, 44, 45, 0, 48, 49, 50, 0,
            53, 54, 55, 0, 58, 59, 52, 0, 63, 56, 57, 0, 60, 61, 62, 0
        };
        constexpr __mmask64 kMask3Bytes = 0x7777777777777777ULL;
        cur01 = _mm512_maskz_permutexvar_epi8(kMask3Bytes, _mm512_load_si512(kIdx01), raw01);
        cur23 = _mm512_maskz_permutexvar_epi8(kMask3Bytes, _mm512_load_si512(kIdx23), raw23);
    }
}

template <int rate_x2, int index>
inline __m512i decode_u8(__m512i prev, __m512i cur, __m512i mask16, __m512i mult, __m512i ones8, __m512i three) {
    constexpr int shift = ((index + 1) * rate_x2) / 2;
    __m512i state = _mm512_srli_epi32(cur, 4 * rate_x2 - shift);
    if constexpr (shift < 16)
        state = _mm512_or_si512(state, _mm512_slli_epi32(prev, shift));
    const __m512i prod = _mm512_mullo_epi32(_mm512_and_si512(state, mask16), mult);
    const __m512i sum_p3 = _mm512_dpbusd_epi32(three, prod, ones8);
    return _mm512_srli_epi32(sum_p3, 2);
}

template <int rate_x2, int index>
inline __m512i pack_u8(__m512i prev, __m512i cur, __m512i mask16, __m512i mult, __m512i ones8, __m512i three) {
    const __m512i d0 = decode_u8<rate_x2, index + 0>(prev, cur, mask16, mult, ones8, three);
    const __m512i d1 = _mm512_slli_epi32(decode_u8<rate_x2, index + 1>(prev, cur, mask16, mult, ones8, three), 8);
    const __m512i d2 = _mm512_slli_epi32(decode_u8<rate_x2, index + 2>(prev, cur, mask16, mult, ones8, three), 16);
    const __m512i d3 = _mm512_slli_epi32(decode_u8<rate_x2, index + 3>(prev, cur, mask16, mult, ones8, three), 24);
    return _mm512_or_si512(_mm512_ternarylogic_epi32(d0, d1, d2, 0xFE), d3);
}

template <int rate_x2>
inline void prefetch_weights(const uint32_t* tile, const uint32_t* end) {
    constexpr unsigned words_per_128k = 128 / 16 * 4 * rate_x2;
    if (size_t(end - tile) < kPrefetchBytes / 4 + words_per_128k) return;
    const auto* ahead = reinterpret_cast<const char*>(tile + kPrefetchBytes / 4);
    for (unsigned offset = 0; offset < words_per_128k * 4; offset += 64)
        _mm_prefetch(ahead + offset, _MM_HINT_T0);
}

void finish_projection_avx512(Matrix m, unsigned rows, float* out, unsigned n, float* y, bool hy4) {
    const __m512 step = _mm512_set1_ps(hy4 ? kInvSqrt128 : kInvSqrt128 * kExl3Int8GridStep);
    const __m512 grid = _mm512_set1_ps(kExl3Int8GridStep);
    for (unsigned r = 0; r < rows; ++r) {
        float* yr = y + size_t(r) * 128;
        if (hy4) {
            for (unsigned j = 0; j < 128; j += 16)
                _mm512_storeu_ps(yr + j, _mm512_mul_ps(_mm512_loadu_ps(yr + j), grid));
        }
        hadamard_128_avx512(yr);
        for (unsigned j = 0; j < 128; j += 16)
            _mm512_storeu_ps(out + size_t(r) * m.n + n + j,
                             bf16_512(_mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(yr + j), step),
                                                    half16(m.svh + n + j))));
    }
}

template <int rate_x2, bool single>
void project_block_avx512(Matrix m, const Activation* x, unsigned rows, float* out, unsigned n, float* y, bool hy4) {
    const auto* end = reinterpret_cast<const uint32_t*>(m.tiles) + size_t(m.n) * m.k * rate_x2 / 64;
    const __m512i mask16 = _mm512_set1_epi32(65535);
    const __m512i mult = _mm512_set1_epi32(int(kExl3Mul24Multiplier));
    const __m512i ones8 = _mm512_set1_epi8(1);
    const __m512i three = _mm512_set1_epi32(3);

    for (unsigned nt = n / 16; nt < (n + 128) / 16; ++nt) {
        const auto* base = reinterpret_cast<const uint32_t*>(m.tiles) + size_t(nt) * (m.k / 16) * 4 * rate_x2;
        for (unsigned r0 = 0; r0 < rows; r0 += kRowGroup) {
            const unsigned rr = std::min(kRowGroup, rows - r0);
            const Activation* xr = x + r0;
            __m512 sum[8];
            for (unsigned r = 0; r < (single ? 1u : rr); ++r) sum[r] = _mm512_setzero_ps();
            const auto* tile = base;
            for (unsigned k = 0; k < m.k; k += 128) {
                if (r0 == 0) prefetch_weights<rate_x2>(tile, end);
                __m512i acc[8];
                for (unsigned r = 0; r < (single ? 1u : rr); ++r)
                    acc[r] = _mm512_set1_epi32(-xr[r].bias128[k / 128]);
                for (unsigned j = 0; j < 8; ++j, tile += 4 * rate_x2) {
                    __m512i cur01, cur23;
                    unpack_tile_words<rate_x2>(tile, cur01, cur23);
                    const __m512i prev01 = _mm512_alignr_epi32(cur01, cur23, 15);
                    const __m512i prev23 = _mm512_alignr_epi32(cur23, cur01, 15);
                    const __m512i u0 = pack_u8<rate_x2, 0>(prev01, cur01, mask16, mult, ones8, three);
                    const __m512i u1 = pack_u8<rate_x2, 4>(prev01, cur01, mask16, mult, ones8, three);
                    const __m512i u2 = pack_u8<rate_x2, 0>(prev23, cur23, mask16, mult, ones8, three);
                    const __m512i u3 = pack_u8<rate_x2, 4>(prev23, cur23, mask16, mult, ones8, three);
                    const unsigned xoff = (k + j * 16) / 4;
                    if constexpr (single) {
                        const uint32_t* xp = xr[0].packed.data() + xoff;
                        acc[0] = _mm512_dpbusd_epi32(acc[0], u0, _mm512_set1_epi32(int(xp[0])));
                        acc[0] = _mm512_dpbusd_epi32(acc[0], u1, _mm512_set1_epi32(int(xp[1])));
                        acc[0] = _mm512_dpbusd_epi32(acc[0], u2, _mm512_set1_epi32(int(xp[2])));
                        acc[0] = _mm512_dpbusd_epi32(acc[0], u3, _mm512_set1_epi32(int(xp[3])));
                    } else {
                        for (unsigned r = 0; r < rr; ++r) {
                            const uint32_t* xp = xr[r].packed.data() + xoff;
                            acc[r] = _mm512_dpbusd_epi32(acc[r], u0, _mm512_set1_epi32(int(xp[0])));
                            acc[r] = _mm512_dpbusd_epi32(acc[r], u1, _mm512_set1_epi32(int(xp[1])));
                            acc[r] = _mm512_dpbusd_epi32(acc[r], u2, _mm512_set1_epi32(int(xp[2])));
                            acc[r] = _mm512_dpbusd_epi32(acc[r], u3, _mm512_set1_epi32(int(xp[3])));
                        }
                    }
                }
                for (unsigned r = 0; r < (single ? 1u : rr); ++r)
                    sum[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[r]),
                                             _mm512_set1_ps(xr[r].scales[k / 128]), sum[r]);
            }
            for (unsigned r = 0; r < (single ? 1u : rr); ++r)
                _mm512_storeu_ps(y + size_t(r0 + r) * 128 + nt * 16 - n, sum[r]);
        }
    }
    finish_projection_avx512(m, rows, out, n, y, hy4);
}

template <int rate_x2>
void project_wide_avx512(Matrix m, const Activation* x, unsigned rows, float* out, unsigned n, float* y, bool hy4) {
    __m512i u[8][4];
    const auto* end = reinterpret_cast<const uint32_t*>(m.tiles) + size_t(m.n) * m.k * rate_x2 / 64;
    const __m512i mask16 = _mm512_set1_epi32(65535);
    const __m512i mult = _mm512_set1_epi32(int(kExl3Mul24Multiplier));
    const __m512i ones8 = _mm512_set1_epi8(1);
    const __m512i three = _mm512_set1_epi32(3);

    for (unsigned nt = n / 16; nt < (n + 128) / 16; ++nt) {
        const auto* tile = reinterpret_cast<const uint32_t*>(m.tiles) + size_t(nt) * (m.k / 16) * 4 * rate_x2;
        for (unsigned r = 0; r < rows; ++r)
            _mm512_storeu_ps(y + size_t(r) * 128 + nt * 16 - n, _mm512_setzero_ps());
        for (unsigned k = 0; k < m.k; k += 128) {
            prefetch_weights<rate_x2>(tile, end);
            for (unsigned j = 0; j < 8; ++j, tile += 4 * rate_x2) {
                __m512i cur01, cur23;
                unpack_tile_words<rate_x2>(tile, cur01, cur23);
                const __m512i prev01 = _mm512_alignr_epi32(cur01, cur23, 15);
                const __m512i prev23 = _mm512_alignr_epi32(cur23, cur01, 15);
                u[j][0] = pack_u8<rate_x2, 0>(prev01, cur01, mask16, mult, ones8, three);
                u[j][1] = pack_u8<rate_x2, 4>(prev01, cur01, mask16, mult, ones8, three);
                u[j][2] = pack_u8<rate_x2, 0>(prev23, cur23, mask16, mult, ones8, three);
                u[j][3] = pack_u8<rate_x2, 4>(prev23, cur23, mask16, mult, ones8, three);
            }
            for (unsigned r0 = 0; r0 < rows; r0 += kRowGroup) {
                const unsigned rr = std::min(kRowGroup, rows - r0);
                __m512i acc[8];
                for (unsigned row = 0; row < rr; ++row)
                    acc[row] = _mm512_set1_epi32(-x[r0 + row].bias128[k / 128]);
                for (unsigned j = 0; j < 8; ++j) {
                    const unsigned xoff = (k + j * 16) / 4;
                    for (unsigned row = 0; row < rr; ++row) {
                        const uint32_t* xp = x[r0 + row].packed.data() + xoff;
                        acc[row] = _mm512_dpbusd_epi32(acc[row], u[j][0], _mm512_set1_epi32(int(xp[0])));
                        acc[row] = _mm512_dpbusd_epi32(acc[row], u[j][1], _mm512_set1_epi32(int(xp[1])));
                        acc[row] = _mm512_dpbusd_epi32(acc[row], u[j][2], _mm512_set1_epi32(int(xp[2])));
                        acc[row] = _mm512_dpbusd_epi32(acc[row], u[j][3], _mm512_set1_epi32(int(xp[3])));
                    }
                }
                for (unsigned row = 0; row < rr; ++row) {
                    float* yp = y + size_t(r0 + row) * 128 + nt * 16 - n;
                    const __m512 scale = _mm512_set1_ps(x[r0 + row].scales[k / 128]);
                    _mm512_storeu_ps(yp, _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[row]), scale, _mm512_loadu_ps(yp)));
                }
            }
        }
    }
    finish_projection_avx512(m, rows, out, n, y, hy4);
}

void project_avx512(Matrix m, const Activation* x, unsigned rows, float* out, unsigned n, float* y, bool hy4) {
    const unsigned r = effective_rate_x2(m);
    if (r == 8) {
        if (rows == 1)
            project_block_avx512<8, true>(m, x, rows, out, n, y, hy4);
        else if (rows <= kRowGroup)
            project_block_avx512<8, false>(m, x, rows, out, n, y, hy4);
        else
            project_wide_avx512<8>(m, x, rows, out, n, y, hy4);
    } else if (r == 7) {
        if (rows == 1)
            project_block_avx512<7, true>(m, x, rows, out, n, y, hy4);
        else if (rows <= kRowGroup)
            project_block_avx512<7, false>(m, x, rows, out, n, y, hy4);
        else
            project_wide_avx512<7>(m, x, rows, out, n, y, hy4);
    } else {
        if (rows == 1)
            project_block_avx512<6, true>(m, x, rows, out, n, y, hy4);
        else if (rows <= kRowGroup)
            project_block_avx512<6, false>(m, x, rows, out, n, y, hy4);
        else
            project_wide_avx512<6>(m, x, rows, out, n, y, hy4);
    }
}

} // namespace

const IsaOps& get_avx512_ops() {
    static const IsaOps kOps{
        "avx512",
        &prepare_avx512,
        &project_avx512,
    };
    return kOps;
}

} // namespace shelf::cpu_moe::detail
