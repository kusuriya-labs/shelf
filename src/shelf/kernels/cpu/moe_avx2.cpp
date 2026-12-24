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

inline void hadamard_128_avx2(float* v) {
    __m256 r[16];
    for (int i = 0; i < 16; ++i)
        r[i] = _mm256_loadu_ps(v + i * 8);
    for (int i = 0; i < 16; ++i) {
        const __m256 t = _mm256_permute_ps(r[i], 0b10110001);
        r[i] = _mm256_blend_ps(_mm256_add_ps(r[i], t), _mm256_sub_ps(t, r[i]), 0b10101010);
    }
    for (int i = 0; i < 16; ++i) {
        const __m256 t = _mm256_permute_ps(r[i], 0b01001110);
        r[i] = _mm256_blend_ps(_mm256_add_ps(r[i], t), _mm256_sub_ps(t, r[i]), 0b11001100);
    }
    for (int i = 0; i < 16; ++i) {
        const __m256 t = _mm256_permute2f128_ps(r[i], r[i], 0x01);
        r[i] = _mm256_blend_ps(_mm256_add_ps(r[i], t), _mm256_sub_ps(t, r[i]), 0b11110000);
    }
    for (int width = 1; width < 16; width *= 2) {
        for (int base = 0; base < 16; base += 2 * width) {
            for (int i = 0; i < width; ++i) {
                const __m256 a = r[base + i];
                const __m256 b = r[base + width + i];
                r[base + i] = _mm256_add_ps(a, b);
                r[base + width + i] = _mm256_sub_ps(a, b);
            }
        }
    }
    for (int i = 0; i < 16; ++i)
        _mm256_storeu_ps(v + i * 8, r[i]);
}

float bf16(float x) {
    auto bits = std::bit_cast<uint32_t>(x);
    return std::bit_cast<float>((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000u);
}

inline __m256 bf16(__m256 x) {
    const auto bits = _mm256_castps_si256(x);
    const auto odd = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    const auto rounded = _mm256_add_epi32(bits, _mm256_add_epi32(odd, _mm256_set1_epi32(0x7fff)));
    return _mm256_castsi256_ps(_mm256_and_si256(rounded, _mm256_set1_epi32(int(0xffff0000u))));
}

inline __m256 half8(const uint16_t* p) {
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}


Matrix select(Matrix m, unsigned expert) {
    const unsigned r = effective_rate_x2(m);
    m.tiles += size_t(expert) * m.n * m.k * r / 32;
    m.suh += size_t(expert) * m.k;
    m.svh += size_t(expert) * m.n;
    return m;
}

void prepare_avx2(Matrix m, const float* input, Activation& act, bool hy4) {
    act.resize(m.k);
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    for (unsigned k = 0; k < m.k; k += 128) {
        alignas(32) float values[128];
        for (unsigned j = 0; j < 128; j += 8)
            _mm256_store_ps(values + j, _mm256_mul_ps(_mm256_loadu_ps(input + k + j), half8(m.suh + k + j)));
        hadamard_128_avx2(values);
        __m256 peak8 = _mm256_setzero_ps();
        for (unsigned j = 0; j < 128; j += 8) {
            const __m256 v = _mm256_mul_ps(_mm256_load_ps(values + j), _mm256_set1_ps(kInvSqrt128));
            _mm256_store_ps(values + j, v);
            peak8 = _mm256_max_ps(peak8, _mm256_and_ps(v, abs_mask));
        }
        __m128 peak4 = _mm_max_ps(_mm256_castps256_ps128(peak8), _mm256_extractf128_ps(peak8, 1));
        peak4 = _mm_max_ps(peak4, _mm_movehl_ps(peak4, peak4));
        peak4 = _mm_max_ss(peak4, _mm_shuffle_ps(peak4, peak4, 1));
        const float scale = _mm_cvtss_f32(peak4) / 127.f;
        act.scales[k / 128] = scale;
        const auto inv = _mm_set1_ps(scale > 0 ? 1.f / scale : 0.f);
        const auto divisor = _mm_set1_ps(scale > 0 ? scale : 1.f);
        for (int j = 0; j < 128; j += 4) {
            const auto v = _mm_load_ps(values + j);
            auto q = _mm_cvtps_epi32(hy4 ? _mm_div_ps(v, divisor) : _mm_mul_ps(v, inv));
            auto q16 = _mm_packs_epi32(q, q);
            act.packed[(k + j) / 4] = _mm_cvtsi128_si32(_mm_packs_epi16(q16, q16));
        }
    }
}

template <int rate_x2, int half> inline __m256i words(const uint32_t* tile) {
    if constexpr (rate_x2 == 8)
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile + half * 8));
    else if constexpr (rate_x2 == 7) {
        constexpr int base = half * 7;
        __m256i lo = _mm256_i32gather_epi32(
            reinterpret_cast<const int*>(tile),
            _mm256_setr_epi32(base, base, base + 1, base + 2, base + 3, base + 4, base + 5, base + 6), 4);
        __m256i hi = _mm256_i32gather_epi32(
            reinterpret_cast<const int*>(tile),
            _mm256_setr_epi32(base, base + 1, base + 2, base + 3, base + 4, base + 5, base + 6, base + 6), 4);
        return _mm256_and_si256(
            _mm256_or_si256(
                _mm256_sllv_epi32(lo, _mm256_setr_epi32(32, 24, 20, 16, 12, 8, 4, 32)),
                _mm256_srlv_epi32(hi, _mm256_setr_epi32(4, 8, 12, 16, 20, 24, 28, 0))),
            _mm256_set1_epi32(0x0fffffff));
    } else {
        constexpr int base = half * 6;
        __m256i lo = _mm256_i32gather_epi32(
            reinterpret_cast<const int*>(tile),
            _mm256_setr_epi32(base, base, base + 1, base + 2, base + 3, base + 3, base + 4, base + 5), 4);
        __m256i hi = _mm256_i32gather_epi32(reinterpret_cast<const int*>(tile),
                                            _mm256_setr_epi32(base + 1, base + 1, base + 2, base + 3,
                                                              base + 4, base + 4, base + 5, (base + 6) % 24),
                                            4);
        return _mm256_and_si256(
            _mm256_or_si256(
                _mm256_blend_epi32(_mm256_sllv_epi32(lo, _mm256_setr_epi32(0, 16, 8, 0, 0, 16, 8, 0)),
                                   _mm256_srli_epi32(lo, 8), 0x11),
                _mm256_srlv_epi32(hi, _mm256_setr_epi32(32, 16, 24, 32, 32, 16, 24, 32))),
            _mm256_set1_epi32(0xffffff));
    }
}

template <int rate_x2, int index> inline __m256i decode(__m256i prev, __m256i cur) {
    constexpr int shift = ((index + 1) * rate_x2) / 2;
    auto state = _mm256_srli_epi32(cur, 4 * rate_x2 - shift);
    if constexpr (shift < 16)
        state = _mm256_or_si256(state, _mm256_slli_epi32(prev, shift));
    auto prod = _mm256_mullo_epi32(_mm256_and_si256(state, _mm256_set1_epi32(65535)),
                                   _mm256_set1_epi32(kExl3Mul24Multiplier));
    auto sum = _mm256_madd_epi16(_mm256_maddubs_epi16(prod, _mm256_set1_epi8(1)), _mm256_set1_epi16(1));
    return _mm256_and_si256(_mm256_srai_epi32(_mm256_sub_epi32(sum, _mm256_set1_epi32(509)), 2),
                            _mm256_set1_epi32(255));
}

template <int bits, int index> inline __m256i pack_weights(__m256i prev, __m256i cur) {
    return _mm256_or_si256(_mm256_or_si256(decode<bits, index>(prev, cur),
                                           _mm256_slli_epi32(decode<bits, index + 1>(prev, cur), 8)),
                           _mm256_or_si256(_mm256_slli_epi32(decode<bits, index + 2>(prev, cur), 16),
                                           _mm256_slli_epi32(decode<bits, index + 3>(prev, cur), 24)));
}

template <int bits, int half> inline void weights_half(const uint32_t* tile, __m256i& q0, __m256i& q1) {
    const auto curr = words<bits, half>(tile);
    const auto last = words<bits, (half + 3) % 4>(tile);
    const auto prev =
        _mm256_blend_epi32(_mm256_permutevar8x32_epi32(curr, _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6)),
                           _mm256_permutevar8x32_epi32(last, _mm256_set1_epi32(7)), 1);
    q0 = pack_weights<bits, 0>(prev, curr);
    q1 = pack_weights<bits, 4>(prev, curr);
}

// q+128 の符号なし化は maddubs の int16 飽和で GPU との厳密一致が崩れるため、|w|・sign(x,w) の形を維持する。
inline __m256i dot4(__m256i a0, __m256i q0, __m256i a1, __m256i q1, const uint32_t* x) {
    const auto ones = _mm256_set1_epi16(1);
    const auto d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(a0, _mm256_sign_epi8(_mm256_set1_epi32(x[0]), q0)), ones);
    const auto d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(a1, _mm256_sign_epi8(_mm256_set1_epi32(x[1]), q1)), ones);
    return _mm256_add_epi32(d0, d1);
}

template <int bits, int half, bool single>
inline void dot_half(const uint32_t* tile, unsigned k, const Activation* x, int rows, __m256i (&acc)[8][2]) {
    __m256i q0, q1;
    weights_half<bits, half>(tile, q0, q1);
    const auto a0 = _mm256_abs_epi8(q0), a1 = _mm256_abs_epi8(q1);
    for (int row = 0; row < (single ? 1 : rows); ++row)
        acc[row][half % 2] = _mm256_add_epi32(
            acc[row][half % 2], dot4(a0, q0, a1, q1, x[row].packed.data() + k / 4 + half / 2 * 2));
}

template <int rate_x2>
inline void prefetch_weights(const uint32_t* tile, const uint32_t* end) {
    constexpr unsigned words = 128 / 16 * 4 * rate_x2;
    if (size_t(end - tile) < kPrefetchBytes / 4 + words) return;
    const auto* ahead = reinterpret_cast<const char*>(tile + kPrefetchBytes / 4);
    for (unsigned offset = 0; offset < words * 4; offset += 64)
        _mm_prefetch(ahead + offset, _MM_HINT_T0);
}

void finish_projection(Matrix m, unsigned rows, float* out, unsigned n, float* y, bool hy4) {
    const __m256 step = _mm256_set1_ps(hy4 ? kInvSqrt128 : kInvSqrt128 * kExl3Int8GridStep);
    for (unsigned r = 0; r < rows; ++r) {
        float* yr = y + size_t(r) * 128;
        if (hy4) {
            for (unsigned j = 0; j < 128; j += 8)
                _mm256_storeu_ps(yr + j, _mm256_mul_ps(_mm256_loadu_ps(yr + j), _mm256_set1_ps(kExl3Int8GridStep)));
        }
        hadamard_128_avx2(yr);
        for (int j = 0; j < 128; j += 8)
            _mm256_storeu_ps(out + size_t(r) * m.n + n + j,
                             bf16(_mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(yr + j), step), half8(m.svh + n + j))));
    }
}

// 1 タスク = 1 エキスパート × 出力 128 列。16 列タイル（4bit で 20 KiB）を L1 に置いたまま全行グループへ再利用する。
template <int rate_x2, bool single>
void project_block(Matrix m, const Activation* x, unsigned rows, float* out, unsigned n, float* y, bool hy4) {
    const auto* end = reinterpret_cast<const uint32_t*>(m.tiles) + size_t(m.n) * m.k * rate_x2 / 64;
    for (unsigned nt = n / 16; nt < (n + 128) / 16; ++nt) {
        const auto* base = reinterpret_cast<const uint32_t*>(m.tiles) + size_t(nt) * (m.k / 16) * 4 * rate_x2;
        for (unsigned r0 = 0; r0 < rows; r0 += kRowGroup) {
            const unsigned rr = std::min(kRowGroup, rows - r0);
            const Activation* xr = x + r0;
            __m256 sum[8][2]{};
            const auto* tile = base;
            for (unsigned k = 0; k < m.k; k += 128) {
                // 4 KiB ページ境界でハードウェアプリフェッチが止まるため、4 KiB 先の重みを明示的に先読みする。
                if (r0 == 0) prefetch_weights<rate_x2>(tile, end);
                __m256i acc[8][2]{};
                for (unsigned j = 0; j < 128; j += 16, tile += 4 * rate_x2) {
                    dot_half<rate_x2, 0, single>(tile, k + j, xr, rr, acc);
                    dot_half<rate_x2, 1, single>(tile, k + j, xr, rr, acc);
                    dot_half<rate_x2, 2, single>(tile, k + j, xr, rr, acc);
                    dot_half<rate_x2, 3, single>(tile, k + j, xr, rr, acc);
                }
                for (unsigned r = 0; r < (single ? 1 : rr); ++r)
                    for (int h = 0; h < 2; ++h)
                        sum[r][h] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[r][h]),
                                                    _mm256_set1_ps(xr[r].scales[k / 128]), sum[r][h]);
            }
            for (unsigned r = 0; r < (single ? 1 : rr); ++r)
                for (int h = 0; h < 2; ++h)
                    _mm256_storeu_ps(y + size_t(r0 + r) * 128 + nt * 16 - n + h * 8, sum[r][h]);
        }
    }
    finish_projection(m, rows, out, n, y, hy4);
}

// 9 行以上のバッチは 16 列 × 128 K の重みを 1 回だけ復号して L1 に置き、全行グループで再利用する。
template <int rate_x2>
void project_wide(Matrix m, const Activation* x, unsigned rows, float* out, unsigned n, float* y, bool hy4) {
    __m256i q[8][4][2], a[8][4][2];
    const auto* end = reinterpret_cast<const uint32_t*>(m.tiles) + size_t(m.n) * m.k * rate_x2 / 64;
    for (unsigned nt = n / 16; nt < (n + 128) / 16; ++nt) {
        const auto* tile = reinterpret_cast<const uint32_t*>(m.tiles) + size_t(nt) * (m.k / 16) * 4 * rate_x2;
        for (unsigned r = 0; r < rows; ++r)
            for (int h = 0; h < 16; h += 8)
                _mm256_storeu_ps(y + size_t(r) * 128 + nt * 16 - n + h, _mm256_setzero_ps());
        for (unsigned k = 0; k < m.k; k += 128) {
            prefetch_weights<rate_x2>(tile, end);
            for (int j = 0; j < 8; ++j, tile += 4 * rate_x2) {
                weights_half<rate_x2, 0>(tile, q[j][0][0], q[j][0][1]);
                weights_half<rate_x2, 1>(tile, q[j][1][0], q[j][1][1]);
                weights_half<rate_x2, 2>(tile, q[j][2][0], q[j][2][1]);
                weights_half<rate_x2, 3>(tile, q[j][3][0], q[j][3][1]);
                for (int h = 0; h < 4; ++h)
                    for (int i = 0; i < 2; ++i)
                        a[j][h][i] = _mm256_abs_epi8(q[j][h][i]);
            }
            for (unsigned r0 = 0; r0 < rows; r0 += kRowGroup) {
                const unsigned rr = std::min(kRowGroup, rows - r0);
                __m256i acc[8][2]{};
                for (int j = 0; j < 8; ++j)
                    for (int h = 0; h < 4; ++h)
                        for (unsigned row = 0; row < rr; ++row)
                            acc[row][h % 2] = _mm256_add_epi32(
                                acc[row][h % 2],
                                dot4(a[j][h][0], q[j][h][0], a[j][h][1], q[j][h][1],
                                     x[r0 + row].packed.data() + (k + j * 16) / 4 + h / 2 * 2));
                for (unsigned row = 0; row < rr; ++row) {
                    float* yp = y + size_t(r0 + row) * 128 + nt * 16 - n;
                    const __m256 scale = _mm256_set1_ps(x[r0 + row].scales[k / 128]);
                    for (int h = 0; h < 2; ++h)
                        _mm256_storeu_ps(yp + h * 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[row][h]), scale,
                                                                     _mm256_loadu_ps(yp + h * 8)));
                }
            }
        }
    }
    finish_projection(m, rows, out, n, y, hy4);
}

void project(Matrix m, const Activation* x, unsigned rows, float* out, unsigned n, float* y, bool hy4) {
    const unsigned r = effective_rate_x2(m);
    if (r == 8) {
        if (rows == 1)
            project_block<8, true>(m, x, rows, out, n, y, hy4);
        else if (rows <= kRowGroup)
            project_block<8, false>(m, x, rows, out, n, y, hy4);
        else
            project_wide<8>(m, x, rows, out, n, y, hy4);
    } else if (r == 7) {
        if (rows == 1)
            project_block<7, true>(m, x, rows, out, n, y, hy4);
        else if (rows <= kRowGroup)
            project_block<7, false>(m, x, rows, out, n, y, hy4);
        else
            project_wide<7>(m, x, rows, out, n, y, hy4);
    } else {
        if (rows == 1)
            project_block<6, true>(m, x, rows, out, n, y, hy4);
        else if (rows <= kRowGroup)
            project_block<6, false>(m, x, rows, out, n, y, hy4);
        else
            project_wide<6>(m, x, rows, out, n, y, hy4);
    }
}

} // namespace

const IsaOps& get_avx2_ops() {
    static const IsaOps kOps{
        "avx2",
        &prepare_avx2,
        &project,
    };
    return kOps;
}

} // namespace shelf::cpu_moe::detail
