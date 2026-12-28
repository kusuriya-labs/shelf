#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <memory>
#include <pthread.h>
#include <sched.h>
#include <shelf/kernels/cpu/moe.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <thread>
#include <vector>

namespace shelf::cpu_moe {
namespace {
using namespace shelf::quantization::exl3;

constexpr float kInvSqrt128 = 0.08838834764831845f;
constexpr unsigned kRowGroup = 8;
constexpr unsigned kPrefetchBytes = 4096;
constexpr unsigned kDecodeThreads = 32;
constexpr unsigned kDecodeRoutes = 128;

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

inline unsigned effective_rate_x2(const Matrix& m) {
    return m.rate_x2 ? m.rate_x2 : 2u * m.bits;
}

Matrix select(Matrix m, unsigned expert) {
    const unsigned r = effective_rate_x2(m);
    m.tiles += size_t(expert) * m.n * m.k * r / 32;
    m.suh += size_t(expert) * m.k;
    m.svh += size_t(expert) * m.n;
    return m;
}

struct Activation {
    std::vector<uint32_t> packed;
    std::vector<float> scales;

    void resize(unsigned k) {
        packed.resize(k / 4);
        scales.resize(k / 128);
    }

    void prepare(Matrix m, const float* input, bool hy4) {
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
            scales[k / 128] = scale;
            const auto inv = _mm_set1_ps(scale > 0 ? 1.f / scale : 0.f);
            const auto divisor = _mm_set1_ps(scale > 0 ? scale : 1.f);
            for (int j = 0; j < 128; j += 4) {
                const auto v = _mm_load_ps(values + j);
                auto q = _mm_cvtps_epi32(hy4 ? _mm_div_ps(v, divisor) : _mm_mul_ps(v, inv));
                auto q16 = _mm_packs_epi32(q, q);
                packed[(k + j) / 4] = _mm_cvtsi128_si32(_mm_packs_epi16(q16, q16));
            }
        }
    }
};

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

struct Batch {
    unsigned begin, count;
    Expert expert;
};

inline void wait_for(const std::atomic<unsigned>& value, unsigned target) {
    while (value.load(std::memory_order_acquire) < target)
        _mm_pause();
}

struct Counters {
    std::unique_ptr<std::atomic<unsigned>[]> data;
    size_t capacity = 0;
    void reset(size_t count) {
        if (capacity < count) {
            data = std::make_unique<std::atomic<unsigned>[]>(count);
            capacity = count;
        }
        for (size_t i = 0; i < count; ++i)
            data[i].store(0, std::memory_order_relaxed);
    }
    std::atomic<unsigned>& operator[](size_t i) { return data[i]; }
};
}

struct Engine::Impl {
    unsigned threads;
    std::vector<std::thread> workers;
    alignas(64) std::atomic<unsigned> epoch{};
    alignas(64) std::atomic<unsigned> pending{};
    alignas(64) std::atomic<unsigned> parked{};
    alignas(64) std::atomic<unsigned> next{};
    alignas(64) std::atomic<unsigned> down_done{};
    unsigned active = 1;
    bool stop = false;

    const Route* routes = nullptr;
    const uint16_t* input = nullptr;
    float* output = nullptr;
    uint16_t* weighted_picks = nullptr;
    unsigned top_k = 0;
    float swiglu_limit = 0.f;
    bool two_matrix = false;
    float clamp_scale = 0.f;
    unsigned count = 0, tokens = 0, h = 0, f = 0, hb = 0, fb = 0;
    unsigned end_prep = 0, end_gate_up = 0, end_swiglu = 0, end_down = 0, end_reduce = 0, reduce_units = 0;
    std::vector<Batch> batches;
    std::vector<unsigned> route_batch, token_begin, token_routes, cursor;
    Counters prepared, projected, activated;
    std::vector<Activation> x_gate, x_up, x_down;
    std::vector<float> gate, up, down;
    std::vector<std::vector<float>> scratch;

    explicit Impl(unsigned n) : threads(std::clamp(n, 1u, 128u)) {
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        sched_getaffinity(0, sizeof(allowed), &allowed);
        std::vector<int> cores;
        for (int group = 0; group < CPU_SETSIZE; group += 64)
            for (int offset = 0; offset < 4; ++offset)
                for (int c = group + offset; c < group + 64; c += 4)
                    if (CPU_ISSET(c, &allowed))
                        cores.push_back(c);
        if (!cores.empty())
            threads = std::min<unsigned>(threads, cores.size());
        scratch.resize(threads);
        try {
            for (unsigned i = 1; i < threads; ++i) {
                const int cpu = cores.empty() ? -1 : cores[i];
                workers.emplace_back([this, i, cpu] {
                    if (cpu >= 0) {
                        cpu_set_t mask;
                        CPU_ZERO(&mask);
                        CPU_SET(cpu, &mask);
                        pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
                    }
                    unsigned seen = 0;
                    for (;;) {
                        const auto spin_until =
                            std::chrono::steady_clock::now() + std::chrono::milliseconds(2);
                        while (epoch.load(std::memory_order_acquire) == seen &&
                               std::chrono::steady_clock::now() < spin_until) {
                            for (int s = 0; s < 128 && epoch.load(std::memory_order_relaxed) == seen; ++s)
                                _mm_pause();
                        }
                        if (epoch.load(std::memory_order_acquire) == seen) {
                            parked.fetch_add(1, std::memory_order_seq_cst);
                            epoch.wait(seen, std::memory_order_seq_cst);
                            parked.fetch_sub(1, std::memory_order_relaxed);
                        }
                        seen = epoch.load(std::memory_order_acquire);
                        if (stop)
                            return;
                        if (i < active)
                            work(i);
                        pending.fetch_sub(1, std::memory_order_acq_rel);
                    }
                });
            }
        } catch (...) {
            shutdown();
            throw;
        }
    }
    void shutdown() {
        stop = true;
        epoch.fetch_add(1, std::memory_order_seq_cst);
        epoch.notify_all();
        for (auto& w : workers)
            w.join();
        workers.clear();
    }
    ~Impl() { shutdown(); }

    // 1 層を 1 回の起床・合流で処理する。タスク列は依存順に並び、先行タスクの完了だけをスピン待ちする。
    void dispatch() {
        next.store(0, std::memory_order_relaxed);
        down_done.store(0, std::memory_order_relaxed);
        pending.store(threads - 1, std::memory_order_relaxed);
        epoch.fetch_add(1, std::memory_order_seq_cst);
        if (parked.load(std::memory_order_seq_cst))
            epoch.notify_all();
        work(0);
        while (pending.load(std::memory_order_acquire))
            _mm_pause();
    }

    void work(unsigned worker) {
        for (;;) {
            const unsigned t = next.fetch_add(1, std::memory_order_relaxed);
            if (t >= end_reduce)
                return;
            if (t < end_prep) {
                const unsigned i = t;
                const auto& b = batches[route_batch[i]];
                float* row = scratch[worker].data();
                const uint16_t* src = input + size_t(routes[i].token) * h;
                for (unsigned j = 0; j < h; j += 8)
                    _mm256_storeu_ps(row + j, _mm256_castsi256_ps(_mm256_slli_epi32(
                                                  _mm256_cvtepu16_epi32(_mm_loadu_si128(
                                                      reinterpret_cast<const __m128i*>(src + j))),
                                                  16)));
                x_gate[i].prepare(b.expert.gate, row, !two_matrix && swiglu_limit > 0.f);
                if (!two_matrix)
                    x_up[i].prepare(b.expert.up, row, swiglu_limit > 0.f);
                prepared[route_batch[i]].fetch_add(1, std::memory_order_release);
            } else if (t < end_gate_up) {
                const unsigned j = t - end_prep;
                const unsigned stride = two_matrix ? fb : 2 * fb;
                const unsigned bi = j / stride, r = j % stride;
                const auto& b = batches[bi];
                wait_for(prepared[bi], b.count);
                const bool is_gate = two_matrix || r < fb;
                project(is_gate ? b.expert.gate : b.expert.up, (is_gate ? x_gate : x_up).data() + b.begin,
                        b.count, (is_gate ? gate : up).data() + size_t(b.begin) * f, r % fb * 128,
                        scratch[worker].data(), !two_matrix && swiglu_limit > 0.f);
                projected[bi].fetch_add(1, std::memory_order_release);
            } else if (t < end_swiglu) {
                const unsigned i = t - end_gate_up, bi = route_batch[i];
                wait_for(projected[bi], two_matrix ? fb : 2 * fb);
                float* row = scratch[worker].data();
                const float* g = gate.data() + size_t(i) * f;
                if (two_matrix) {
                    const float inv_clamp = 1.f / clamp_scale;
                    for (unsigned j = 0; j < f; ++j) {
                        if (g[j] > 0.f) {
                            const float c = clamp_scale * std::tanh(g[j] * inv_clamp);
                            row[j] = bf16(c * c);
                        } else {
                            row[j] = 0.f;
                        }
                    }
                } else {
                    const float* u = up.data() + size_t(i) * f;
                    if (swiglu_limit > 0.f) {
                        for (unsigned j = 0; j < f; ++j) {
                            const float gc = std::min(bf16(g[j]), swiglu_limit);
                            const float uc = std::clamp(bf16(u[j]), -swiglu_limit, swiglu_limit);
                            row[j] = bf16(bf16(gc / (1.f + std::exp(-gc))) * uc);
                        }
                    } else {
                        for (unsigned j = 0; j < f; ++j)
                            row[j] = bf16((g[j] / (1.f + std::exp(-g[j]))) * u[j]);
                    }
                }
                x_down[i].prepare(batches[bi].expert.down, row, !two_matrix && swiglu_limit > 0.f);
                activated[bi].fetch_add(1, std::memory_order_release);
            } else if (t < end_down) {
                const unsigned j = t - end_swiglu, bi = j / hb;
                const auto& b = batches[bi];
                wait_for(activated[bi], b.count);
                project(b.expert.down, x_down.data() + b.begin, b.count, down.data() + size_t(b.begin) * h,
                        j % hb * 128, scratch[worker].data(), swiglu_limit > 0.f);
                down_done.fetch_add(1, std::memory_order_release);
            } else {
                wait_for(down_done, end_down - end_swiglu);
                const unsigned task = t - end_down, tasks = end_reduce - end_down;
                const unsigned first = unsigned(uint64_t(reduce_units) * task / tasks);
                const unsigned last = unsigned(uint64_t(reduce_units) * (task + 1) / tasks);
                for (unsigned u = first; u < last; ++u) {
                    const unsigned token = u / hb, col = u % hb * 128;
                    float* y = output + size_t(token) * h + col;
                    if (weighted_picks) {
                        for (unsigned p = token_begin[token]; p < token_begin[token + 1]; ++p) {
                            const unsigned i = token_routes[p];
                            const Route& route = routes[i];
                            auto* dest = weighted_picks + (size_t(token) * top_k + route.pick) * h + col;
                            const float* d = down.data() + size_t(i) * h + col;
                            for (unsigned j = 0; j < 128; ++j)
                                dest[j] = std::bit_cast<uint32_t>(bf16(route.weight * d[j])) >> 16;
                        }
                        continue;
                    }
                    __m256 acc[16];
                    for (auto& a : acc)
                        a = _mm256_setzero_ps();
                    for (unsigned p = token_begin[token]; p < token_begin[token + 1]; ++p) {
                        const unsigned i = token_routes[p];
                        const __m256 w = _mm256_set1_ps(routes[i].weight);
                        const float* d = down.data() + size_t(i) * h + col;
                        for (int c = 0; c < 16; ++c)
                            acc[c] = _mm256_fmadd_ps(w, _mm256_loadu_ps(d + c * 8), acc[c]);
                    }
                    for (int c = 0; c < 16; ++c)
                        _mm256_storeu_ps(y + c * 8, acc[c]);
                }
            }
        }
    }
};

Engine::Engine(unsigned threads) : impl_(std::make_unique<Impl>(threads)) {}
Engine::~Engine() = default;
unsigned Engine::threads() const { return impl_->threads; }

Status Engine::run(const Expert& planes, unsigned expert_count, const Route* routes, unsigned count,
                   const uint16_t* input, unsigned tokens, float* output, float swiglu_limit,
                   uint16_t* weighted_picks, unsigned top_k) {
    auto& w = *impl_;
    unsigned h = planes.gate.k, f = planes.gate.n;
    const auto valid = [](const Matrix& m) {
        const unsigned r = effective_rate_x2(m);
        return m.tiles && m.suh && m.svh && (r == 6 || r == 7 || r == 8) && m.k && m.n && !(m.k % 128) &&
               !(m.n % 128);
    };
    if (!valid(planes.gate) || !valid(planes.up) || !valid(planes.down) || !input || !output ||
        (count && !routes) || planes.up.k != h || planes.up.n != f || planes.down.k != f ||
        planes.down.n != h)
        return Status::invalid_argument("CPU MoE expert geometry or buffer", __FILE__, __LINE__);
    for (unsigned i = 0; i < count; ++i)
        if (routes[i].expert >= expert_count || routes[i].token >= tokens || (weighted_picks && routes[i].pick >= top_k) ||
            (i && routes[i].expert < routes[i - 1].expert))
            return Status::out_of_range("CPU MoE route", __FILE__, __LINE__);
    if (!count) {
        std::fill_n(output, size_t(tokens) * h, 0.f);
        return Status::make_ok();
    }
    w.batches.clear();
    w.route_batch.resize(count);
    for (unsigned i = 0; i < count;) {
        unsigned end = i + 1;
        while (end < count && routes[end].expert == routes[i].expert)
            ++end;
        const auto e = routes[i].expert;
        for (unsigned j = i; j < end; ++j)
            w.route_batch[j] = w.batches.size();
        w.batches.push_back(
            {i, end - i, {select(planes.gate, e), select(planes.up, e), select(planes.down, e)}});
        i = end;
    }
    w.token_begin.assign(tokens + 1, 0);
    for (unsigned i = 0; i < count; ++i)
        ++w.token_begin[routes[i].token + 1];
    for (unsigned t = 0; t < tokens; ++t)
        w.token_begin[t + 1] += w.token_begin[t];
    w.token_routes.resize(count);
    w.cursor.assign(w.token_begin.begin(), w.token_begin.end() - 1);
    for (unsigned i = 0; i < count; ++i)
        w.token_routes[w.cursor[routes[i].token]++] = i;
    if (w.x_gate.size() < count) {
        w.x_gate.resize(count);
    }
    if (w.x_up.size() < count) w.x_up.resize(count);
    if (w.x_down.size() < count) w.x_down.resize(count);
    for (unsigned i = 0; i < count; ++i) {
        w.x_gate[i].resize(h);
        w.x_up[i].resize(h);
        w.x_down[i].resize(f);
    }
    if (w.gate.size() < size_t(count) * f) {
        w.gate.resize(size_t(count) * f);
    }
    if (w.up.size() < size_t(count) * f) w.up.resize(size_t(count) * f);
    if (w.down.size() < size_t(count) * h)
        w.down.resize(size_t(count) * h);
    const unsigned batches = w.batches.size();
    w.prepared.reset(batches);
    w.projected.reset(batches);
    w.activated.reset(batches);
    w.routes = routes;
    w.input = input;
    w.output = output;
    w.weighted_picks = weighted_picks;
    w.top_k = top_k;
    w.swiglu_limit = swiglu_limit;
    w.two_matrix = false;
    w.clamp_scale = 0.f;
    w.count = count;
    w.tokens = tokens;
    w.h = h;
    w.f = f;
    w.hb = h / 128;
    w.fb = f / 128;
    w.active = count <= kDecodeRoutes ? std::min(w.threads, kDecodeThreads) : w.threads;
    w.reduce_units = tokens * w.hb;
    w.end_prep = count;
    w.end_gate_up = w.end_prep + batches * 2 * w.fb;
    w.end_swiglu = w.end_gate_up + count;
    w.end_down = w.end_swiglu + batches * w.hb;
    w.end_reduce = w.end_down + std::min(w.reduce_units, 4 * w.active);
    // ワーカーの依存待ちに入る前に割り当てを完了し、確保失敗を呼び出し側へ返せるようにする。
    size_t workspace = std::max(h, f);
    for (const auto& batch : w.batches)
        workspace = std::max(workspace, size_t(batch.count) * 128);
    for (unsigned i = 0; i < w.active; ++i)
        if (w.scratch[i].size() < workspace) w.scratch[i].resize(workspace);
    w.dispatch();
    return Status::make_ok();
}

Status Engine::run_two_matrix(const Matrix& w1, const Matrix& w2, unsigned expert_count, const Route* routes,
                              unsigned count, const uint16_t* input, unsigned tokens, float* output,
                              float clamp_scale, uint16_t* weighted_picks, unsigned top_k) {
    auto& w = *impl_;
    unsigned h = w1.k, f = w1.n;
    const auto valid = [](const Matrix& m) {
        const unsigned r = effective_rate_x2(m);
        return m.tiles && m.suh && m.svh && (r == 6 || r == 7 || r == 8) && m.k && m.n && !(m.k % 128) &&
               !(m.n % 128);
    };
    if (!valid(w1) || !valid(w2) || !input || !output || (count && !routes) || w2.k != f || w2.n != h ||
        !(clamp_scale > 0.f))
        return Status::invalid_argument("CPU MoE 2-matrix geometry or buffer", __FILE__, __LINE__);
    for (unsigned i = 0; i < count; ++i)
        if (routes[i].expert >= expert_count || routes[i].token >= tokens || (weighted_picks && routes[i].pick >= top_k) ||
            (i && routes[i].expert < routes[i - 1].expert))
            return Status::out_of_range("CPU MoE route", __FILE__, __LINE__);
    if (!count) {
        std::fill_n(output, size_t(tokens) * h, 0.f);
        return Status::make_ok();
    }
    w.batches.clear();
    w.route_batch.resize(count);
    for (unsigned i = 0; i < count;) {
        unsigned end = i + 1;
        while (end < count && routes[end].expert == routes[i].expert)
            ++end;
        const auto e = routes[i].expert;
        for (unsigned j = i; j < end; ++j)
            w.route_batch[j] = w.batches.size();
        w.batches.push_back({i, end - i, {select(w1, e), Matrix{}, select(w2, e)}});
        i = end;
    }
    w.token_begin.assign(tokens + 1, 0);
    for (unsigned i = 0; i < count; ++i)
        ++w.token_begin[routes[i].token + 1];
    for (unsigned t = 0; t < tokens; ++t)
        w.token_begin[t + 1] += w.token_begin[t];
    w.token_routes.resize(count);
    w.cursor.assign(w.token_begin.begin(), w.token_begin.end() - 1);
    for (unsigned i = 0; i < count; ++i)
        w.token_routes[w.cursor[routes[i].token]++] = i;
    if (w.x_gate.size() < count) w.x_gate.resize(count);
    if (w.x_down.size() < count) w.x_down.resize(count);
    for (unsigned i = 0; i < count; ++i) {
        w.x_gate[i].resize(h);
        w.x_down[i].resize(f);
    }
    if (w.gate.size() < size_t(count) * f) w.gate.resize(size_t(count) * f);
    if (w.down.size() < size_t(count) * h) w.down.resize(size_t(count) * h);
    const unsigned batches = w.batches.size();
    w.prepared.reset(batches);
    w.projected.reset(batches);
    w.activated.reset(batches);
    w.routes = routes;
    w.input = input;
    w.output = output;
    w.weighted_picks = weighted_picks;
    w.top_k = top_k;
    w.swiglu_limit = 0.f;
    w.two_matrix = true;
    w.clamp_scale = clamp_scale;
    w.count = count;
    w.tokens = tokens;
    w.h = h;
    w.f = f;
    w.hb = h / 128;
    w.fb = f / 128;
    w.active = count <= kDecodeRoutes ? std::min(w.threads, kDecodeThreads) : w.threads;
    w.reduce_units = tokens * w.hb;
    w.end_prep = count;
    w.end_gate_up = w.end_prep + batches * w.fb;
    w.end_swiglu = w.end_gate_up + count;
    w.end_down = w.end_swiglu + batches * w.hb;
    w.end_reduce = w.end_down + std::min(w.reduce_units, 4 * w.active);
    size_t workspace = std::max(h, f);
    for (const auto& batch : w.batches)
        workspace = std::max(workspace, size_t(batch.count) * 128);
    for (unsigned i = 0; i < w.active; ++i)
        if (w.scratch[i].size() < workspace) w.scratch[i].resize(workspace);
    w.dispatch();
    return Status::make_ok();
}
}
