#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <immintrin.h>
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

Matrix select(Matrix m, unsigned expert) {
    m.tiles += size_t(expert) * m.n * m.k * m.bits / 16;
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

    template <class Input> void prepare(Matrix m, Input input) {
        for (unsigned k = 0; k < m.k; k += 128) {
            alignas(32) float values[128];
            for (unsigned j = 0; j < 128; ++j)
                values[j] = input(k + j) * _cvtsh_ss(m.suh[k + j]);
            hadamard_128_avx2(values);
            float peak = 0;
            for (float& v : values) {
                v *= kInvSqrt128;
                peak = std::max(peak, std::abs(v));
            }
            const float scale = peak / 127.f;
            scales[k / 128] = scale;
            const auto inv = _mm_set1_ps(scale > 0 ? 1.f / scale : 0.f);
            for (int j = 0; j < 128; j += 4) {
                auto q = _mm_cvtps_epi32(_mm_mul_ps(_mm_load_ps(values + j), inv));
                auto q16 = _mm_packs_epi32(q, q);
                packed[(k + j) / 4] = _mm_cvtsi128_si32(_mm_packs_epi16(q16, q16));
            }
        }
    }
};

template <int bits, int half> inline __m256i words(const uint32_t* tile) {
    if constexpr (bits == 4)
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile + half * 8));
    else {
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

template <int bits, int index> inline __m256i decode(__m256i prev, __m256i cur) {
    constexpr int shift = (index + 1) * bits;
    auto state = _mm256_srli_epi32(cur, 8 * bits - shift);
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

template <int bits, int half, bool single>
inline void dot_half(const uint32_t* tile, unsigned k, const Activation* x, int rows, __m256i (&acc)[8][2]) {
    const auto curr = words<bits, half>(tile);
    const auto last = words<bits, (half + 3) % 4>(tile);
    const auto prev =
        _mm256_blend_epi32(_mm256_permutevar8x32_epi32(curr, _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6)),
                           _mm256_permutevar8x32_epi32(last, _mm256_set1_epi32(7)), 1);
    auto q0 = pack_weights<bits, 0>(prev, curr);
    auto q1 = pack_weights<bits, 4>(prev, curr);
    for (int row = 0; row < (single ? 1 : rows); ++row) {
        auto a = x[row].packed.data() + k / 4 + half / 2 * 2;
        auto dot = [](__m256i q, uint32_t v) {
            return _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_abs_epi8(q), _mm256_sign_epi8(_mm256_set1_epi32(v), q)),
                _mm256_set1_epi16(1));
        };
        acc[row][half % 2] =
            _mm256_add_epi32(acc[row][half % 2], _mm256_add_epi32(dot(q0, a[0]), dot(q1, a[1])));
    }
}

template <int bits, bool single>
void project_block(Matrix m, const Activation* x, unsigned rows, float* out, unsigned n) {
    alignas(32) float y[8][128];
    for (unsigned nt = n / 16; nt < (n + 128) / 16; ++nt) {
        __m256 sum[8][2]{};
        const auto* tile = reinterpret_cast<const uint32_t*>(m.tiles) + size_t(nt) * (m.k / 16) * 8 * bits;
        for (unsigned k = 0; k < m.k; k += 128) {
            __m256i acc[8][2]{};
            for (unsigned j = 0; j < 128; j += 16, tile += 8 * bits) {
                dot_half<bits, 0, single>(tile, k + j, x, rows, acc);
                dot_half<bits, 1, single>(tile, k + j, x, rows, acc);
                dot_half<bits, 2, single>(tile, k + j, x, rows, acc);
                dot_half<bits, 3, single>(tile, k + j, x, rows, acc);
            }
            for (unsigned r = 0; r < (single ? 1 : rows); ++r)
                for (int h = 0; h < 2; ++h)
                    sum[r][h] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[r][h]),
                                                _mm256_set1_ps(x[r].scales[k / 128]), sum[r][h]);
        }
        for (unsigned r = 0; r < (single ? 1 : rows); ++r)
            for (int h = 0; h < 2; ++h)
                _mm256_store_ps(y[r] + nt * 16 - n + h * 8, sum[r][h]);
    }
    for (unsigned r = 0; r < (single ? 1 : rows); ++r) {
        hadamard_128_avx2(y[r]);
        for (int j = 0; j < 128; ++j)
            out[r * m.n + n + j] =
                bf16(y[r][j] * (kInvSqrt128 * kExl3Int8GridStep) * _cvtsh_ss(m.svh[n + j]));
    }
}

void project(Matrix m, const Activation* x, unsigned rows, float* out, unsigned n) {
    if (m.bits == 4) {
        if (rows == 1)
            project_block<4, true>(m, x, rows, out, n);
        else
            project_block<4, false>(m, x, rows, out, n);
    } else {
        if (rows == 1)
            project_block<3, true>(m, x, rows, out, n);
        else
            project_block<3, false>(m, x, rows, out, n);
    }
}

struct Batch {
    unsigned begin, count;
    Expert expert;
};
}

struct Engine::Impl {
    unsigned threads;
    std::vector<std::thread> workers;
    std::atomic<unsigned> epoch{}, pending{};
    bool stop = false;
    std::function<void(unsigned)> task;
    std::vector<Batch> batches;
    std::vector<Activation> x_gate, x_up, x_down;
    std::vector<float> gate, up, down;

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
                        epoch.wait(seen, std::memory_order_acquire);
                        seen = epoch.load(std::memory_order_acquire);
                        if (stop)
                            return;
                        task(i);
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
        epoch.fetch_add(1, std::memory_order_release);
        epoch.notify_all();
        for (auto& w : workers)
            w.join();
    }
    ~Impl() { shutdown(); }

    template <class F> void parallel(unsigned count, F fn) {
        task = [&](unsigned i) {
            for (unsigned j = i; j < count; j += threads)
                fn(j);
        };
        pending.store(threads - 1, std::memory_order_relaxed);
        epoch.fetch_add(1, std::memory_order_release);
        epoch.notify_all();
        task(0);
        while (pending.load(std::memory_order_acquire))
            _mm_pause();
    }
};

Engine::Engine(unsigned threads) : impl_(std::make_unique<Impl>(threads)) {}
Engine::~Engine() = default;

Status Engine::run(const Expert& planes, unsigned expert_count, const Route* routes, unsigned count,
                   const uint16_t* input, unsigned tokens, float* output) {
    auto& w = *impl_;
    unsigned h = planes.gate.k, f = planes.gate.n;
    const auto valid = [](const Matrix& m) {
        return m.tiles && m.suh && m.svh && (m.bits == 3 || m.bits == 4) && m.k && m.n && !(m.k % 128) &&
               !(m.n % 128);
    };
    if (!valid(planes.gate) || !valid(planes.up) || !valid(planes.down) || !input || !output ||
        (count && !routes) || planes.up.k != h || planes.up.n != f || planes.down.k != f ||
        planes.down.n != h)
        return Status::invalid_argument("CPU MoE expert geometry or buffer", __FILE__, __LINE__);
    for (unsigned i = 0; i < count; ++i)
        if (routes[i].expert >= expert_count || routes[i].token >= tokens)
            return Status::out_of_range("CPU MoE route", __FILE__, __LINE__);
    std::fill_n(output, size_t(tokens) * h, 0.f);
    if (!count)
        return Status::make_ok();
    w.batches.clear();
    for (unsigned i = 0; i < count;) {
        unsigned end = i + 1;
        while (end < count && end < i + 8 && routes[end].expert == routes[i].expert)
            ++end;
        const auto e = routes[i].expert;
        w.batches.push_back(
            {i, end - i, {select(planes.gate, e), select(planes.up, e), select(planes.down, e)}});
        i = end;
    }
    if (w.x_gate.size() < count) {
        w.x_gate.resize(count);
        w.x_up.resize(count);
        w.x_down.resize(count);
    }
    for (unsigned i = 0; i < count; ++i) {
        w.x_gate[i].resize(h);
        w.x_up[i].resize(h);
        w.x_down[i].resize(f);
    }
    w.gate.resize(size_t(count) * f);
    w.up.resize(size_t(count) * f);
    w.down.resize(size_t(count) * h);
    w.parallel(count, [&](unsigned i) {
        auto in = [&](unsigned j) {
            return std::bit_cast<float>(uint32_t(input[size_t(routes[i].token) * h + j]) << 16);
        };
        w.x_gate[i].prepare(select(planes.gate, routes[i].expert), in);
        w.x_up[i].prepare(select(planes.up, routes[i].expert), in);
    });
    unsigned blocks = f / 128;
    w.parallel(w.batches.size() * 2 * blocks, [&](unsigned j) {
        auto& b = w.batches[j / (2 * blocks)];
        bool gate = (j / blocks) % 2 == 0;
        project(gate ? b.expert.gate : b.expert.up, (gate ? w.x_gate : w.x_up).data() + b.begin, b.count,
                (gate ? w.gate : w.up).data() + size_t(b.begin) * f, j % blocks * 128);
    });
    w.parallel(count, [&](unsigned i) {
        w.x_down[i].prepare(select(planes.down, routes[i].expert), [&](unsigned j) {
            auto at = size_t(i) * f + j;
            float g = w.gate[at];
            return bf16((g / (1.f + std::exp(-g))) * w.up[at]);
        });
    });
    blocks = h / 128;
    w.parallel(w.batches.size() * blocks, [&](unsigned j) {
        auto& b = w.batches[j / blocks];
        project(b.expert.down, w.x_down.data() + b.begin, b.count, w.down.data() + size_t(b.begin) * h,
                j % blocks * 128);
    });
    for (unsigned i = 0; i < count; ++i) {
        auto* y = output + size_t(routes[i].token) * h;
        for (unsigned j = 0; j < h; ++j)
            y[j] = std::fma(routes[i].weight, w.down[size_t(i) * h + j], y[j]);
    }
    return Status::make_ok();
}
}
