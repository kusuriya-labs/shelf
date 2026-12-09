#include <shelf/kernels/optimized/linear/exl3_family/mul24/unpack_fast.h>
#include <shelf/quantization/exl3/exl3.h>
#include <shelf/quantization/exl3/exl3_int8.h>

#include "exl3_mul24_codec_fixture.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

template <size_t N>
bool check(const char* label, const uint16_t (&trellis)[N], uint64_t kt, uint64_t nt, uint32_t bits,
           const int8_t* expected, unsigned threads) {
    std::vector<int8_t> out(nt * 16 * kt * 16, 99);
    if (!shelf::quantization::exl3::exl3_decode_int8(trellis, kt, nt, bits, out.data(), threads)) {
        std::printf("FAIL %s: decode rejected\n", label);
        return false;
    }
    for (size_t i = 0; i < out.size(); ++i) {
        if (out[i] != expected[i]) {
            std::printf("FAIL %s: mismatch at %zu (%d vs %d)\n", label, i, out[i], expected[i]);
            return false;
        }
    }
    return true;
}

bool check_rate(uint32_t rate_x2) {
    std::mt19937 rng(rate_x2);
    std::vector<uint32_t> packed(4u * rate_x2);
    std::array<int8_t, 256> expected{}, actual{};
    uint32_t cursor = 0, state = 0;
    for (uint32_t t = 0; t < 512u; ++t) {
        const uint32_t width = (rate_x2 + (t & 1u)) / 2u;
        for (uint32_t b = 0; b < width; ++b) {
            const uint32_t shift = 31u - cursor % 32u;
            if (t < 256u) packed[cursor / 32u] |= (rng() & 1u) << shift;
            state = ((state << 1u) | ((packed[cursor / 32u] >> shift) & 1u)) & 65535u;
            cursor = (cursor + 1u) % (128u * rate_x2);
        }
        if (t >= 256u) {
            uint32_t product = state * 0xDCD12Du;
            int sum = 0;
            for (int b = 0; b < 4; ++b, product >>= 8u) sum += product & 255u;
            const uint32_t lane = (t % 256u) / 8u;
            expected[(lane % 16u) * 16u + (lane / 16u) * 8u + t % 8u] = (sum - 509) >> 2;
        }
    }
    std::vector<uint16_t> trellis(8u * rate_x2);
    std::memcpy(trellis.data(), packed.data(), packed.size() * sizeof(uint32_t));
    return shelf::quantization::exl3::exl3_decode_int8_rate_x2(
               trellis.data(), 1, 1, rate_x2, actual.data(), 1) && actual == expected;
}

uint32_t alignbit_u32(uint32_t hi, uint32_t lo, uint32_t shift) {
    const uint64_t combined = (static_cast<uint64_t>(hi) << 32u) | lo;
    return static_cast<uint32_t>(combined >> (shift & 31u));
}

bool check_3bit_two_word_windows() {
    constexpr uint32_t kWords = 24u;
    constexpr uint32_t kBits = 768u;
    std::mt19937 rng(0x3B17u);
    std::array<uint32_t, kWords> tile{};
    for (uint32_t trial = 0; trial < 1024u; ++trial) {
        for (uint32_t& w : tile) w = rng();
        for (uint32_t lane = 0; lane < 32u; ++lane) {
            const uint32_t base_bit = (lane * 24u + 3u + kBits - 16u) % kBits;
            const uint32_t off = base_bit & 31u;
            const uint32_t i0 = base_bit >> 5u;
            const uint32_t i1 = (i0 + 1u) % kWords;
            const uint32_t w0 = tile[i0];
            const uint32_t w1 = tile[i1];
            if (off > 27u) return false;
            const uint32_t first = alignbit_u32(w0, w1, 32u - off);
            const uint32_t last = alignbit_u32(w0, w1, 27u - off);
            for (uint32_t i = 0; i < 8u; ++i) {
                const uint32_t pos = off + i * 3u;
                const uint32_t e = pos + 16u;
                if (e > 64u) return false;
                uint32_t ref = 0u;
                for (uint32_t b = 0; b < 16u; ++b) {
                    const uint32_t bit = (base_bit + 3u * i + b) % kBits;
                    ref = (ref << 1u) | ((tile[bit / 32u] >> (31u - bit % 32u)) & 1u);
                }
                const uint32_t got = (i < 4u ? first >> (16u - 3u * i) : last >> (3u * (7u - i))) & 0xFFFFu;
                if (got != ref) {
                    std::printf("FAIL 3bit two-word mismatch trial=%u lane=%u i=%u got=0x%04x ref=0x%04x\n",
                                trial, lane, i, got, ref);
                    return false;
                }
            }
        }
    }
    return true;
}

uint32_t ubfe_u32(uint32_t v, uint32_t off, uint32_t width) {
    return (v >> off) & ((1u << width) - 1u);
}

uint32_t udot4_u32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t acc = c;
    for (uint32_t i = 0u; i < 4u; ++i) {
        acc += ((a >> (i * 8u)) & 0xFFu) * ((b >> (i * 8u)) & 0xFFu);
    }
    return acc;
}

uint32_t perm_u32(uint32_t hi, uint32_t lo, uint32_t sel) {
    uint32_t out = 0u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t s = (sel >> (i * 8u)) & 0xFFu;
        uint32_t byte = 0u;
        if (s < 4u) {
            byte = (lo >> (s * 8u)) & 0xFFu;
        } else if (s < 8u) {
            byte = (hi >> ((s - 4u) * 8u)) & 0xFFu;
        } else if (s == 12u) {
            byte = 0u;
        } else if (s == 13u) {
            byte = 0xFFu;
        }
        out |= byte << (i * 8u);
    }
    return out;
}

int32_t sim_pack4_b3_signed(uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3) {
    auto dec = [](uint32_t st) {
        const uint32_t mul = (st & 0xFFFFFFu) * shelf::quantization::exl3::kExl3Mul24Multiplier;
        return udot4_u32(mul, 0x40404040u, 0x80C0u);
    };
    const uint32_t p01 = perm_u32(dec(s1), dec(s0), 0x0c0c0501u);
    const uint32_t p23 = perm_u32(dec(s3), dec(s2), 0x0c0c0501u);
    return static_cast<int32_t>(p01 | (p23 << 16u));
}

bool check_all_mul24_states_signed_pack() {
    for (uint32_t base = 0u; base < 65536u; base += 4u) {
        const uint32_t packed = static_cast<uint32_t>(
            sim_pack4_b3_signed(base, base + 1u, base + 2u, base + 3u));
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t prod = (base + i) * shelf::quantization::exl3::kExl3Mul24Multiplier;
            const int sum = static_cast<int>((prod & 255u) + ((prod >> 8u) & 255u) +
                                             ((prod >> 16u) & 255u) + (prod >> 24u));
            const int8_t ref = static_cast<int8_t>((sum - 509) >> 2);
            const int8_t got = static_cast<int8_t>((packed >> (8u * i)) & 0xFFu);
            if (got != ref) {
                std::printf("FAIL signed_pack state=%u got=%d ref=%d\n", base + i, got, ref);
                return false;
            }
        }
    }
    return true;
}

bool compare_tile_wave_decode(const char* label, const std::array<int32_t, 64>& wave_a,
                              const std::vector<uint32_t>& tile_words, uint32_t rate_x2) {
    std::vector<uint16_t> trellis(tile_words.size() * 2u);
    std::memcpy(trellis.data(), tile_words.data(), tile_words.size() * sizeof(uint32_t));
    std::array<int8_t, 256> ref{};
    if (!shelf::quantization::exl3::exl3_decode_int8_rate_x2(
            trellis.data(), 1u, 1u, rate_x2, ref.data(), 1u)) {
        std::printf("FAIL %s: ref decode rejected\n", label);
        return false;
    }
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const uint32_t n = lane & 15u;
        const uint32_t kh = lane >> 4u;
        const uint32_t p0 = static_cast<uint32_t>(wave_a[lane * 2u + 0u]);
        const uint32_t p1 = static_cast<uint32_t>(wave_a[lane * 2u + 1u]);
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t w = (j < 4u) ? p0 : p1;
            const int8_t got = static_cast<int8_t>((w >> ((j & 3u) * 8u)) & 0xFFu);
            const int8_t exp = ref[n * 16u + kh * 8u + j];
            if (got != exp) {
                std::printf("FAIL %s: lane=%u j=%u got=%d exp=%d\n", label, lane, j, got, exp);
                return false;
            }
        }
    }
    return true;
}

bool check_fast_rate10_unpack() {
    using namespace shelf::kernel::exl3_detail::mul24;
    auto verify_quad = [](const char* label, const std::array<uint32_t, 160>& quad_nmajor,
                          uint32_t kt_stride, bool nmajor) -> bool {
        const uint32_t buf_words = nmajor ? 160u : (3u * kt_stride + 40u);
        std::vector<uint32_t> buf(buf_words, 0xDEADBEEFu);
        for (uint32_t t = 0u; t < 4u; ++t) {
            const uint32_t dst_off = nmajor ? (t * 40u) : (t * kt_stride);
            for (uint32_t w = 0u; w < 40u; ++w) {
                buf[dst_off + w] = quad_nmajor[t * 40u + w];
            }
        }
        std::array<std::array<uint32_t, 32>, 5> loaded{};
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            for (uint32_t wi = 0u; wi < 5u; ++wi) {
                const uint32_t off = load4_rate10_offset(lane, kt_stride, nmajor, wi);
                loaded[wi][lane] = buf[lane + off];
            }
        }
        for (uint32_t ti = 0u; ti < 4u; ++ti) {
            const uint32_t shift = ti * 8u;
            const uint32_t split_m1 = 31u - shift;
            std::array<uint32_t, 32> p_arr{};
            std::array<uint32_t, 32> q_arr{};
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t p_idx = rate10_p_idx(lane);
                const uint32_t q_idx = rate10_q_idx(lane);
                const uint32_t p_lane = (p_idx + shift) & 31u;
                const uint32_t pm = static_cast<uint32_t>(static_cast<int32_t>(split_m1 - p_idx) >> 31);
                p_arr[lane] = (loaded[ti + 1u][p_lane] & pm) | (loaded[ti][p_lane] & ~pm);
                const uint32_t q_lane = (q_idx + shift) & 31u;
                const uint32_t qm = static_cast<uint32_t>(static_cast<int32_t>(split_m1 - q_idx) >> 31);
                q_arr[lane] = (loaded[ti + 1u][q_lane] & qm) | (loaded[ti][q_lane] & ~qm);
            }
            std::array<int32_t, 64> wave_a{};
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t p = p_arr[lane];
                const uint32_t q = q_arr[lane];
                const uint32_t p_next = p_arr[(lane + 1u) & 31u];
                const uint32_t hi2_m = 0u - ((lane >> 1u) & 1u);
                const uint32_t w0 = (p & hi2_m) | (q & ~hi2_m);
                const uint32_t w1 = (q & hi2_m) | (p & ~hi2_m);
                const uint32_t sh = rate10_shift(lane);
                const uint32_t u0 = alignbit_u32(w0, w1, sh);
                const uint32_t u1 = alignbit_u32(w1, p_next, sh);
                wave_a[lane * 2u + 0u] = sim_pack4_b3_signed(
                    u0 >> 16u, ubfe_u32(u0, 11u, 16u), ubfe_u32(u0, 6u, 16u), ubfe_u32(u0, 1u, 16u));
                wave_a[lane * 2u + 1u] = sim_pack4_b3_signed(
                    alignbit_u32(u0, u1, 28u) & 0xFFFFu,
                    alignbit_u32(u0, u1, 23u) & 0xFFFFu,
                    alignbit_u32(u0, u1, 18u) & 0xFFFFu,
                    ubfe_u32(u1, 13u, 16u));
            }
            std::vector<uint32_t> tile(quad_nmajor.begin() + ti * 40u,
                                       quad_nmajor.begin() + (ti + 1u) * 40u);
            if (!compare_tile_wave_decode(label, wave_a, tile, 10u)) return false;
        }
        return true;
    };

    const std::array<uint32_t, 4> fills{0x00000000u, 0xFFFFFFFFu, 0xAAAAAAAAu, 0x55555555u};
    for (uint32_t f : fills) {
        std::array<uint32_t, 160> quad{};
        quad.fill(f);
        if (!verify_quad("rate10_fill_nmajor", quad, 40u, true)) return false;
        if (!verify_quad("rate10_fill_kmajor", quad, 320u, false)) return false;
    }

    for (uint32_t bit = 0u; bit < 1280u; bit += 17u) {
        std::array<uint32_t, 160> quad{};
        for (uint32_t t = 0u; t < 4u; ++t) {
            const uint32_t b = (bit + t * 31u) % 1280u;
            quad[t * 40u + (b >> 5u)] |= (1u << (31u - (b & 31u)));
        }
        if (!verify_quad("rate10_singlebit", quad, 40u, true)) return false;
    }

    std::mt19937 rng(0x5B17u);
    for (uint32_t trial = 0u; trial < 32u; ++trial) {
        std::array<uint32_t, 160> quad{};
        for (uint32_t& w : quad) w = rng();
        if (!verify_quad("rate10_rand_nmajor", quad, 40u, true)) return false;
        for (uint32_t nt : {1u, 2u, 8u, 16u, 32u}) {
            if (!verify_quad("rate10_rand_kmajor", quad, nt * 40u, false)) return false;
        }
    }
    return true;
}

bool check_fast_rate12_unpack() {
    using namespace shelf::kernel::exl3_detail::mul24;
    auto verify_pair = [](const char* label, const std::array<uint32_t, 96>& pair_nmajor,
                          uint32_t kt_stride, bool nmajor) -> bool {
        const uint32_t buf_words = nmajor ? 96u : (kt_stride + 48u);
        std::vector<uint32_t> buf(buf_words, 0xDEADBEEFu);
        for (uint32_t t = 0u; t < 2u; ++t) {
            const uint32_t dst_off = nmajor ? (t * 48u) : (t * kt_stride);
            for (uint32_t w = 0u; w < 48u; ++w) {
                buf[dst_off + w] = pair_nmajor[t * 48u + w];
            }
        }
        std::array<std::array<uint32_t, 32>, 3> loaded{};
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            for (uint32_t wi = 0u; wi < 3u; ++wi) {
                const uint32_t off = load2_rate12_offset(lane >> 4u, kt_stride, nmajor, wi);
                loaded[wi][lane] = buf[lane + off];
            }
        }
        for (uint32_t ti = 0u; ti < 2u; ++ti) {
            std::array<uint32_t, 32> p_arr{};
            std::array<uint32_t, 32> q_arr{};
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t p_idx = rate12_p_idx(lane);
                const uint32_t q_idx = rate12_q_idx(lane);
                if (ti == 0u) {
                    const uint32_t pm = 0u - (p_idx >> 5u);
                    p_arr[lane] = (loaded[1][p_idx & 15u] & pm) | (loaded[0][p_idx & 31u] & ~pm);
                    const uint32_t qm = 0u - (q_idx >> 5u);
                    q_arr[lane] = (loaded[1][q_idx & 15u] & qm) | (loaded[0][q_idx & 31u] & ~qm);
                } else {
                    const uint32_t pm = static_cast<uint32_t>(static_cast<int32_t>(15u - p_idx) >> 31);
                    p_arr[lane] = (loaded[2][(p_idx - 16u) & 31u] & pm) |
                                  (loaded[1][16u + (p_idx & 15u)] & ~pm);
                    const uint32_t qm = static_cast<uint32_t>(static_cast<int32_t>(15u - q_idx) >> 31);
                    q_arr[lane] = (loaded[2][(q_idx - 16u) & 31u] & qm) |
                                  (loaded[1][16u + (q_idx & 15u)] & ~qm);
                }
            }
            std::array<int32_t, 64> wave_a{};
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t odd = lane & 1u;
                const uint32_t p = p_arr[lane];
                const uint32_t q = q_arr[lane];
                const uint32_t p_xor1 = p_arr[lane ^ 1u];
                const uint32_t odd_m = 0u - odd;
                const uint32_t w0 = (p & odd_m) | (q & ~odd_m);
                const uint32_t w1 = (q & odd_m) | (p & ~odd_m);
                const uint32_t sh = rate12_shift(lane);
                const uint32_t u0 = alignbit_u32(w0, w1, sh);
                const uint32_t u1 = alignbit_u32(w1, p_xor1, sh);
                wave_a[lane * 2u + 0u] = sim_pack4_b3_signed(
                    u0 >> 16u, ubfe_u32(u0, 10u, 16u), ubfe_u32(u0, 4u, 16u),
                    alignbit_u32(u0, u1, 30u) & 0xFFFFu);
                wave_a[lane * 2u + 1u] = sim_pack4_b3_signed(
                    alignbit_u32(u0, u1, 24u) & 0xFFFFu,
                    alignbit_u32(u0, u1, 18u) & 0xFFFFu,
                    ubfe_u32(u1, 12u, 16u), ubfe_u32(u1, 6u, 16u));
            }
            std::vector<uint32_t> tile(pair_nmajor.begin() + ti * 48u,
                                       pair_nmajor.begin() + (ti + 1u) * 48u);
            if (!compare_tile_wave_decode(label, wave_a, tile, 12u)) return false;
        }
        return true;
    };

    const std::array<uint32_t, 4> fills{0x00000000u, 0xFFFFFFFFu, 0xAAAAAAAAu, 0x55555555u};
    for (uint32_t f : fills) {
        std::array<uint32_t, 96> pair{};
        pair.fill(f);
        if (!verify_pair("rate12_fill_nmajor", pair, 48u, true)) return false;
        if (!verify_pair("rate12_fill_kmajor", pair, 384u, false)) return false;
    }

    for (uint32_t bit = 0u; bit < 1536u; bit += 19u) {
        std::array<uint32_t, 96> pair{};
        for (uint32_t t = 0u; t < 2u; ++t) {
            const uint32_t b = (bit + t * 29u) % 1536u;
            pair[t * 48u + (b >> 5u)] |= (1u << (31u - (b & 31u)));
        }
        if (!verify_pair("rate12_singlebit", pair, 48u, true)) return false;
    }

    std::mt19937 rng(0x6B17u);
    for (uint32_t trial = 0u; trial < 32u; ++trial) {
        std::array<uint32_t, 96> pair{};
        for (uint32_t& w : pair) w = rng();
        if (!verify_pair("rate12_rand_nmajor", pair, 48u, true)) return false;
        for (uint32_t nt : {1u, 2u, 8u, 16u, 32u}) {
            if (!verify_pair("rate12_rand_kmajor", pair, nt * 48u, false)) return false;
        }
    }
    return true;
}

bool check_5_6bit_layout_and_mixed_row_blocks() {
    using namespace shelf::quantization::exl3;
    for (uint32_t bits : {4u, 5u, 6u}) {
        if (!layout_valid(bits, false) || words_per_tile(bits, false) != 16u * bits ||
            bits_per_tile(bits, false) != 256u * bits) {
            return false;
        }
    }
    std::mt19937 rng(0x5644u);
    const std::array<std::pair<uint32_t, uint32_t>, 3> shapes{{{128u, 128u}, {256u, 384u}, {512u, 256u}}};
    for (const auto [k, n] : shapes) {
        const uint64_t kt = k / 16u;
        const uint64_t nt = n / 16u;
        for (uint32_t bits : {5u, 6u}) {
            if (trellis_bytes(k, n, bits, false) != kt * nt * 16u * bits * 2u) return false;
            std::vector<uint16_t> kmajor(kt * nt * 16u * bits);
            for (uint16_t& w : kmajor) w = static_cast<uint16_t>(rng());
            std::vector<uint16_t> nmajor(kmajor.size());
            if (!exl3_tiles_to_nmajor(kmajor.data(), kt, nt, bits, nmajor.data(), 2u)) return false;
            for (uint64_t ki = 0u; ki < kt; ++ki) {
                for (uint64_t ni = 0u; ni < nt; ++ni) {
                    const size_t tile_w = 16u * bits;
                    const uint16_t* src = kmajor.data() + (ki * nt + ni) * tile_w;
                    const uint16_t* dst = nmajor.data() + (ni * kt + ki) * tile_w;
                    if (std::memcmp(src, dst, tile_w * sizeof(uint16_t)) != 0) return false;
                }
            }
        }
    }

    constexpr uint64_t kK = 256u;
    constexpr uint64_t kN = 384u;
    constexpr uint32_t kRates[3] = {8u, 10u, 12u};
    std::array<RateBlock, 4> blocks{};
    uint64_t off = 0u;
    for (uint32_t b = 0u; b < 3u; ++b) {
        blocks[b].word_offset = off;
        blocks[b].rate_x2 = kRates[b];
        off += 2u * kK * kRates[b];
    }
    blocks[3].word_offset = off;
    blocks[3].rate_x2 = 0u;
    if (!exl3_valid_row_blocks(kK, kN, blocks.data(), blocks.size(), off)) return false;

    std::vector<uint16_t> packed(off * 2u);
    for (uint16_t& w : packed) w = static_cast<uint16_t>(rng());
    std::vector<int8_t> mixed_out(kN * kK, 0);
    if (!exl3_decode_int8_row_blocks(packed.data(), kK, kN, blocks.data(), blocks.size(), off,
                                     mixed_out.data(), 2u)) {
        return false;
    }
    for (uint32_t b = 0u; b < 3u; ++b) {
        const uint64_t kt = kK / 16u;
        for (uint32_t c = 0u; c < 8u; ++c) {
            std::vector<int8_t> col_ref(16u * kK, 0);
            const uint16_t* col_src =
                packed.data() + blocks[b].word_offset * 2u + c * kt * 8u * kRates[b];
            if (!exl3_decode_int8_rate_x2(col_src, kt, 1u, kRates[b], col_ref.data(), 1u)) {
                return false;
            }
            const int8_t* got = mixed_out.data() + (b * 8u + c) * 16u * kK;
            if (std::memcmp(got, col_ref.data(), col_ref.size()) != 0) {
                return false;
            }
        }
    }
    return true;
}

}

int main() {
    bool ok = true;
    for (unsigned threads : {1u, 4u}) {
        ok &= check("4bit", exl3_fixture::kTrellis0, exl3_fixture::kKt0, exl3_fixture::kNt0,
                    exl3_fixture::kBits0, exl3_fixture::kExpected0, threads);
        ok &= check("6bit", exl3_fixture::kTrellis1, exl3_fixture::kKt1, exl3_fixture::kNt1,
                    exl3_fixture::kBits1, exl3_fixture::kExpected1, threads);
    }
    for (uint32_t rate : {4u, 5u, 6u, 7u, 8u, 9u, 10u, 12u, 16u}) ok &= check_rate(rate);
    ok &= check_3bit_two_word_windows();
    ok &= check_all_mul24_states_signed_pack();
    ok &= check_fast_rate10_unpack();
    ok &= check_fast_rate12_unpack();
    ok &= check_5_6bit_layout_and_mixed_row_blocks();
    int8_t dummy[1];
    ok &= !shelf::quantization::exl3::exl3_decode_int8(exl3_fixture::kTrellis0, 2, 2, 9, dummy, 1);
    ok &= !shelf::quantization::exl3::exl3_decode_int8(nullptr, 2, 2, 4, dummy, 1);
    std::printf(ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}
