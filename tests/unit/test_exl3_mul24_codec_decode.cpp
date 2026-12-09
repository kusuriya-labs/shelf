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
    int8_t dummy[1];
    ok &= !shelf::quantization::exl3::exl3_decode_int8(exl3_fixture::kTrellis0, 2, 2, 9, dummy, 1);
    ok &= !shelf::quantization::exl3::exl3_decode_int8(nullptr, 2, 2, 4, dummy, 1);
    std::printf(ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}
