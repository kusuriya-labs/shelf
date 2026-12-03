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
    int8_t dummy[1];
    ok &= !shelf::quantization::exl3::exl3_decode_int8(exl3_fixture::kTrellis0, 2, 2, 9, dummy, 1);
    ok &= !shelf::quantization::exl3::exl3_decode_int8(nullptr, 2, 2, 4, dummy, 1);
    std::printf(ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}
