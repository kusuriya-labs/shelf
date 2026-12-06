#include <shelf/quantization/exl3/exl3.h>

#include <cstring>

namespace shelf::quantization::exl3 {
float f32_from_f16_bits(uint16_t bits) {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
    uint32_t exponent = (bits >> 10) & 0x1Fu;
    uint32_t mantissa = bits & 0x3FFu;
    uint32_t out = 0;
    if (exponent == 0) {
        if (mantissa == 0) {
            out = sign;
        } else {
            int shift = 0;
            while ((mantissa & 0x400u) == 0) {
                mantissa <<= 1;
                ++shift;
            }
            mantissa &= 0x3FFu;
            const uint32_t exp32 = static_cast<uint32_t>(127 - 14 - shift);
            out = sign | (exp32 << 23) | (mantissa << 13);
        }
    } else if (exponent == 0x1Fu) {
        out = sign | 0x7F800000u | (mantissa << 13);
    } else {
        const uint32_t exp32 = exponent + (127u - 15u);
        out = sign | (exp32 << 23) | (mantissa << 13);
    }
    float value = 0.0f;
    std::memcpy(&value, &out, sizeof(value));
    return value;
}

uint64_t trellis_bytes(uint32_t k, uint32_t n, uint32_t ka, bool half) {
    if ((k % kTileSide) != 0u || (n % kTileSide) != 0u) return 0;
    const uint64_t tiles = static_cast<uint64_t>(k / kTileSide) * (n / kTileSide);
    return tiles * words_per_tile(ka, half) * sizeof(uint16_t);
}

}
