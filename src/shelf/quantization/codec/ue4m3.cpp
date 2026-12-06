#include <shelf/quantization/codec/ue4m3.h>

namespace shelf::quantization::codec {

namespace {

constexpr float scale_value(uint8_t e) {
    const uint32_t expf = e >> 3;
    const uint32_t man = e & 7;
    if (expf == 0) {
        return static_cast<float>(man) / 1024.0f;
    }
    if (expf >= 11) {
        return static_cast<float>(8 + man) * static_cast<float>(1u << (expf - 11));
    }
    return static_cast<float>(8 + man) / static_cast<float>(1u << (11 - expf));
}

}  // namespace

bool ue4m3_is_valid(uint8_t e) {
    return e <= 0x7e;
}

float ue4m3_to_fp32(uint8_t e) {
    return ue4m3_is_valid(e) ? scale_value(e) : 0.0f;
}

}  // namespace shelf::quantization::codec
