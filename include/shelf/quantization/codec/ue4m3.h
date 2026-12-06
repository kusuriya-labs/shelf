#pragma once
#include <cstdint>

namespace shelf::quantization::codec {

// Finite unsigned E4M3 (UE4M3) scale helpers. Valid scale bytes are 0x00..0x7e.
bool ue4m3_is_valid(uint8_t e);
float ue4m3_to_fp32(uint8_t e);

}  // namespace shelf::quantization::codec
