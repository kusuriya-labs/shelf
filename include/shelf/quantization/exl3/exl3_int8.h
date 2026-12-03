#pragma once

#include <cstddef>
#include <cstdint>

namespace shelf::quantization::exl3 {

// EXL3-INT8 (mul24 codebook, fixed int8 grid, WMMA B-fragment tile order). Specification and the golden
// NumPy reference live in rocm_exl3 (doc/exl3_int8.md, research/codebook, exllamav3/util/exl3_int8_ref.py).
//
//   weight = q * kExl3Int8GridStep,   q = (B - 509) >> 2   in [-128, 127]
//   B      = sum of the four bytes of (state * 0xDCD12D)  (uint32 wraparound)
//   tile position of stream index t: row k = 8 * (t / 128) + t % 8, column n = (t / 8) % 16
constexpr float kExl3Int8GridStep = 4.0f * 887.0f / 131072.0f;
constexpr uint32_t kExl3TileDim = 16;
// The marker tensor of an EXL3 matrix holds the codebook multiplier, which names the format.
constexpr uint32_t kExl3Mul24Multiplier = 0xDCD12Du;

struct RateBlock {
    uint64_t word_offset;
    uint32_t rate_x2;
    uint32_t reserved = 0;
};

constexpr bool exl3_valid_rate_x2(uint32_t rate_x2) {
    return ((rate_x2 & 1u) == 0u && rate_x2 >= 2u && rate_x2 <= 16u) ||
           rate_x2 == 5u || rate_x2 == 7u || rate_x2 == 9u;
}

inline bool exl3_valid_row_blocks(uint64_t k, uint64_t n, const RateBlock* blocks,
                                   size_t count, uint64_t packed_words) {
    if (!blocks || !k || !n || k > UINT32_MAX || n > UINT32_MAX || k % 128u || n % 128u ||
        count != n / 128u + 1u || blocks[0].word_offset != 0 || packed_words > SIZE_MAX / 4u)
        return false;
    for (size_t b = 0; b + 1u < count; ++b) {
        const uint64_t offset = blocks[b].word_offset;
        const uint32_t rate = blocks[b].rate_x2;
        if (!exl3_valid_rate_x2(rate) || offset > packed_words) return false;
        const uint64_t words = 2u * k * rate;
        if (words > packed_words - offset || blocks[b+1u].word_offset != offset + words) return false;
    }
    return blocks[count-1u].word_offset == packed_words;
}

bool exl3_decode_int8_row_blocks(const uint16_t* trellis, uint64_t k, uint64_t n,
                                 const RateBlock* blocks, size_t count, uint64_t packed_words,
                                 int8_t* out, unsigned threads);

bool exl3_decode_int8_rate_x2(
    const uint16_t* trellis, uint64_t kt, uint64_t nt, uint32_t rate_x2, int8_t* out, unsigned threads);

bool exl3_tiles_to_nmajor_rate_x2(
    const uint16_t* src, uint64_t kt, uint64_t nt, uint32_t rate_x2, uint16_t* dst, unsigned threads);

// trellis: uint16[kt][nt][16 * bits], little endian, one 16x16 tile per [kt][nt].
// out:     int8[nt * 16][kt * 16], row = output n, column = input k (K contiguous).
// Returns false on an invalid argument (bits outside 1..8, null pointers).
bool exl3_decode_int8(
    const uint16_t* trellis,
    uint64_t kt,
    uint64_t nt,
    uint32_t bits,
    int8_t* out,
    unsigned threads);

// Resident layout of an INT8 trellis: whole 16x16 tiles reordered from the file's [kt][nt] to [nt][kt], so a wave
// that walks K reads one contiguous stream (a [kt][nt] walk strides by a whole tile row and ran about 20% slower
// on a weight set that does not fit the cache). src and dst are uint16[kt * nt * 16 * bits].
bool exl3_tiles_to_nmajor(
    const uint16_t* src,
    uint64_t kt,
    uint64_t nt,
    uint32_t bits,
    uint16_t* dst,
    unsigned threads);

}
