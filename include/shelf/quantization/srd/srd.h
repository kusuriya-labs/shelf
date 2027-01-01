#pragma once

#include <cstdint>

namespace shelf::quantization::srd {

inline constexpr uint32_t kSrdBlockWeights = 32u;
inline constexpr uint32_t kSrdCodebookSize = 4096u;
inline constexpr uint32_t kSrdTileN = 16u;
inline constexpr uint32_t kSrdtV3TileN = 32u;
inline constexpr uint32_t kSrdM0[4] = {0x9E3779u, 0x85EBCDu, 0xC2B2AFu, 0x6B43A9u};

inline constexpr bool srd_valid_had_k(uint32_t had_k) noexcept {
    return had_k == 1u || had_k == 64u || had_k == 128u;
}

inline constexpr bool srd_valid_had_n(uint32_t had_n) noexcept {
    return had_n == 1u || had_n == 16u || had_n == 32u || had_n == 64u || had_n == 128u;
}

inline constexpr uint64_t srdt_v3_payload_bytes(
    uint64_t k,
    uint64_t n_den,
    uint64_t n_mid,
    uint64_t n_base,
    uint32_t base_bits) noexcept {
    const uint64_t n_words = k / kSrdBlockWeights;
    const uint64_t mid_bits = (base_bits == 4u) ? 5u : 4u;
    return n_words * (n_den * 32u + n_mid * (mid_bits * 4u) + n_base * (static_cast<uint64_t>(base_bits) * 4u));
}

void srd_decode_block_cpu(
    const uint32_t w[4],
    const int32_t* tp_biased,
    uint32_t dmode,
    int8_t out[32]) noexcept;

void srdt_v3_decode_3band_cpu(
    const uint8_t* payload,
    const int32_t* tp_biased,
    uint64_t k,
    uint64_t n_den,
    uint64_t n_mid,
    uint64_t n_base,
    uint32_t base_bits,
    int8_t* out) noexcept;

void srd_repack_payload_to_tiles(
    const uint32_t* src,
    uint32_t* dst,
    uint64_t n_srd,
    uint64_t k_blocks);

void srd_repack_dense_to_tiles(
    const int8_t* src,
    uint8_t* dst,
    uint64_t dense_rows,
    uint64_t k);

bool srd_invert_row_perm(
    const int64_t* inv_row_perm,
    int32_t* row_perm,
    uint64_t n);

}
