#include <shelf/quantization/srd/srd.h>

#include <algorithm>
#include <cstring>
#include <thread>
#include <vector>

namespace shelf::quantization::srd {

namespace {

inline uint32_t umul24_cpu(uint32_t a, uint32_t b) noexcept {
    return static_cast<uint32_t>(
        static_cast<uint64_t>(a & 0xFFFFFFu) * static_cast<uint64_t>(b & 0xFFFFFFu));
}

inline uint32_t decode_group_i8x4(
    uint32_t idx, uint32_t seed, uint32_t mul, const int32_t* tp_biased, uint32_t dmode) noexcept {
    const uint32_t prod = umul24_cpu(seed, mul);
    const uint32_t d = (dmode == 0u) ? (prod & 0x3F3F3F3Fu) : ((prod >> 2) & 0x3F3F3F3Fu);
    return (static_cast<uint32_t>(tp_biased[idx]) + d) ^ 0x80808080u;
}

inline uint32_t srdt_dither6x4_v31_cpu(uint32_t st_raw, uint32_t lane_salt, uint32_t k_salt) noexcept {
    const uint32_t u = st_raw ^ lane_salt ^ k_salt;
    uint32_t h = umul24_cpu(u, 0x9E3779u);
    h = umul24_cpu(h ^ (h >> 16u), 0x85EBCDu);
    return h & 0x3F3F3F3Fu;
}

inline uint32_t load_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline constexpr uint32_t kSrdtKSalts[8] = {
    0x85EBCDu, 0x0BD79Au, 0x91C367u, 0x17AF34u,
    0x9D9B01u, 0x2386CEu, 0xA9729Bu, 0x2F5E68u,
};

inline void store_i8x4(int8_t* dst, uint32_t packed) noexcept {
    dst[0] = static_cast<int8_t>(packed & 0xFFu);
    dst[1] = static_cast<int8_t>((packed >> 8) & 0xFFu);
    dst[2] = static_cast<int8_t>((packed >> 16) & 0xFFu);
    dst[3] = static_cast<int8_t>((packed >> 24) & 0xFFu);
}

void decode_srdt_4b_band_cpu(
    const uint8_t* src,
    const int32_t* tp_biased,
    uint64_t n_rows,
    uint64_t k,
    int8_t* out) noexcept {
    const uint64_t n_words = k / kSrdBlockWeights;
    const uint64_t n_rg = n_rows / kSrdtV3TileN;
    for (uint64_t w = 0u; w < n_words; ++w) {
        const uint64_t k0 = w * kSrdBlockWeights;
        for (uint64_t rg = 0u; rg < n_rg; ++rg) {
            const uint64_t r_base = rg * kSrdtV3TileN;
            uint32_t prev_lo = 0u;
            for (uint32_t lane = 0u; lane < kSrdtV3TileN; ++lane) {
                const uint64_t r = r_base + lane;
                const uint32_t lane_salt = (lane * 0x9E3779u) & 0xFFFFFFu;
                const uint8_t* p = src + (w * n_rows + r) * 16u;
                const uint32_t lo = load_u32_le(p + 0u);
                const uint32_t m0 = load_u32_le(p + 4u);
                const uint32_t m1 = load_u32_le(p + 8u);
                const uint32_t m2 = load_u32_le(p + 12u);
                const uint64_t pair64 = (static_cast<uint64_t>(prev_lo) << 32u) | static_cast<uint64_t>(lo);
                prev_lo = lo;
                const uint32_t p12s[8] = {
                    m0 & 0xFFFu,
                    (m0 >> 12u) & 0xFFFu,
                    ((m0 >> 24u) | (m1 << 8u)) & 0xFFFu,
                    (m1 >> 4u) & 0xFFFu,
                    (m1 >> 16u) & 0xFFFu,
                    ((m1 >> 28u) | (m2 << 4u)) & 0xFFFu,
                    (m2 >> 8u) & 0xFFFu,
                    (m2 >> 20u) & 0xFFFu,
                };
                int8_t* dst = out + r * k + k0;
                for (uint32_t q = 0u; q < 8u; ++q) {
                    const uint32_t st16 = static_cast<uint32_t>((pair64 >> (28u - 4u * q)) & 0xFFFFu);
                    const uint32_t d = srdt_dither6x4_v31_cpu(st16, lane_salt, kSrdtKSalts[q]);
                    const uint32_t q4 = (static_cast<uint32_t>(tp_biased[p12s[q]]) + d) ^ 0x80808080u;
                    store_i8x4(dst + q * 4u, q4);
                }
            }
        }
    }
}

void decode_srdt_5b_band_cpu(
    const uint8_t* st2_src,
    const uint8_t* m0_src,
    const uint8_t* m12_src,
    const int32_t* tp_biased,
    uint64_t n_rows,
    uint64_t k,
    int8_t* out) noexcept {
    const uint64_t n_words = k / kSrdBlockWeights;
    const uint64_t n_rg = n_rows / kSrdtV3TileN;
    for (uint64_t w = 0u; w < n_words; ++w) {
        const uint64_t k0 = w * kSrdBlockWeights;
        for (uint64_t rg = 0u; rg < n_rg; ++rg) {
            const uint64_t r_base = rg * kSrdtV3TileN;
            uint32_t prev_sy = 0u;
            for (uint32_t lane = 0u; lane < kSrdtV3TileN; ++lane) {
                const uint64_t r = r_base + lane;
                const uint32_t lane_salt = (lane * 0x9E3779u) & 0xFFFFFFu;
                const uint64_t idx_wm = w * n_rows + r;
                const uint32_t sx = load_u32_le(st2_src + idx_wm * 8u + 0u);
                const uint32_t sy = load_u32_le(st2_src + idx_wm * 8u + 4u);
                const uint32_t m0 = load_u32_le(m0_src + idx_wm * 4u);
                const uint32_t m1 = load_u32_le(m12_src + idx_wm * 8u + 0u);
                const uint32_t m2 = load_u32_le(m12_src + idx_wm * 8u + 4u);
                const uint32_t st_arr[8] = {
                    ((prev_sy << 8u) | (sx >> 24u)) & 0xFFFFFFu,
                    ((prev_sy << 16u) | (sx >> 16u)) & 0xFFFFFFu,
                    (sx >> 8u) & 0xFFFFFFu,
                    sx & 0xFFFFFFu,
                    ((sx << 8u) | (sy >> 24u)) & 0xFFFFFFu,
                    ((sx << 16u) | (sy >> 16u)) & 0xFFFFFFu,
                    (sy >> 8u) & 0xFFFFFFu,
                    sy & 0xFFFFFFu,
                };
                prev_sy = sy;
                const uint32_t p12s[8] = {
                    m0 & 0xFFFu,
                    (m0 >> 12u) & 0xFFFu,
                    ((m0 >> 24u) | (m1 << 8u)) & 0xFFFu,
                    (m1 >> 4u) & 0xFFFu,
                    (m1 >> 16u) & 0xFFFu,
                    ((m1 >> 28u) | (m2 << 4u)) & 0xFFFu,
                    (m2 >> 8u) & 0xFFFu,
                    (m2 >> 20u) & 0xFFFu,
                };
                int8_t* dst = out + r * k + k0;
                for (uint32_t q = 0u; q < 8u; ++q) {
                    const uint32_t d = srdt_dither6x4_v31_cpu(st_arr[q], lane_salt, kSrdtKSalts[q]);
                    const uint32_t q4 = (static_cast<uint32_t>(tp_biased[p12s[q]]) + d) ^ 0x80808080u;
                    store_i8x4(dst + q * 4u, q4);
                }
            }
        }
    }
}

void decode_srdt_3b_band_cpu(
    const uint8_t* st_src,
    const uint8_t* pv_src,
    const int32_t* tp_biased,
    uint64_t n_rows,
    uint64_t k,
    int8_t* out) noexcept {
    const uint64_t n_words = k / kSrdBlockWeights;
    const uint64_t n_rg = n_rows / kSrdtV3TileN;
    for (uint64_t w = 0u; w < n_words; ++w) {
        const uint64_t k0 = w * kSrdBlockWeights;
        for (uint64_t rg = 0u; rg < n_rg; ++rg) {
            const uint64_t r_base = rg * kSrdtV3TileN;
            uint32_t prev_lo = 0u;
            for (uint32_t lane = 0u; lane < kSrdtV3TileN; ++lane) {
                const uint64_t r = r_base + lane;
                const uint32_t lane_salt = (lane * 0x9E3779u) & 0xFFFFFFu;
                const uint64_t idx_wm = w * n_rows + r;
                const uint32_t lo = load_u32_le(st_src + idx_wm * 4u);
                const uint32_t pv0 = load_u32_le(pv_src + idx_wm * 8u + 0u);
                const uint32_t pv1 = load_u32_le(pv_src + idx_wm * 8u + 4u);
                const uint64_t pair64 = (static_cast<uint64_t>(prev_lo) << 32u) | static_cast<uint64_t>(lo);
                prev_lo = lo;
                int8_t* dst = out + r * k + k0;
                for (uint32_t q = 0u; q < 8u; ++q) {
                    const uint32_t st16 = static_cast<uint32_t>((pair64 >> (28u - 4u * q)) & 0xFFFFu);
                    const uint32_t pv = (q < 4u) ? pv0 : pv1;
                    const uint32_t idx = (pv >> ((q & 3u) * 8u)) & 0xFFu;
                    const uint32_t d = srdt_dither6x4_v31_cpu(st16, lane_salt, kSrdtKSalts[q]);
                    const uint32_t q4 = (static_cast<uint32_t>(tp_biased[idx]) + d) ^ 0x80808080u;
                    store_i8x4(dst + q * 4u, q4);
                }
            }
        }
    }
}

}

void srdt_v3_decode_3band_cpu(
    const uint8_t* payload,
    const int32_t* tp_biased,
    uint64_t k,
    uint64_t n_den,
    uint64_t n_mid,
    uint64_t n_base,
    uint32_t base_bits,
    int8_t* out) noexcept {
    const uint64_t n_words = k / kSrdBlockWeights;
    uint64_t off = 0u;
    if (n_den > 0u) {
        const uint8_t* den_lo = payload + off;
        off += n_words * n_den * 16u;
        const uint8_t* den_hi = payload + off;
        off += n_words * n_den * 16u;
        for (uint64_t w = 0u; w < n_words; ++w) {
            const uint64_t k0 = w * kSrdBlockWeights;
            for (uint64_t r = 0u; r < n_den; ++r) {
                std::memcpy(out + r * k + k0, den_lo + (w * n_den + r) * 16u, 16u);
                std::memcpy(out + r * k + k0 + 16u, den_hi + (w * n_den + r) * 16u, 16u);
            }
        }
    }
    if (n_mid > 0u) {
        if (base_bits == 4u) {
            const uint8_t* s5_st2 = payload + off;
            off += n_words * n_mid * 8u;
            const uint8_t* s5_m0 = payload + off;
            off += n_words * n_mid * 4u;
            const uint8_t* s5_m12 = payload + off;
            off += n_words * n_mid * 8u;
            decode_srdt_5b_band_cpu(s5_st2, s5_m0, s5_m12, tp_biased, n_mid, k, out + n_den * k);
        } else {
            const uint8_t* s4_u4 = payload + off;
            off += n_words * n_mid * 16u;
            decode_srdt_4b_band_cpu(s4_u4, tp_biased, n_mid, k, out + n_den * k);
        }
    }
    if (n_base > 0u) {
        if (base_bits == 4u) {
            const uint8_t* s4_u4 = payload + off;
            decode_srdt_4b_band_cpu(s4_u4, tp_biased, n_base, k, out + (n_den + n_mid) * k);
        } else {
            const uint8_t* s3_st = payload + off;
            off += n_words * n_base * 4u;
            const uint8_t* s3_pv = payload + off;
            decode_srdt_3b_band_cpu(s3_st, s3_pv, tp_biased, n_base, k, out + (n_den + n_mid) * k);
        }
    }
}

void srd_decode_block_cpu(
    const uint32_t w[4],
    const int32_t* tp_biased,
    uint32_t dmode,
    int8_t out[32]) noexcept {
    const uint32_t s_a = w[0] & 0x3FFFFFu;
    const uint32_t s_b = w[0] >> 10;

    {
        const uint32_t lo_w = w[1];
        const uint32_t hi_w = w[2];
        const uint32_t idx0 = lo_w & 0xFFFu;
        const uint32_t idx1 = (lo_w >> 12) & 0xFFFu;
        const uint32_t idx2 = ((lo_w >> 24) | ((hi_w & 0xFu) << 8)) & 0xFFFu;
        const uint32_t idx3 = (hi_w >> 4) & 0xFFFu;
        store_i8x4(out + 0, decode_group_i8x4(idx0, s_a, kSrdM0[0], tp_biased, dmode));
        store_i8x4(out + 4, decode_group_i8x4(idx1, s_a, kSrdM0[1], tp_biased, dmode));
        store_i8x4(out + 16, decode_group_i8x4(idx2, s_b, kSrdM0[0], tp_biased, dmode));
        store_i8x4(out + 20, decode_group_i8x4(idx3, s_b, kSrdM0[1], tp_biased, dmode));
    }

    {
        const uint32_t lo_w = w[3];
        const uint32_t hi_w = w[2] >> 16;
        const uint32_t idx0 = lo_w & 0xFFFu;
        const uint32_t idx1 = (lo_w >> 12) & 0xFFFu;
        const uint32_t idx2 = ((lo_w >> 24) | ((hi_w & 0xFu) << 8)) & 0xFFFu;
        const uint32_t idx3 = (hi_w >> 4) & 0xFFFu;
        store_i8x4(out + 8, decode_group_i8x4(idx0, s_a, kSrdM0[2], tp_biased, dmode));
        store_i8x4(out + 12, decode_group_i8x4(idx1, s_a, kSrdM0[3], tp_biased, dmode));
        store_i8x4(out + 24, decode_group_i8x4(idx2, s_b, kSrdM0[2], tp_biased, dmode));
        store_i8x4(out + 28, decode_group_i8x4(idx3, s_b, kSrdM0[3], tp_biased, dmode));
    }
}

void srd_repack_payload_to_tiles(
    const uint32_t* src,
    uint32_t* dst,
    uint64_t n_srd,
    uint64_t k_blocks) {
    const uint64_t n_tiles = n_srd / kSrdTileN;
    if (n_tiles == 0u || k_blocks == 0u) return;

    auto worker = [&](uint64_t t_begin, uint64_t t_end) {
        for (uint64_t nt = t_begin; nt < t_end; ++nt) {
            const uint64_t row_base = nt * kSrdTileN;
            uint32_t* tile_dst = dst + nt * k_blocks * kSrdTileN * 4u;
            for (uint64_t kb = 0; kb < k_blocks; ++kb) {
                uint32_t* kb_dst = tile_dst + kb * kSrdTileN * 4u;
                for (uint64_t r = 0; r < kSrdTileN; ++r) {
                    const uint32_t* row_src = src + ((row_base + r) * k_blocks + kb) * 4u;
                    std::memcpy(kb_dst + r * 4u, row_src, 16u);
                }
            }
        }
    };

    const uint64_t total_blocks = n_srd * k_blocks;
    const unsigned hw = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    if (total_blocks < 65536u || hw <= 1u || n_tiles < 8u) {
        worker(0, n_tiles);
        return;
    }

    const uint64_t num_threads = std::min<uint64_t>(hw, n_tiles);
    std::vector<std::thread> threads;
    threads.reserve(num_threads);
    const uint64_t chunk = (n_tiles + num_threads - 1u) / num_threads;
    for (uint64_t ti = 0; ti < num_threads; ++ti) {
        const uint64_t b = ti * chunk;
        const uint64_t e = std::min(n_tiles, b + chunk);
        if (b < e) {
            threads.emplace_back(worker, b, e);
        }
    }
    for (auto& th : threads) {
        th.join();
    }
}

void srd_repack_dense_to_tiles(
    const int8_t* src,
    uint8_t* dst,
    uint64_t dense_rows,
    uint64_t k) {
    const uint64_t n_tiles = dense_rows / kSrdTileN;
    const uint64_t k_blocks = k / kSrdBlockWeights;
    if (n_tiles == 0u || k_blocks == 0u) return;

    for (uint64_t nt = 0; nt < n_tiles; ++nt) {
        const uint64_t row_base = nt * kSrdTileN;
        uint8_t* tile_dst = dst + nt * k_blocks * 32u * 16u;
        for (uint64_t kb = 0; kb < k_blocks; ++kb) {
            uint8_t* kb_dst = tile_dst + kb * 32u * 16u;
            const uint64_t k_base = kb * kSrdBlockWeights;
            for (uint64_t lane = 0; lane < 32u; ++lane) {
                const uint64_t r = lane & 15u;
                const uint64_t sub_half = lane >> 4;
                const int8_t* row_ptr = src + (row_base + r) * k + k_base;
                uint8_t* lane_dst = kb_dst + lane * 16u;
                std::memcpy(lane_dst, row_ptr + sub_half * 8u, 8u);
                std::memcpy(lane_dst + 8u, row_ptr + 16u + sub_half * 8u, 8u);
            }
        }
    }
}

bool srd_invert_row_perm(
    const int64_t* inv_row_perm,
    int32_t* row_perm,
    uint64_t n) {
    if (n == 0u || n > 0x7FFFFFFFu) return false;
    std::vector<uint8_t> seen(n, 0u);
    for (uint64_t orig = 0; orig < n; ++orig) {
        const int64_t perm = inv_row_perm[orig];
        if (perm < 0 || static_cast<uint64_t>(perm) >= n) {
            return false;
        }
        const uint64_t p = static_cast<uint64_t>(perm);
        if (seen[p] != 0u) {
            return false;
        }
        seen[p] = 1u;
        row_perm[p] = static_cast<int32_t>(orig);
    }
    return true;
}

}
