#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace shelf::kernel::detail::rotg4 {

inline constexpr uint32_t kSaltKQ = 11u;
inline constexpr uint32_t kSaltVO = 29u;
inline constexpr float kInvSqrt256 = 0.0625f;
inline constexpr float kInvSqrt128 = 0.08838834764831844f;
inline constexpr float kInv55 = 1.0f / 5.5f;
inline constexpr float kInv63 = 1.0f / 63.0f;
inline constexpr float kMidRiseMaxF32 = 15.0f / 5.5f;

// Gauss4 Lloyd-Max レベル（16値、N(0,1) 最適）
__device__ __constant__ inline float kG4F32[16] = {
    -2.7325895f, -2.0690172f, -1.6180464f, -1.2562312f,
    -0.9423404f, -0.6567591f, -0.3880483f, -0.1283950f,
     0.1283950f,  0.3880483f,  0.6567591f,  0.9423404f,
     1.2562312f,  1.6180464f,  2.0690172f,  2.7325895f,
};

__device__ __constant__ inline uint16_t kG4F16[16] = {
    0xC177u, 0xC023u, 0xBE79u, 0xBD06u,
    0xBB8Au, 0xB941u, 0xB635u, 0xB01Cu,
    0x301Cu, 0x3635u, 0x3941u, 0x3B8Au,
    0x3D06u, 0x3E79u, 0x4023u, 0x4177u,
};

// MidRise16 奇数整数レベル（-15..+15、実値は * (1/5.5) * s_vec * r_g / 63）
__device__ __constant__ inline uint16_t kM4OddF16[16] = {
    0xCB80u, 0xCA80u, 0xC980u, 0xC880u,
    0xC700u, 0xC500u, 0xC200u, 0xBC00u,
    0x3C00u, 0x4200u, 0x4500u, 0x4700u,
    0x4880u, 0x4980u, 0x4A80u, 0x4B80u,
};

// Gauss5 Lloyd-Max レベル（32値、N(0,1) 最適）
__device__ __constant__ inline float kG5F32[32] = {
    -3.2607324f, -2.6911197f, -2.3177395f, -2.0287285f,
    -1.7872332f, -1.5762280f, -1.3863404f, -1.2118044f,
    -1.0487833f, -0.8945651f, -0.7471357f, -0.6049336f,
    -0.4666995f, -0.3313783f, -0.1980518f, -0.0658897f,
     0.0658897f,  0.1980518f,  0.3313783f,  0.4666995f,
     0.6049336f,  0.7471357f,  0.8945651f,  1.0487833f,
     1.2118044f,  1.3863404f,  1.5762280f,  1.7872332f,
     2.0287285f,  2.3177395f,  2.6911197f,  3.2607324f,
};

__device__ __constant__ inline uint16_t kG5F16[32] = {
    0xC285u, 0xC162u, 0xC0A3u, 0xC00Fu,
    0xBF26u, 0xBE4Eu, 0xBD8Cu, 0xBCD9u,
    0xBC32u, 0xBB28u, 0xB9FAu, 0xB8D7u,
    0xB778u, 0xB54Du, 0xB256u, 0xAC38u,
    0x2C38u, 0x3256u, 0x354Du, 0x3778u,
    0x38D7u, 0x39FAu, 0x3B28u, 0x3C32u,
    0x3CD9u, 0x3D8Cu, 0x3E4Eu, 0x3F26u,
    0x400Fu, 0x40A3u, 0x4162u, 0x4285u,
};

// RHT-256 用の決定論的符号関数
__device__ __forceinline__ float sign_of(uint32_t index, uint32_t salt) {
    uint32_t x = index * 2654435761u + salt * 40503u + 12345u;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return (x & 1u) != 0u ? -1.0f : 1.0f;
}

__device__ __forceinline__ void wht8(float (&v)[8]) {
    for (uint32_t i = 0u; i < 8u; i += 2u) {
        const float a = v[i], b = v[i + 1u];
        v[i] = a + b;
        v[i + 1u] = a - b;
    }
    for (uint32_t i = 0u; i < 8u; i += 4u) {
        for (uint32_t j = 0u; j < 2u; ++j) {
            const float a = v[i + j], b = v[i + j + 2u];
            v[i + j] = a + b;
            v[i + j + 2u] = a - b;
        }
    }
    for (uint32_t j = 0u; j < 4u; ++j) {
        const float a = v[j], b = v[j + 4u];
        v[j] = a + b;
        v[j + 4u] = a - b;
    }
}

// 32 レーン × 8 要素/レーンの 256 次元直交 WHT（係数 1/16 でノルム保存）
__device__ __forceinline__ void wht32_warp(float (&v)[8], uint32_t lane) {
    wht8(v);
    for (uint32_t d = 1u; d <= 16u; d <<= 1u) {
        const bool hi = (lane & d) != 0u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float other = __shfl_xor(v[j], static_cast<int>(d), 32);
            v[j] = hi ? (other - v[j]) : (v[j] + other);
        }
    }
    for (uint32_t j = 0u; j < 8u; ++j) {
        v[j] *= kInvSqrt256;
    }
}

__device__ __forceinline__ void wht4(float (&v)[4]) {
    const float a0 = v[0] + v[1], a1 = v[0] - v[1];
    const float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
}

__device__ __forceinline__ void wht128_warp(float (&v)[4], uint32_t lane) {
    wht4(v);
    for (uint32_t d = 1u; d <= 16u; d <<= 1u) {
        const bool hi = (lane & d) != 0u;
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float other = __shfl_xor(v[j], static_cast<int>(d), 32);
            v[j] = hi ? (other - v[j]) : (v[j] + other);
        }
    }
    for (uint32_t j = 0u; j < 4u; ++j) {
        v[j] *= kInvSqrt128;
    }
}

__device__ __forceinline__ float sub8_sum(float v) {
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 4, 32);
    return v;
}

__device__ __forceinline__ float sub8_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    return v;
}

__device__ __forceinline__ float groups4_sum(float v) {
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 16, 32);
    return v;
}

__device__ __forceinline__ float groups4_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    return v;
}

__device__ __forceinline__ float sub4_sum(float v) {
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    return v;
}

__device__ __forceinline__ float sub4_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    return v;
}

__device__ __forceinline__ float groups_sum(float v) {
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 16, 32);
    return v;
}

__device__ __forceinline__ float groups_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    return v;
}

__device__ __forceinline__ uint32_t nearest_g4(float u) {
    const float a = fabsf(u);
    const uint32_t pos =
        static_cast<uint32_t>(a > 0.2582216f) +
        static_cast<uint32_t>(a > 0.5224037f) +
        static_cast<uint32_t>(a > 0.7995498f) +
        static_cast<uint32_t>(a > 1.0992858f) +
        static_cast<uint32_t>(a > 1.4371388f) +
        static_cast<uint32_t>(a > 1.8435318f) +
        static_cast<uint32_t>(a > 2.4008034f);
    return (u < 0.0f) ? (7u - pos) : (8u + pos);
}

__device__ __forceinline__ uint32_t nearest_m4(float z_odd) {
    // z_odd = x / (scale * kInv55)
    const int idx = static_cast<int>(lrintf((z_odd + 15.0f) * 0.5f));
    return static_cast<uint32_t>(idx < 0 ? 0 : (idx > 15 ? 15 : idx));
}

__device__ __forceinline__ uint32_t nearest_g5(float u) {
    const float a = fabsf(u);
    const uint32_t pos =
        static_cast<uint32_t>(a > 0.1319707f) +
        static_cast<uint32_t>(a > 0.2647151f) +
        static_cast<uint32_t>(a > 0.3990389f) +
        static_cast<uint32_t>(a > 0.5358166f) +
        static_cast<uint32_t>(a > 0.6760347f) +
        static_cast<uint32_t>(a > 0.8208504f) +
        static_cast<uint32_t>(a > 0.9716742f) +
        static_cast<uint32_t>(a > 1.1302938f) +
        static_cast<uint32_t>(a > 1.2990724f) +
        static_cast<uint32_t>(a > 1.4812841f) +
        static_cast<uint32_t>(a > 1.6817306f) +
        static_cast<uint32_t>(a > 1.9079809f) +
        static_cast<uint32_t>(a > 2.1732340f) +
        static_cast<uint32_t>(a > 2.5044296f) +
        static_cast<uint32_t>(a > 2.9759259f);
    return (u < 0.0f) ? (15u - pos) : (16u + pos);
}

// 8-byte RotG4 ヘッダ解析:
// bits[0..14] = positive FP16 s_vec
// bit[15]     = mode (0=Gauss, 1=MidRise16)
// bits[16..63]= 8 × 6-bit r_g (g=0..7)
__device__ __forceinline__ uint32_t unpack_rotg4_mode(uint64_t hdr) {
    return static_cast<uint32_t>((hdr >> 15u) & 1ull);
}

__device__ __forceinline__ float unpack_rotg4_eff_svec(uint64_t hdr) {
    const uint16_t hbits = static_cast<uint16_t>(hdr & 0x7FFFull);
    const float svec = __half2float(__ushort_as_half(hbits));
    const uint32_t mode = unpack_rotg4_mode(hdr);
    return mode != 0u ? (svec * (kInv55 * kInv63)) : svec;
}

__device__ __forceinline__ uint32_t unpack_rotg4_rg(uint64_t hdr, uint32_t group) {
    return static_cast<uint32_t>((hdr >> (16u + group * 6u)) & 0x3Full);
}

__device__ __forceinline__ __half make_rg_scale_f16(uint32_t r_g, uint32_t mode) {
    // MidRise16: r_g は厳密整数 [0..63]（inv55 * inv63 は eff_svec に畳み込み）
    // Gauss: r_g / 63.0f
    const float f = mode != 0u ? static_cast<float>(r_g)
                               : (static_cast<float>(r_g) * kInv63);
    return __float2half(f);
}

__device__ __forceinline__ uint64_t load_rotg4_hdr(const uint8_t* slot_ptr,
                                                   uint32_t slot_bytes) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(slot_ptr + slot_bytes - 8u);
    return static_cast<uint64_t>(p[0]) | (static_cast<uint64_t>(p[1]) << 32u);
}

__device__ __forceinline__ void store_rotg4_hdr(uint8_t* slot_ptr,
                                                uint32_t slot_bytes,
                                                uint64_t hdr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(slot_ptr + slot_bytes - 8u);
    p[0] = static_cast<uint32_t>(hdr & 0xFFFFFFFFull);
    p[1] = static_cast<uint32_t>(hdr >> 32u);
}

// 136B/168B スロット 1 ベクトル分を 256 要素（各スレッド 1 要素、shared memory 0B）へ復号（まだ逆 RHT 前）
__device__ __forceinline__ float decode_rotg4_rot_elem(
    const uint8_t* slot_ptr,
    uint32_t bits,
    uint32_t dim) {
    const uint32_t slot_bytes = (bits == 5u) ? 168u : 136u;
    const uint64_t hdr = load_rotg4_hdr(slot_ptr, slot_bytes);
    const uint32_t mode = unpack_rotg4_mode(hdr);
    const uint32_t g = dim >> 5u;
    const uint32_t rg = unpack_rotg4_rg(hdr, g);
    const float eff_svec = unpack_rotg4_eff_svec(hdr);
    const float rg_scale = (mode != 0u) ? static_cast<float>(rg)
                                        : (static_cast<float>(rg) * kInv63);
    const uint8_t packed = slot_ptr[dim >> 1u];
    const uint32_t low4 = ((dim & 1u) != 0u) ? (packed >> 4u) : (packed & 0xFu);
    if (bits == 5u) {
        const uint32_t* msb_words = reinterpret_cast<const uint32_t*>(slot_ptr + 128u);
        const uint32_t msb = (msb_words[g] >> (dim & 31u)) & 1u;
        const uint32_t code5 = low4 | (msb << 4u);
        return kG5F32[code5] * (rg_scale * eff_svec);
    }
    if (mode != 0u) {
        const float odd = static_cast<float>(static_cast<int>(low4) * 2 - 15);
        return odd * (rg_scale * eff_svec);
    }
    return kG4F32[low4] * (rg_scale * eff_svec);
}

// 136B/168B スロットから 1 レーン分（lane*8 .. lane*8+7）を高速復号（逆 RHT 前）
__device__ __forceinline__ void decode_rotg4_rot8(
    const uint8_t* slot_ptr,
    uint32_t bits,
    uint32_t lane,
    float (&out)[8]) {
    const uint32_t slot_bytes = (bits == 5u) ? 168u : 136u;
    const uint64_t hdr = load_rotg4_hdr(slot_ptr, slot_bytes);
    const uint32_t mode = unpack_rotg4_mode(hdr);
    const uint32_t g = lane >> 2u;
    const uint32_t rg = unpack_rotg4_rg(hdr, g);
    const float eff_svec = unpack_rotg4_eff_svec(hdr);
    const float rg_scale = (mode != 0u) ? static_cast<float>(rg)
                                        : (static_cast<float>(rg) * kInv63);
    const float group_scale = rg_scale * eff_svec;
    const uint32_t w4 = reinterpret_cast<const uint32_t*>(slot_ptr)[lane];
    if (bits == 5u) {
        const uint32_t msb_w = reinterpret_cast<const uint32_t*>(slot_ptr + 128u)[g];
        const uint32_t msb8 = (msb_w >> ((lane & 3u) * 8u)) & 0xFFu;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t code5 = ((w4 >> (e * 4u)) & 0xFu) | (((msb8 >> e) & 1u) << 4u);
            out[e] = kG5F32[code5] * group_scale;
        }
    } else if (mode != 0u) {
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t low4 = (w4 >> (e * 4u)) & 0xFu;
            out[e] = static_cast<float>(static_cast<int>(low4) * 2 - 15) * group_scale;
        }
    } else {
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            out[e] = kG4F32[(w4 >> (e * 4u)) & 0xFu] * group_scale;
        }
    }
}

__device__ __forceinline__ float decode_rotg4_128_rot_elem(
    const uint8_t* slot_ptr,
    uint32_t bits,
    uint32_t dim) {
    const uint32_t slot_bytes = (bits == 5u) ? 88u : 72u;
    const uint64_t hdr = load_rotg4_hdr(slot_ptr, slot_bytes);
    const uint32_t mode = unpack_rotg4_mode(hdr);
    const uint32_t g = dim >> 5u;
    const uint32_t rg = unpack_rotg4_rg(hdr, g);
    const float eff_svec = unpack_rotg4_eff_svec(hdr);
    const float rg_scale = (mode != 0u) ? static_cast<float>(rg)
                                        : (static_cast<float>(rg) * kInv63);
    const uint8_t packed = slot_ptr[dim >> 1u];
    const uint32_t low4 = ((dim & 1u) != 0u) ? (packed >> 4u) : (packed & 0xFu);
    if (bits == 5u) {
        const uint32_t* msb_words = reinterpret_cast<const uint32_t*>(slot_ptr + 64u);
        const uint32_t msb = (msb_words[g] >> (dim & 31u)) & 1u;
        const uint32_t code5 = low4 | (msb << 4u);
        return kG5F32[code5] * (rg_scale * eff_svec);
    }
    if (mode != 0u) {
        const float odd = static_cast<float>(static_cast<int>(low4) * 2 - 15);
        return odd * (rg_scale * eff_svec);
    }
    return kG4F32[low4] * (rg_scale * eff_svec);
}

__device__ __forceinline__ void decode_rotg4_128_rot4(
    const uint8_t* slot_ptr,
    uint32_t bits,
    uint32_t lane,
    float (&out)[4]) {
    const uint32_t slot_bytes = (bits == 5u) ? 88u : 72u;
    const uint64_t hdr = load_rotg4_hdr(slot_ptr, slot_bytes);
    const uint32_t mode = unpack_rotg4_mode(hdr);
    const uint32_t g = lane >> 3u;
    const uint32_t rg = unpack_rotg4_rg(hdr, g);
    const float eff_svec = unpack_rotg4_eff_svec(hdr);
    const float rg_scale = (mode != 0u) ? static_cast<float>(rg)
                                        : (static_cast<float>(rg) * kInv63);
    const float group_scale = rg_scale * eff_svec;
    const uint32_t w2 = reinterpret_cast<const uint16_t*>(slot_ptr)[lane];
    if (bits == 5u) {
        const uint32_t msb_w = reinterpret_cast<const uint32_t*>(slot_ptr + 64u)[g];
        const uint32_t msb4 = (msb_w >> ((lane & 7u) * 4u)) & 0xFu;
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t code5 = ((w2 >> (e * 4u)) & 0xFu) | (((msb4 >> e) & 1u) << 4u);
            out[e] = kG5F32[code5] * group_scale;
        }
    } else if (mode != 0u) {
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t low4 = (w2 >> (e * 4u)) & 0xFu;
            out[e] = static_cast<float>(static_cast<int>(low4) * 2 - 15) * group_scale;
        }
    } else {
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            out[e] = kG4F32[(w2 >> (e * 4u)) & 0xFu] * group_scale;
        }
    }
}

}  // namespace shelf::kernel::detail::rotg4
