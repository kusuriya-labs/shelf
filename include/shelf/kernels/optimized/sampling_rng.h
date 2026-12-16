#pragma once

#include <cmath>
#include <cstdint>

#if defined(__HIPCC__)
#define SHELF_SAMPLING_HD __host__ __device__ __forceinline__
#else
#define SHELF_SAMPLING_HD inline
#endif

namespace shelf::kernel {

SHELF_SAMPLING_HD uint64_t sampling_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

SHELF_SAMPLING_HD uint64_t sampling_rng_bits(
    uint64_t seed,
    uint64_t sample_index,
    uint64_t attempt,
    uint64_t token_id) {
    uint64_t h = sampling_splitmix64(seed + 0x243F6A8885A308D3ull);
    h = sampling_splitmix64(h ^ (sample_index * 0x9E3779B97F4A7C15ull));
    h = sampling_splitmix64(h ^ (attempt * 0xC2B2AE3D27D4EB4Full));
    h = sampling_splitmix64(h ^ (token_id + 0x165667B19E3779F9ull));
    return h;
}

SHELF_SAMPLING_HD float sampling_uniform(
    uint64_t seed,
    uint64_t sample_index,
    uint64_t attempt,
    uint64_t token_id) {
    const uint32_t bits =
        static_cast<uint32_t>(sampling_rng_bits(seed, sample_index, attempt, token_id));
    const float u = (static_cast<float>(bits) + 0.5f) * 0x1p-32f;
    return ::fminf(u, 0x1.fffffep-1f);
}

SHELF_SAMPLING_HD float sampling_gumbel(float u) {
    return -::logf(-::logf(u));
}

}

#undef SHELF_SAMPLING_HD
