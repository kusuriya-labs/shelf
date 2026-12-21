#include <shelf/kernels/fused/exl3/grouped.h>
#include <shelf/kernels/fused/moe/router.h>
#include <shelf/kernels/optimized/detail/device_arch.h>
#include <shelf/kernels/optimized/detail/lds_barrier_device.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/kernels/optimized/linear/exl3_family/fwht.h>
#include <shelf/kernels/optimized/linear/exl3_family/group_plan.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/unpack_fast.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/quantization/exl3/exl3_mod4.h>
#include <shelf/core/memory/types.h>
#if defined(SHELF_GPU_MCU_HSACO)
#include <shelf/components/gpu_mcu/infrastructure/mcu_chain.h>
#include <shelf/components/gpu_mcu/workers/moe_worker_abi.h>
#endif
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <type_traits>

namespace shelf::kernel {
namespace {

using f32x8_t = float __attribute__((ext_vector_type(8)));
using int32x2_t = int32_t __attribute__((ext_vector_type(2)));
using int32x8_t = int32_t __attribute__((ext_vector_type(8)));

constexpr uint32_t kOutBlockBase = kExl3W16A16OutBlock;
constexpr uint32_t kRowTile = kExl3W16A16RowTile;
constexpr uint32_t kThreads = kExl3W16A16Threads;
constexpr float kInvSqrt128 = 0.08838834764831844055f;
constexpr uint32_t kXqPitch1 = 144u;    // int8 elements per row for one K chunk
constexpr uint32_t kXqPitch2 = 272u;

__device__ __forceinline__ float bf16_value(const shelf::bf16_t* p) {
    return __uint_as_float(static_cast<uint32_t>(p->data) << 16u);
}

struct TrellisWords {
    uint32_t w0;
    uint32_t w1;
    uint32_t w2;
};

__device__ __forceinline__ int32x8_t exl3_wmma_iu8(int32x2_t a, int32x2_t b, int32x8_t c) {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ int32_t exl3_sdot4(int32_t a, int32_t b, int32_t c) {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

template <uint32_t RateX2>
__device__ __forceinline__ TrellisWords load_trellis_words(
    const uint32_t* tile, uint32_t lane, uint32_t i0, uint32_t i1, uint32_t i2) {
    if constexpr (RateX2 == 8u) {
        (void)i0;
        (void)i1;
        (void)i2;
        TrellisWords tw;
        tw.w0 = 0u;
        tw.w1 = tile[lane];
        tw.w2 = 0u;
        return tw;
    } else {
        constexpr uint32_t BITS = RateX2 / 2u;
        constexpr bool kAlignedWindows = RateX2 && (RateX2 % 8u) == 0;
        constexpr bool kNeedW2 = kAlignedWindows ? ((((BITS + 16u) % 32u) + 7u * BITS + 16u) > 64u) : true;
        (void)lane;
        TrellisWords tw;
        tw.w0 = tile[i0];
        tw.w1 = tile[i1];
        tw.w2 = kNeedW2 ? tile[i2] : 0u;
        return tw;
    }
}

template <uint32_t RateX2>
__device__ __forceinline__ int32x2_t decode_packed_from_words(
    TrellisWords tw, uint32_t lane, uint32_t off, uint32_t rate) {
    if constexpr (RateX2 == 8u) {
        (void)off;
        (void)rate;
        const uint32_t w0 = static_cast<uint32_t>(__shfl(static_cast<int>(tw.w1), (lane + 31u) & 31u, 32));
        const uint32_t w1 = tw.w1;
        auto decode4 = [&](uint32_t r) -> uint32_t {
            const uint32_t state = (r == 0u ? w1 : __builtin_amdgcn_alignbit(w0, w1, r)) & 0xFFFFu;
            return __builtin_amdgcn_udot4(__umul24(state, 0xDCD12Du), 0x01010101u, 3u, false) >> 2u;
        };
        const uint32_t b0 = decode4(28u);
        const uint32_t b1 = decode4(24u);
        const uint32_t p01 = __builtin_amdgcn_perm(b1, b0, 0x00000400u);
        const uint32_t b2 = decode4(20u);
        const uint32_t b3 = decode4(16u);
        const uint32_t p23 = __builtin_amdgcn_perm(b3, b2, 0x00000400u);
        int32x2_t out;
        out[0] = static_cast<int32_t>(__builtin_amdgcn_perm(p23, p01, 0x05040100u) ^ 0x80808080u);
        const uint32_t b4 = decode4(12u);
        const uint32_t b5 = decode4(8u);
        const uint32_t p45 = __builtin_amdgcn_perm(b5, b4, 0x00000400u);
        const uint32_t b6 = decode4(4u);
        const uint32_t b7 = decode4(0u);
        const uint32_t p67 = __builtin_amdgcn_perm(b7, b6, 0x00000400u);
        out[1] = static_cast<int32_t>(__builtin_amdgcn_perm(p67, p45, 0x05040100u) ^ 0x80808080u);
        return out;
    } else {
        (void)lane;
        constexpr uint32_t BITS = RateX2 / 2u;
        constexpr bool kAlignedWindows = RateX2 && (RateX2 % 8u) == 0;
        auto decode_one = [&](uint32_t i) -> uint32_t {
            uint32_t pos;
            if constexpr (kAlignedWindows) {
                constexpr uint32_t off_c = (BITS + 32u - 16u) % 32u;
                pos = off_c + i * BITS;
            } else {
                pos = off + (i * rate + (rate & 1u)) / 2u;
            }
            const uint32_t e = pos + 16u;
            const uint32_t wl = (e - 1u) >> 5u;
            const uint32_t r = 32u - (e - 32u * wl);
            const uint32_t lo = wl == 0u ? tw.w0 : (wl == 1u ? tw.w1 : tw.w2);
            const uint32_t hi = wl == 0u ? 0u : (wl == 1u ? tw.w0 : tw.w1);
            const uint32_t state = __builtin_amdgcn_alignbit(hi, lo, r) & 0xFFFFu;
            return __builtin_amdgcn_udot4(__umul24(state, 0xDCD12Du), 0x01010101u, 3u, false) >> 2u;
        };
        const uint32_t b0 = decode_one(0u);
        const uint32_t b1 = decode_one(1u);
        const uint32_t p01 = __builtin_amdgcn_perm(b1, b0, 0x00000400u);
        const uint32_t b2 = decode_one(2u);
        const uint32_t b3 = decode_one(3u);
        const uint32_t p23 = __builtin_amdgcn_perm(b3, b2, 0x00000400u);
        int32x2_t out;
        out[0] = static_cast<int32_t>(__builtin_amdgcn_perm(p23, p01, 0x05040100u) ^ 0x80808080u);
        const uint32_t b4 = decode_one(4u);
        const uint32_t b5 = decode_one(5u);
        const uint32_t p45 = __builtin_amdgcn_perm(b5, b4, 0x00000400u);
        const uint32_t b6 = decode_one(6u);
        const uint32_t b7 = decode_one(7u);
        const uint32_t p67 = __builtin_amdgcn_perm(b7, b6, 0x00000400u);
        out[1] = static_cast<int32_t>(__builtin_amdgcn_perm(p67, p45, 0x05040100u) ^ 0x80808080u);
        return out;
    }
}

using uint32x4_t = uint32_t __attribute__((ext_vector_type(4)));
using uint32x2_t = uint32_t __attribute__((ext_vector_type(2)));
using f32x4_t = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float exl3_swiglu_value(
    float g, float u, bool bf16_intermediate) {
    float a = g / (1.0f + (bf16_intermediate ? __expf(-g) : expf(-g)));
    if (bf16_intermediate) a = __bfloat162float(__float2bfloat16(a));
    return __bfloat162float(__float2bfloat16(u * a));
}

template <uint32_t kGroups, uint32_t kNTiles, uint32_t RateX2, bool kNMajor,
          bool kFusedUpSwiglu = false, bool kFusedCombine = false>
__device__ __forceinline__ void gemm_mul24_grouped_prerot_body(
    Exl3GemmArgs args,
    Exl3GroupedChunkMap chunk_map = {},
    const shelf::bf16_t* gate_out = nullptr,
    uint32_t gate_row_stride = 0u,
    const uint16_t* down_suh = nullptr,
    uint64_t down_suh_batch_stride = 0u,
    uint8_t* down_codes = nullptr,
    float* down_scales = nullptr,
    uint32_t bf16_intermediate = 0u,
    Exl3GroupedCombineEpilogue combine = {}) {
    static_assert((kGroups % 2u) == 0u);
    constexpr uint32_t kOutBlock = kOutBlockBase * kNTiles;
    constexpr uint32_t kNTilesPerBlock = kOutBlock / 16u;
    constexpr uint32_t kRows = kRowTile * kGroups;
    constexpr uint32_t kLoadRowsPerPass = kThreads / 8u;
    constexpr uint32_t kLoadPasses = kRows / kLoadRowsPerPass;
    constexpr uint32_t kBatch = 2u;
    constexpr uint32_t kEpilogueGroups = (kNTiles == 1u) ? 2u : 1u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t lane_high = lane >> 4u;
    const uint32_t n0 = blockIdx.x * kOutBlock;
    const uint32_t group_index = blockIdx.z;
    const uint32_t orig_k = args.k;
    const uint32_t orig_out_features = args.out_features;
    const int32_t* const orig_row_token = args.row_token;
    uint32_t active_rows = 0u;
    uint32_t group_base = 0u;
    uint32_t expert = 0u;
    if (chunk_map.chunks != nullptr) {
        if (group_index >= chunk_map.count[0]) return;
        const uint2 cm = chunk_map.chunks[group_index];
        expert = __builtin_amdgcn_readfirstlane(cm.x & 0xFFFFu);
        active_rows = __builtin_amdgcn_readfirstlane(cm.x >> 16u);
        group_base = __builtin_amdgcn_readfirstlane(cm.y);
        if (active_rows == 0u) return;
        if (active_rows > kRows) active_rows = kRows;
        if constexpr (kFusedCombine) {
            if (static_cast<uint64_t>(group_base) * kRowTile + active_rows > combine.row_capacity) return;
        }
        if (args.exl3_mod4_packed != 0u) {
            using namespace ::shelf::quantization::exl3;
            const uint32_t axis = exl3_mod4_axis(args.exl3_mod4_packed);
            const uint32_t blocks = exl3_mod4_expert_blocks(expert, args.exl3_mod4_packed);
            const uint32_t boff = exl3_mod4_block_offset(expert, args.exl3_mod4_packed);
            args.trellis = static_cast<const uint8_t*>(args.trellis) +
                static_cast<uint64_t>(boff) * args.trellis_batch_stride;
            if (axis == kExl3Mod4AxisRowK) {
                args.svh = static_cast<const uint8_t*>(args.svh) +
                    static_cast<uint64_t>(expert) * args.svh_batch_stride;
                args.k = blocks * kExl3Mod4BlockElements;
            } else {
                args.svh = static_cast<const uint8_t*>(args.svh) +
                    static_cast<uint64_t>(boff) * args.svh_batch_stride;
                args.out_features = blocks * kExl3Mod4BlockElements;
            }
        } else {
            args.trellis = static_cast<const uint8_t*>(args.trellis) +
                static_cast<uint64_t>(expert) * args.trellis_batch_stride;
            args.svh = static_cast<const uint8_t*>(args.svh) +
                static_cast<uint64_t>(expert) * args.svh_batch_stride;
        }
        const uint64_t output_offset =
            static_cast<uint64_t>(group_base) * kRowTile * args.output_row_stride;
        args.output = args.output_dtype == 0u
            ? static_cast<void*>(static_cast<shelf::bf16_t*>(args.output) + output_offset)
            : static_cast<void*>(static_cast<float*>(args.output) + output_offset);
    } else {
        uint32_t r0 = 0u;
        if (!exl3_detail::resolve_group_plan<kGroups>(args, group_index, r0, active_rows, group_base))
            return;
        expert = __builtin_amdgcn_readfirstlane(args.group_expert[group_index]);
    }
    if (n0 >= args.out_features) return;
    const uint32_t active_groups = __builtin_amdgcn_readfirstlane((active_rows + kRowTile - 1u) / kRowTile);
    const int32_t* const chunk_row_token = orig_row_token != nullptr
        ? (orig_row_token + static_cast<size_t>(group_base) * kRowTile)
        : nullptr;

    union StageSmem {
        int32x2_t xbuf[kRows * 16u];
        float accum[kEpilogueGroups * kRowTile * kOutBlock];
    };
    static_assert(sizeof(StageSmem) <= 16u * 1024u);
    __shared__ __align__(16) StageSmem stage;

    f32x8_t acc[kGroups][kNTiles];
#pragma unroll
    for (uint32_t g = 0u; g < kGroups; ++g)
#pragma unroll
        for (uint32_t t = 0u; t < kNTiles; ++t)
            acc[g][t] = f32x8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint16_t* svh = static_cast<const uint16_t*>(args.svh);
    const uint32_t n_tiles_total = args.out_features / 16u;
    const uint32_t* trellis = static_cast<const uint32_t*>(args.trellis);

    uint32_t rate = RateX2;
    if constexpr (RateX2 == 0u) {
        const auto entry = args.expert_rates[expert];
        rate = entry.rate_x2;
        trellis += entry.word_offset;
    }
    const uint32_t k_chunks = args.k / 128u;
    const uint32_t k_tiles = args.k / 16u;
    const uint32_t n_tile = blockIdx.x * kNTilesPerBlock + warp * kNTiles;

    const uint32_t kWords = 4u * rate;
    const uint32_t kBits = 128u * rate;
    const uint32_t base_bit = (lane * 4u * rate + rate / 2u + kBits - 16u) % kBits;
    const uint32_t off = base_bit & 31u;
    const uint32_t i0 = base_bit >> 5u;
    const uint32_t i1 = (i0 + 1u) % kWords;
    const uint32_t i2 = (i0 + 2u) % kWords;

    const uint32_t sub = tid & 7u;
    const uint32_t row_base = tid >> 3u;
    uint32_t valid_masks = 0u;
#pragma unroll
    for (uint32_t p = 0u; p < kLoadPasses; ++p) {
        const uint32_t r = p * kLoadRowsPerPass + row_base;
        if (r < active_rows && (chunk_row_token == nullptr || chunk_row_token[r] >= 0)) {
            valid_masks |= (1u << p);
        }
    }
    const uint32_t orig_k_chunks = orig_k / 128u;
#pragma unroll
    for (uint32_t g = 0u; g < kGroups; ++g) {
        const uint32_t r = g * kRowTile + lane16;
        if (r < active_rows && (chunk_row_token == nullptr || chunk_row_token[r] >= 0)) {
            valid_masks |= (1u << (8u + g));
        }
    }

    const uint8_t* xcodes_base = static_cast<const uint8_t*>(args.pre_rotated_codes) +
        static_cast<uint64_t>(group_base) * kRowTile * orig_k;
    const float* xscales_group = args.pre_rotated_scales +
        static_cast<uint64_t>(group_base) * kRowTile * orig_k_chunks;

    const uint64_t k_tile_step_words = static_cast<uint64_t>(kNMajor ? 1u : n_tiles_total) * kWords;
    const uint32_t kt_stride = static_cast<uint32_t>(k_tile_step_words);
    const uint32_t* tile_base[kNTiles];
#pragma unroll
    for (uint32_t t = 0u; t < kNTiles; ++t) {
        tile_base[t] = trellis +
            (kNMajor ? static_cast<uint64_t>(n_tile + t) * k_tiles
                     : static_cast<uint64_t>(n_tile + t)) * kWords;
    }

    uint64_t tile_offset = 0u;
    for (uint32_t kc = 0u; kc < k_chunks; ++kc) {
        uint32x4_t vload[kLoadPasses];
        const uint8_t* const xcodes_kc = xcodes_base + kc * 128u + sub * 16u;
#pragma unroll
        for (uint32_t p = 0u; p < kLoadPasses; ++p) {
            const uint32_t r = p * kLoadRowsPerPass + row_base;
            const uint32_t r_safe = r < active_rows ? r : (active_rows - 1u);
            const uint32x4_t raw = *reinterpret_cast<const uint32x4_t*>(xcodes_kc + r_safe * orig_k);
            const uint32_t m = 0u - ((valid_masks >> p) & 1u);
            vload[p] = uint32x4_t{raw[0] & m, raw[1] & m, raw[2] & m, raw[3] & m};
        }
        using PrefetchBuf = std::conditional_t<
            (RateX2 == 8u), uint32_t[kNTiles][8],
            std::conditional_t<
                (RateX2 == 10u), uint32_t[kNTiles][5],
                std::conditional_t<(RateX2 == 12u), uint32_t[kNTiles][3], TrellisWords[kNTiles]>>>;
        PrefetchBuf tw_prefetch;
        if constexpr (RateX2 == 8u) {
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t) {
                    tw_prefetch[t][ks] = (tile_base[t] + tile_offset)[lane];
                }
                tile_offset += k_tile_step_words;
            }
        } else if constexpr (RateX2 == 10u) {
#pragma unroll
            for (uint32_t t = 0u; t < kNTiles; ++t) {
                exl3_detail::mul24::fast_load4_rate10(
                    tile_base[t] + tile_offset + lane, kt_stride, lane, kNMajor, tw_prefetch[t]);
            }
            tile_offset += 4u * k_tile_step_words;
        } else if constexpr (RateX2 == 12u) {
#pragma unroll
            for (uint32_t t = 0u; t < kNTiles; ++t) {
                exl3_detail::mul24::fast_load2_rate12(
                    tile_base[t] + tile_offset + lane, kt_stride, lane_high, kNMajor, tw_prefetch[t]);
            }
            tile_offset += 2u * k_tile_step_words;
        } else {
#pragma unroll
            for (uint32_t t = 0u; t < kNTiles; ++t) {
                tw_prefetch[t] = load_trellis_words<RateX2>(tile_base[t] + tile_offset, lane, i0, i1, i2);
            }
            tile_offset += k_tile_step_words;
        }
        if (kc != 0u) detail::lds_barrier();
#pragma unroll
        for (uint32_t p = 0u; p < kLoadPasses; ++p) {
            const uint32_t r = p * kLoadRowsPerPass + row_base;
            const uint32_t r_swiz = r & 15u;
            const uint32_t q0 = sub * 2u;
            stage.xbuf[r * 16u + (q0 ^ r_swiz)] =
                int32x2_t{static_cast<int32_t>(vload[p][0]), static_cast<int32_t>(vload[p][1])};
            stage.xbuf[r * 16u + ((q0 + 1u) ^ r_swiz)] =
                int32x2_t{static_cast<int32_t>(vload[p][2]), static_cast<int32_t>(vload[p][3])};
        }
        detail::lds_barrier();

        const float* const xscales_kc = xscales_group + kc;
        if constexpr (kNTiles == 1u || RateX2 == 8u) {
            const uint8_t* const xbuf_row0 =
                reinterpret_cast<const uint8_t*>(stage.xbuf + lane16 * 16u);
            constexpr uint32_t kGroupSmemBytes = kRowTile * 16u * sizeof(int32x2_t);
            const int32x8_t zero_v = int32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
            if constexpr (kNTiles == 1u) {
                int32x2_t a[8];
                if constexpr (RateX2 == 8u) {
#pragma unroll
                    for (uint32_t ks = 0u; ks < 8u; ++ks) {
                        a[ks] = exl3_detail::mul24::fast_decode_tile_rate8<true>(tw_prefetch[0][ks], lane);
                    }
                } else if constexpr (RateX2 == 10u) {
                    uint32_t tw_next[5];
                    exl3_detail::mul24::fast_load4_rate10(
                        tile_base[0] + tile_offset + lane, kt_stride, lane, kNMajor, tw_next);
                    tile_offset += 4u * k_tile_step_words;
                    a[0] = exl3_detail::mul24::fast_decode_tile_rate10<0u, true>(tw_prefetch[0][0], tw_prefetch[0][1], lane);
                    a[1] = exl3_detail::mul24::fast_decode_tile_rate10<1u, true>(tw_prefetch[0][1], tw_prefetch[0][2], lane);
                    a[2] = exl3_detail::mul24::fast_decode_tile_rate10<2u, true>(tw_prefetch[0][2], tw_prefetch[0][3], lane);
                    a[3] = exl3_detail::mul24::fast_decode_tile_rate10<3u, true>(tw_prefetch[0][3], tw_prefetch[0][4], lane);
                    a[4] = exl3_detail::mul24::fast_decode_tile_rate10<0u, true>(tw_next[0], tw_next[1], lane);
                    a[5] = exl3_detail::mul24::fast_decode_tile_rate10<1u, true>(tw_next[1], tw_next[2], lane);
                    a[6] = exl3_detail::mul24::fast_decode_tile_rate10<2u, true>(tw_next[2], tw_next[3], lane);
                    a[7] = exl3_detail::mul24::fast_decode_tile_rate10<3u, true>(tw_next[3], tw_next[4], lane);
                } else if constexpr (RateX2 == 12u) {
#pragma unroll
                    for (uint32_t kq = 0u; kq < 4u; ++kq) {
                        uint32_t tw_next[3];
                        if (kq < 3u) {
                            exl3_detail::mul24::fast_load2_rate12(
                                tile_base[0] + tile_offset + lane, kt_stride, lane_high, kNMajor, tw_next);
                            tile_offset += 2u * k_tile_step_words;
                        }
                        a[kq * 2u + 0u] = exl3_detail::mul24::fast_decode_tile_rate12<false, true>(
                            tw_prefetch[0][0], tw_prefetch[0][1], lane);
                        a[kq * 2u + 1u] = exl3_detail::mul24::fast_decode_tile_rate12<true, true>(
                            tw_prefetch[0][1], tw_prefetch[0][2], lane);
                        if (kq < 3u) {
                            tw_prefetch[0][0] = tw_next[0];
                            tw_prefetch[0][1] = tw_next[1];
                            tw_prefetch[0][2] = tw_next[2];
                        }
                    }
                } else {
#pragma unroll
                    for (uint32_t ks = 0u; ks < 8u; ++ks) {
                        TrellisWords tw_next{};
                        if (ks < 7u) {
                            tw_next = load_trellis_words<RateX2>(tile_base[0] + tile_offset, lane, i0, i1, i2);
                            tile_offset += k_tile_step_words;
                        }
                        a[ks] = decode_packed_from_words<RateX2>(tw_prefetch[0], lane, off, rate);
                        if (ks < 7u) tw_prefetch[0] = tw_next;
                    }
                }
#pragma unroll
                for (uint32_t g = 0u; g < kGroups; ++g) {
                    if (g >= active_groups) break;
                    int32x8_t acci = zero_v;
                    const uint32_t r_s = g * kRowTile + lane16;
                    const uint32_t r_safe = r_s < active_rows ? r_s : (active_rows - 1u);
                    const float raw_s = xscales_kc[r_safe * orig_k_chunks];
                    const float sg = (valid_masks & (1u << (8u + g))) != 0u ? raw_s : 0.0f;
#pragma unroll
                    for (uint32_t ks = 0u; ks < 8u; ++ks) {
                        const uint32_t swiz_bytes = ((ks * 2u + lane_high) ^ lane16) * sizeof(int32x2_t);
                        const int32x2_t bg = *reinterpret_cast<const int32x2_t*>(
                            xbuf_row0 + swiz_bytes + g * kGroupSmemBytes);
                        acci = exl3_wmma_iu8(a[ks], bg, acci);
                    }
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        acc[g][0][j] += static_cast<float>(acci[j]) * sg;
                    }
                }
            } else {
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t) {
                    int32x2_t a[8];
#pragma unroll
                    for (uint32_t ks = 0u; ks < 8u; ++ks) {
                        a[ks] = exl3_detail::mul24::fast_decode_tile_rate8<true>(tw_prefetch[t][ks], lane);
                    }
#pragma unroll
                    for (uint32_t g = 0u; g < kGroups; ++g) {
                        if (g >= active_groups) break;
                        int32x8_t acci = zero_v;
                        const uint32_t r_s = g * kRowTile + lane16;
                        const uint32_t r_safe = r_s < active_rows ? r_s : (active_rows - 1u);
                        const float raw_s = xscales_kc[r_safe * orig_k_chunks];
                        const float sg = (valid_masks & (1u << (8u + g))) != 0u ? raw_s : 0.0f;
#pragma unroll
                        for (uint32_t ks = 0u; ks < 8u; ++ks) {
                            const uint32_t swiz_bytes = ((ks * 2u + lane_high) ^ lane16) * sizeof(int32x2_t);
                            const int32x2_t bg = *reinterpret_cast<const int32x2_t*>(
                                xbuf_row0 + swiz_bytes + g * kGroupSmemBytes);
                            acci = exl3_wmma_iu8(a[ks], bg, acci);
                        }
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            acc[g][t][j] += static_cast<float>(acci[j]) * sg;
                        }
                    }
                }
            }
        } else {
            const int32x8_t zero_v = int32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
            int32x8_t acci[kGroups][kNTiles];
#pragma unroll
            for (uint32_t g = 0u; g < kGroups; ++g)
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t)
                    acci[g][t] = zero_v;

            auto run_tile_wmma = [&](uint32_t ks, const int32x2_t (&a)[kNTiles]) {
                const uint32_t swiz = (ks * 2u + lane_high) ^ lane16;
#pragma unroll
                for (uint32_t gb = 0u; gb < kGroups; gb += kBatch) {
                    int32x2_t b[kBatch];
#pragma unroll
                    for (uint32_t gi = 0u; gi < kBatch; ++gi) {
                        b[gi] = stage.xbuf[((gb + gi) * kRowTile + lane16) * 16u + swiz];
                    }
#pragma unroll
                    for (uint32_t gi = 0u; gi < kBatch; ++gi) {
#pragma unroll
                        for (uint32_t t = 0u; t < kNTiles; ++t) {
                            acci[gb + gi][t] = exl3_wmma_iu8(a[t], b[gi], acci[gb + gi][t]);
                        }
                    }
                }
            };
            if constexpr (RateX2 == 10u) {
#pragma unroll
                for (uint32_t kq = 0u; kq < 2u; ++kq) {
                    uint32_t tw_next[kNTiles][5];
                    if (kq == 0u) {
#pragma unroll
                        for (uint32_t t = 0u; t < kNTiles; ++t) {
                            exl3_detail::mul24::fast_load4_rate10(
                                tile_base[t] + tile_offset + lane, kt_stride, lane, kNMajor, tw_next[t]);
                        }
                        tile_offset += 4u * k_tile_step_words;
                    }
                    int32x2_t a[kNTiles];
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t)
                        a[t] = exl3_detail::mul24::fast_decode_tile_rate10<0u, true>(tw_prefetch[t][0], tw_prefetch[t][1], lane);
                    run_tile_wmma(kq * 4u + 0u, a);
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t)
                        a[t] = exl3_detail::mul24::fast_decode_tile_rate10<1u, true>(tw_prefetch[t][1], tw_prefetch[t][2], lane);
                    run_tile_wmma(kq * 4u + 1u, a);
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t)
                        a[t] = exl3_detail::mul24::fast_decode_tile_rate10<2u, true>(tw_prefetch[t][2], tw_prefetch[t][3], lane);
                    run_tile_wmma(kq * 4u + 2u, a);
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t)
                        a[t] = exl3_detail::mul24::fast_decode_tile_rate10<3u, true>(tw_prefetch[t][3], tw_prefetch[t][4], lane);
                    run_tile_wmma(kq * 4u + 3u, a);
                    if (kq == 0u) {
#pragma unroll
                        for (uint32_t t = 0u; t < kNTiles; ++t)
#pragma unroll
                            for (uint32_t w_i = 0u; w_i < 5u; ++w_i) tw_prefetch[t][w_i] = tw_next[t][w_i];
                    }
                }
            } else if constexpr (RateX2 == 12u) {
#pragma unroll
                for (uint32_t kq = 0u; kq < 4u; ++kq) {
                    uint32_t tw_next[kNTiles][3];
                    if (kq < 3u) {
#pragma unroll
                        for (uint32_t t = 0u; t < kNTiles; ++t) {
                            exl3_detail::mul24::fast_load2_rate12(
                                tile_base[t] + tile_offset + lane, kt_stride, lane_high, kNMajor, tw_next[t]);
                        }
                        tile_offset += 2u * k_tile_step_words;
                    }
                    int32x2_t a[kNTiles];
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t)
                        a[t] = exl3_detail::mul24::fast_decode_tile_rate12<false, true>(tw_prefetch[t][0], tw_prefetch[t][1], lane);
                    run_tile_wmma(kq * 2u + 0u, a);
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t)
                        a[t] = exl3_detail::mul24::fast_decode_tile_rate12<true, true>(tw_prefetch[t][1], tw_prefetch[t][2], lane);
                    run_tile_wmma(kq * 2u + 1u, a);
                    if (kq < 3u) {
#pragma unroll
                        for (uint32_t t = 0u; t < kNTiles; ++t)
#pragma unroll
                            for (uint32_t w_i = 0u; w_i < 3u; ++w_i) tw_prefetch[t][w_i] = tw_next[t][w_i];
                    }
                }
            } else {
#pragma unroll 2
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    TrellisWords tw_next[kNTiles];
                    if (ks < 7u) {
#pragma unroll
                        for (uint32_t t = 0u; t < kNTiles; ++t) {
                            tw_next[t] = load_trellis_words<RateX2>(tile_base[t] + tile_offset, lane, i0, i1, i2);
                        }
                        tile_offset += k_tile_step_words;
                    }
                    int32x2_t a[kNTiles];
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t) {
                        a[t] = decode_packed_from_words<RateX2>(tw_prefetch[t], lane, off, rate);
                    }
                    run_tile_wmma(ks, a);
                    if (ks < 7u) {
#pragma unroll
                        for (uint32_t t = 0u; t < kNTiles; ++t) tw_prefetch[t] = tw_next[t];
                    }
                }
            }

#pragma unroll
            for (uint32_t g = 0u; g < kGroups; ++g) {
                const uint32_t r_s = g * kRowTile + lane16;
                const uint32_t r_safe = r_s < active_rows ? r_s : (active_rows - 1u);
                const float raw_s = xscales_kc[r_safe * orig_k_chunks];
                const float row_scale = (valid_masks & (1u << (8u + g))) != 0u ? raw_s : 0.0f;
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t)
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j)
                        acc[g][t][j] += static_cast<float>(acci[g][t][j]) * row_scale;
            }
        }
    }

    detail::lds_barrier();
    const float scale = kInvSqrt128 * ::shelf::quantization::exl3::kExl3Int8GridStep;
    const bool vec_out = !kFusedUpSwiglu && (args.output_row_stride & 3u) == 0u &&
        (reinterpret_cast<uintptr_t>(args.output) & (args.output_dtype == 0u ? 7u : 15u)) == 0u;
    const uint64_t down_suh_index = args.exl3_mod4_packed != 0u
        ? static_cast<uint64_t>(
              ::shelf::quantization::exl3::exl3_mod4_block_offset(expert, args.exl3_mod4_packed))
        : static_cast<uint64_t>(expert);
    const uint16_t* down_suh_e = kFusedUpSwiglu
        ? (down_suh + down_suh_index * (down_suh_batch_stride / sizeof(uint16_t)))
        : nullptr;
    const uint32_t down_chunks = orig_out_features / 128u;
    const uint32_t down_chunk_idx = n0 / 128u;
    const uint32_t lane16_swiz = lane16 & 7u;

    f32x4_t svh_val[kNTiles];
    f32x4_t down_suh_val[kNTiles];
#pragma unroll
    for (uint32_t cb = 0u; cb < kNTiles; ++cb) {
        const uint32_t col = n0 + cb * 128u + lane * 4u;
        const uint32x2_t svh_p = *reinterpret_cast<const uint32x2_t*>(svh + col);
        svh_val[cb] = f32x4_t{
            __half2float(__ushort_as_half(static_cast<uint16_t>(svh_p[0] & 0xFFFFu))),
            __half2float(__ushort_as_half(static_cast<uint16_t>(svh_p[0] >> 16u))),
            __half2float(__ushort_as_half(static_cast<uint16_t>(svh_p[1] & 0xFFFFu))),
            __half2float(__ushort_as_half(static_cast<uint16_t>(svh_p[1] >> 16u)))};
        if constexpr (kFusedUpSwiglu) {
            const uint32x2_t sp = *reinterpret_cast<const uint32x2_t*>(down_suh_e + col);
            down_suh_val[cb] = f32x4_t{
                __half2float(__ushort_as_half(static_cast<uint16_t>(sp[0] & 0xFFFFu))),
                __half2float(__ushort_as_half(static_cast<uint16_t>(sp[0] >> 16u))),
                __half2float(__ushort_as_half(static_cast<uint16_t>(sp[1] & 0xFFFFu))),
                __half2float(__ushort_as_half(static_cast<uint16_t>(sp[1] >> 16u)))};
        } else {
            down_suh_val[cb] = f32x4_t{0.f, 0.f, 0.f, 0.f};
        }
    }

#pragma unroll
    for (uint32_t g0 = 0u; g0 < kGroups; g0 += kEpilogueGroups) {
        if (g0 >= active_groups) break;
#pragma unroll
        for (uint32_t gi = 0u; gi < kEpilogueGroups; ++gi) {
            const uint32_t g = g0 + gi;
            if (g >= active_groups) break;
            const uint32_t gr = gi * kRowTile + lane16;
#pragma unroll
            for (uint32_t t = 0u; t < kNTiles; ++t) {
                const uint32_t base_c4 = (warp * kNTiles + t) * 4u + lane_high * 2u;
                const uint32_t s0 = (base_c4 + 0u) ^ lane16_swiz;
                const uint32_t s1 = (base_c4 + 1u) ^ lane16_swiz;
                *reinterpret_cast<f32x4_t*>(stage.accum + gr * kOutBlock + (s0 << 2u)) =
                    f32x4_t{acc[g][t][0], acc[g][t][1], acc[g][t][2], acc[g][t][3]};
                *reinterpret_cast<f32x4_t*>(stage.accum + gr * kOutBlock + (s1 << 2u)) =
                    f32x4_t{acc[g][t][4], acc[g][t][5], acc[g][t][6], acc[g][t][7]};
            }
        }
        detail::lds_barrier();
        const uint32_t batch_rows =
            (g0 + kEpilogueGroups) * kRowTile <= active_rows
                ? kEpilogueGroups * kRowTile
                : (active_rows > g0 * kRowTile ? active_rows - g0 * kRowTile : 0u);
#pragma unroll
        for (uint32_t ri = 0u; ri < kEpilogueGroups * 2u; ++ri) {
            const uint32_t r_local = warp * (kEpilogueGroups * 2u) + ri;
            if (r_local >= batch_rows) continue;
            const uint32_t r = g0 * kRowTile + r_local;
            const uint32_t r_swiz = r_local & 7u;
#pragma unroll
            for (uint32_t cb = 0u; cb < kNTiles; ++cb) {
                const uint32_t c4 = (cb * 32u + lane) ^ r_swiz;
                const f32x4_t vv = *reinterpret_cast<const f32x4_t*>(
                    stage.accum + r_local * kOutBlock + (c4 << 2u));
                float v0 = vv[0];
                float v1 = vv[1];
                float v2 = vv[2];
                float v3 = vv[3];
                exl3_detail::fwht128(v0, v1, v2, v3, lane);
                const uint32_t col = n0 + cb * 128u + lane * 4u;
                const float y0 = v0 * scale * svh_val[cb][0];
                const float y1 = v1 * scale * svh_val[cb][1];
                const float y2 = v2 * scale * svh_val[cb][2];
                const float y3 = v3 * scale * svh_val[cb][3];
                if constexpr (kFusedUpSwiglu) {
                    const uint32_t out_row = group_base * kRowTile + r;
                    const shelf::bf16_t* g_row = gate_out + static_cast<uint64_t>(out_row) * gate_row_stride + col;
                    const uint32x2_t gp = *reinterpret_cast<const uint32x2_t*>(g_row);
                    const float g0v = __uint_as_float((gp[0] & 0xFFFFu) << 16u);
                    const float g1v = __uint_as_float(gp[0] & 0xFFFF0000u);
                    const float g2v = __uint_as_float((gp[1] & 0xFFFFu) << 16u);
                    const float g3v = __uint_as_float(gp[1] & 0xFFFF0000u);
                    const float u0v = __bfloat162float(__float2bfloat16(y0));
                    const float u1v = __bfloat162float(__float2bfloat16(y1));
                    const float u2v = __bfloat162float(__float2bfloat16(y2));
                    const float u3v = __bfloat162float(__float2bfloat16(y3));
                    const bool mid = bf16_intermediate != 0u;
                    float a0 = exl3_swiglu_value(g0v, u0v, mid) * down_suh_val[cb][0];
                    float a1 = exl3_swiglu_value(g1v, u1v, mid) * down_suh_val[cb][1];
                    float a2 = exl3_swiglu_value(g2v, u2v, mid) * down_suh_val[cb][2];
                    float a3 = exl3_swiglu_value(g3v, u3v, mid) * down_suh_val[cb][3];
                    exl3_detail::fwht128(a0, a1, a2, a3, lane);
                    a0 *= kInvSqrt128;
                    a1 *= kInvSqrt128;
                    a2 *= kInvSqrt128;
                    a3 *= kInvSqrt128;
                    float peak = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
                    peak = fmaxf(peak, __shfl_xor(peak, 16, 32));
                    peak = fmaxf(peak, __shfl_xor(peak, 8, 32));
                    peak = fmaxf(peak, __shfl_xor(peak, 4, 32));
                    peak = fmaxf(peak, __shfl_xor(peak, 2, 32));
                    peak = fmaxf(peak, __shfl_xor(peak, 1, 32));
                    const float qscale = peak / 127.0f;
                    const float inv = qscale > 0.0f ? 1.0f / qscale : 0.0f;
                    auto quant = [&](float v) -> uint32_t {
                        const float q = fminf(fmaxf(rintf(v * inv), -128.0f), 127.0f);
                        return static_cast<uint32_t>(static_cast<int32_t>(q)) & 0xFFu;
                    };
                    const uint32_t packed = quant(a0) | (quant(a1) << 8u) | (quant(a2) << 16u) | (quant(a3) << 24u);
                    *reinterpret_cast<uint32_t*>(down_codes + static_cast<size_t>(out_row) * orig_out_features + col) = packed;
                    if (lane == 0u) {
                        down_scales[static_cast<size_t>(out_row) * down_chunks + down_chunk_idx + cb] = qscale;
                    }
                } else if constexpr (kFusedCombine) {
                    const uint32_t out_row = group_base * kRowTile + r;
                    if (out_row < combine.row_capacity) {
                        const int32_t dst_slot = combine.row_dst_slot[out_row];
                        if (dst_slot >= 0 && static_cast<uint32_t>(dst_slot) < combine.max_dst_slots) {
                            const uint32_t b0 = __bfloat16_as_ushort(__float2bfloat16(y0));
                            const uint32_t b1 = __bfloat16_as_ushort(__float2bfloat16(y1));
                            const uint32_t b2 = __bfloat16_as_ushort(__float2bfloat16(y2));
                            const uint32_t b3 = __bfloat16_as_ushort(__float2bfloat16(y3));
                            shelf::bf16_t* dst = static_cast<shelf::bf16_t*>(combine.packed_bf16) +
                                static_cast<uint64_t>(static_cast<uint32_t>(dst_slot)) * combine.row_stride + col;
                            *reinterpret_cast<uint2*>(dst) = make_uint2(b0 | (b1 << 16u), b2 | (b3 << 16u));
                        }
                    }
                } else {
                    const uint64_t out_base = static_cast<uint64_t>(r) * args.output_row_stride + col;
                    if (args.output_dtype == 0u) {
                        const uint32_t b0 = __bfloat16_as_ushort(__float2bfloat16(y0));
                        const uint32_t b1 = __bfloat16_as_ushort(__float2bfloat16(y1));
                        const uint32_t b2 = __bfloat16_as_ushort(__float2bfloat16(y2));
                        const uint32_t b3 = __bfloat16_as_ushort(__float2bfloat16(y3));
                        shelf::bf16_t* dst = static_cast<shelf::bf16_t*>(args.output) + out_base;
                        if (vec_out) {
                            *reinterpret_cast<uint32x2_t*>(dst) = uint32x2_t{b0 | (b1 << 16u), b2 | (b3 << 16u)};
                        } else {
                            dst[0] = shelf::bf16_t{static_cast<uint16_t>(b0)};
                            dst[1] = shelf::bf16_t{static_cast<uint16_t>(b1)};
                            dst[2] = shelf::bf16_t{static_cast<uint16_t>(b2)};
                            dst[3] = shelf::bf16_t{static_cast<uint16_t>(b3)};
                        }
                    } else {
                        float* dst = static_cast<float*>(args.output) + out_base;
                        if (vec_out) {
                            *reinterpret_cast<f32x4_t*>(dst) = f32x4_t{y0, y1, y2, y3};
                        } else {
                            dst[0] = y0;
                            dst[1] = y1;
                            dst[2] = y2;
                            dst[3] = y3;
                        }
                    }
                }
            }
        }
        if (g0 + kEpilogueGroups < active_groups) {
            detail::lds_barrier();
        }
    }
}

template <uint32_t kGroups, uint32_t kNTiles, uint32_t RateX2, bool kNMajor>
__global__ __launch_bounds__(kThreads)
void gemm_mul24_grouped_kernel_prerot(Exl3GemmArgs args, Exl3GroupedChunkMap chunk_map) {
    gemm_mul24_grouped_prerot_body<kGroups, kNTiles, RateX2, kNMajor, false>(args, chunk_map);
}

template <uint32_t kGroups, uint32_t RateX2>
__global__ __launch_bounds__(kThreads)
void gemm_mul24_grouped_kernel_prerot_up_swiglu(
    Exl3GemmArgs up,
    Exl3GroupedChunkMap chunk_map,
    const shelf::bf16_t* gate_out,
    uint32_t gate_row_stride,
    const uint16_t* down_suh,
    uint64_t down_suh_batch_stride,
    uint8_t* down_codes,
    float* down_scales,
    uint32_t bf16_intermediate) {
    gemm_mul24_grouped_prerot_body<kGroups, 1u, RateX2, false, true, false>(
        up, chunk_map, gate_out, gate_row_stride, down_suh, down_suh_batch_stride,
        down_codes, down_scales, bf16_intermediate);
}

template <uint32_t kGroups, uint32_t RateX2>
__device__ __forceinline__ void gemm_mul24_grouped_prerot_gate_up_swiglu_body(
    Exl3GemmArgs gate,
    Exl3GemmArgs up,
    Exl3GroupedChunkMap chunk_map,
    const uint16_t* down_suh,
    uint64_t down_suh_batch_stride,
    uint8_t* down_codes,
    float* down_scales,
    uint32_t bf16_intermediate) {
    static_assert(kGroups == 4u || kGroups == 6u);
    constexpr uint32_t kOutBlock = kOutBlockBase;
    constexpr uint32_t kNTilesPerBlock = kOutBlock / 16u;
    constexpr uint32_t kRows = kRowTile * kGroups;
    constexpr uint32_t kLoadRowsPerPass = kThreads / 8u;
    constexpr uint32_t kLoadPasses = kRows / kLoadRowsPerPass;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t lane_high = lane >> 4u;
    const uint32_t n0 = blockIdx.x * kOutBlock;
    const uint32_t group_index = blockIdx.z;
    const uint32_t orig_k = gate.k;
    const uint32_t orig_out_features = gate.out_features;
    const int32_t* const orig_row_token = gate.row_token;

    if (chunk_map.chunks == nullptr || group_index >= chunk_map.count[0]) return;
    const uint2 cm = chunk_map.chunks[group_index];
    const uint32_t expert = __builtin_amdgcn_readfirstlane(cm.x & 0xFFFFu);
    uint32_t active_rows = __builtin_amdgcn_readfirstlane(cm.x >> 16u);
    const uint32_t group_base = __builtin_amdgcn_readfirstlane(cm.y);
    if (active_rows == 0u) return;
    if (active_rows > kRows) active_rows = kRows;

    if (gate.exl3_mod4_packed != 0u) {
        using namespace ::shelf::quantization::exl3;
        const uint32_t axis = exl3_mod4_axis(gate.exl3_mod4_packed);
        const uint32_t blocks = exl3_mod4_expert_blocks(expert, gate.exl3_mod4_packed);
        const uint32_t boff = exl3_mod4_block_offset(expert, gate.exl3_mod4_packed);
        gate.trellis = static_cast<const uint8_t*>(gate.trellis) +
            static_cast<uint64_t>(boff) * gate.trellis_batch_stride;
        up.trellis = static_cast<const uint8_t*>(up.trellis) +
            static_cast<uint64_t>(boff) * up.trellis_batch_stride;
        if (axis == kExl3Mod4AxisRowK) {
            gate.svh = static_cast<const uint8_t*>(gate.svh) +
                static_cast<uint64_t>(expert) * gate.svh_batch_stride;
            up.svh = static_cast<const uint8_t*>(up.svh) +
                static_cast<uint64_t>(expert) * up.svh_batch_stride;
            gate.k = blocks * kExl3Mod4BlockElements;
            up.k = gate.k;
        } else {
            gate.svh = static_cast<const uint8_t*>(gate.svh) +
                static_cast<uint64_t>(boff) * gate.svh_batch_stride;
            up.svh = static_cast<const uint8_t*>(up.svh) +
                static_cast<uint64_t>(boff) * up.svh_batch_stride;
            gate.out_features = blocks * kExl3Mod4BlockElements;
            up.out_features = gate.out_features;
        }
    } else {
        gate.trellis = static_cast<const uint8_t*>(gate.trellis) +
            static_cast<uint64_t>(expert) * gate.trellis_batch_stride;
        gate.svh = static_cast<const uint8_t*>(gate.svh) +
            static_cast<uint64_t>(expert) * gate.svh_batch_stride;
        up.trellis = static_cast<const uint8_t*>(up.trellis) +
            static_cast<uint64_t>(expert) * up.trellis_batch_stride;
        up.svh = static_cast<const uint8_t*>(up.svh) +
            static_cast<uint64_t>(expert) * up.svh_batch_stride;
    }
    if (n0 >= gate.out_features) return;
    const uint32_t active_groups = __builtin_amdgcn_readfirstlane((active_rows + kRowTile - 1u) / kRowTile);
    const int32_t* const chunk_row_token = orig_row_token != nullptr
        ? (orig_row_token + static_cast<size_t>(group_base) * kRowTile)
        : nullptr;

    union StageSmem {
        int32x2_t xbuf[kRows * 16u];
        float accum[2][kRowTile * kOutBlockBase];
    };
    static_assert(sizeof(StageSmem) <= 24u * 1024u);
    __shared__ __align__(16) StageSmem stage;

    f32x8_t acc_g[kGroups];
    f32x8_t acc_u[kGroups];
#pragma unroll
    for (uint32_t g = 0u; g < kGroups; ++g) {
        acc_g[g] = f32x8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        acc_u[g] = f32x8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    const uint32_t n_tiles_total = gate.out_features / 16u;
    const uint32_t* trellis_g = static_cast<const uint32_t*>(gate.trellis);
    const uint32_t* trellis_u = static_cast<const uint32_t*>(up.trellis);
    const uint32_t k_chunks = gate.k / 128u;
    constexpr uint32_t kWords = 4u * RateX2;
    constexpr uint32_t kBits = 128u * RateX2;
    const uint32_t base_bit = (lane * 4u * RateX2 + RateX2 / 2u + kBits - 16u) % kBits;
    const uint32_t off = base_bit & 31u;
    const uint32_t i0 = base_bit >> 5u;
    const uint32_t i1 = (i0 + 1u) % kWords;
    const uint32_t i2 = (i0 + 2u) % kWords;

    const uint32_t sub = tid & 7u;
    const uint32_t row_base = tid >> 3u;
    uint32_t valid_masks = 0u;
#pragma unroll
    for (uint32_t p = 0u; p < kLoadPasses; ++p) {
        const uint32_t r = p * kLoadRowsPerPass + row_base;
        if (r < active_rows && (chunk_row_token == nullptr || chunk_row_token[r] >= 0)) {
            valid_masks |= (1u << p);
        }
    }
    const uint32_t orig_k_chunks = orig_k / 128u;
#pragma unroll
    for (uint32_t g = 0u; g < kGroups; ++g) {
        const uint32_t r = g * kRowTile + lane16;
        if (r < active_rows && (chunk_row_token == nullptr || chunk_row_token[r] >= 0)) {
            valid_masks |= (1u << (8u + g));
        }
    }

    const uint8_t* xcodes_g_base = static_cast<const uint8_t*>(gate.pre_rotated_codes) +
        static_cast<uint64_t>(group_base) * kRowTile * orig_k;
    const uint8_t* xcodes_u_base = static_cast<const uint8_t*>(up.pre_rotated_codes) +
        static_cast<uint64_t>(group_base) * kRowTile * orig_k;
    const float* xscales_g_group = gate.pre_rotated_scales +
        static_cast<uint64_t>(group_base) * kRowTile * orig_k_chunks;
    const float* xscales_u_group = up.pre_rotated_scales +
        static_cast<uint64_t>(group_base) * kRowTile * orig_k_chunks;

    const uint64_t k_tile_step_words = static_cast<uint64_t>(n_tiles_total) * kWords;
    const uint32_t kt_stride = static_cast<uint32_t>(k_tile_step_words);
    const uint64_t nt_words = static_cast<uint64_t>(blockIdx.x * kNTilesPerBlock + warp) * kWords;
    const uint32_t* const tile_base_g = trellis_g + nt_words;
    const uint32_t* const tile_base_u = trellis_u + nt_words;

    constexpr uint32_t kGroupSmemBytes = kRowTile * 16u * sizeof(int32x2_t);
    const uint8_t* const xbuf_row0 = reinterpret_cast<const uint8_t*>(stage.xbuf + lane16 * 16u);
    const int32x8_t zero_v = int32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    auto store_xbuf = [&](const uint32x4_t (&vload)[kLoadPasses]) {
#pragma unroll
        for (uint32_t p = 0u; p < kLoadPasses; ++p) {
            const uint32_t r = p * kLoadRowsPerPass + row_base;
            const uint32_t r_swiz = r & 15u;
            const uint32_t q0 = sub * 2u;
            stage.xbuf[r * 16u + (q0 ^ r_swiz)] =
                int32x2_t{static_cast<int32_t>(vload[p][0]), static_cast<int32_t>(vload[p][1])};
            stage.xbuf[r * 16u + ((q0 + 1u) ^ r_swiz)] =
                int32x2_t{static_cast<int32_t>(vload[p][2]), static_cast<int32_t>(vload[p][3])};
        }
    };

    auto run_wmma_proj = [&](const float* xscales_kc, const int32x2_t (&a)[8], f32x8_t (&acc)[kGroups]) {
#pragma unroll
        for (uint32_t g = 0u; g < kGroups; ++g) {
            if (g >= active_groups) break;
            int32x8_t acci = zero_v;
            const uint32_t r_s = g * kRowTile + lane16;
            const uint32_t r_safe = r_s < active_rows ? r_s : (active_rows - 1u);
            const float raw_s = xscales_kc[r_safe * orig_k_chunks];
            const float sg = (valid_masks & (1u << (8u + g))) != 0u ? raw_s : 0.0f;
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint32_t swiz_bytes = ((ks * 2u + lane_high) ^ lane16) * sizeof(int32x2_t);
                const int32x2_t bg = *reinterpret_cast<const int32x2_t*>(
                    xbuf_row0 + swiz_bytes + g * kGroupSmemBytes);
                acci = exl3_wmma_iu8(a[ks], bg, acci);
            }
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                acc[g][j] += static_cast<float>(acci[j]) * sg;
            }
        }
    };

    auto decode_8 = [&](const uint32_t* tbase, uint64_t toff, int32x2_t (&a)[8]) {
        if constexpr (RateX2 == 8u) {
#pragma unroll
            for (uint32_t half = 0u; half < 2u; ++half) {
                uint32_t tw[4];
#pragma unroll
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    tw[ks] = (tbase + toff + (half * 4u + ks) * k_tile_step_words)[lane];
                }
#pragma unroll
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    a[half * 4u + ks] = exl3_detail::mul24::fast_decode_tile_rate8<true>(tw[ks], lane);
                }
            }
        } else if constexpr (RateX2 == 10u) {
            uint32_t tw[5];
            exl3_detail::mul24::fast_load4_rate10(tbase + toff + lane, kt_stride, lane, false, tw);
            a[0] = exl3_detail::mul24::fast_decode_tile_rate10<0u, true>(tw[0], tw[1], lane);
            a[1] = exl3_detail::mul24::fast_decode_tile_rate10<1u, true>(tw[1], tw[2], lane);
            a[2] = exl3_detail::mul24::fast_decode_tile_rate10<2u, true>(tw[2], tw[3], lane);
            a[3] = exl3_detail::mul24::fast_decode_tile_rate10<3u, true>(tw[3], tw[4], lane);
            exl3_detail::mul24::fast_load4_rate10(tbase + toff + 4u * k_tile_step_words + lane, kt_stride, lane, false, tw);
            a[4] = exl3_detail::mul24::fast_decode_tile_rate10<0u, true>(tw[0], tw[1], lane);
            a[5] = exl3_detail::mul24::fast_decode_tile_rate10<1u, true>(tw[1], tw[2], lane);
            a[6] = exl3_detail::mul24::fast_decode_tile_rate10<2u, true>(tw[2], tw[3], lane);
            a[7] = exl3_detail::mul24::fast_decode_tile_rate10<3u, true>(tw[3], tw[4], lane);
        } else if constexpr (RateX2 == 12u) {
            uint64_t cur = toff;
#pragma unroll
            for (uint32_t kq = 0u; kq < 4u; ++kq) {
                uint32_t tw[3];
                exl3_detail::mul24::fast_load2_rate12(tbase + cur + lane, kt_stride, lane_high, false, tw);
                cur += 2u * k_tile_step_words;
                a[kq * 2u + 0u] = exl3_detail::mul24::fast_decode_tile_rate12<false, true>(tw[0], tw[1], lane);
                a[kq * 2u + 1u] = exl3_detail::mul24::fast_decode_tile_rate12<true, true>(tw[1], tw[2], lane);
            }
        } else {
            uint64_t cur = toff;
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const TrellisWords tw = load_trellis_words<RateX2>(tbase + cur, lane, i0, i1, i2);
                cur += k_tile_step_words;
                a[ks] = decode_packed_from_words<RateX2>(tw, lane, off, RateX2);
            }
        }
    };

    uint64_t tile_offset = 0u;
    if constexpr (RateX2 == 8u) {
        for (uint32_t kc = 0u; kc < k_chunks; ++kc) {
            uint32x4_t vload[kLoadPasses];
            const uint8_t* const xcodes_g_kc = xcodes_g_base + kc * 128u + sub * 16u;
#pragma unroll
            for (uint32_t p = 0u; p < kLoadPasses; ++p) {
                const uint32_t r = p * kLoadRowsPerPass + row_base;
                const uint32_t r_safe = r < active_rows ? r : (active_rows - 1u);
                const uint32x4_t raw = *reinterpret_cast<const uint32x4_t*>(xcodes_g_kc + r_safe * orig_k);
                const uint32_t m = 0u - ((valid_masks >> p) & 1u);
                vload[p] = uint32x4_t{raw[0] & m, raw[1] & m, raw[2] & m, raw[3] & m};
            }
            uint32_t tw[8];
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                tw[ks] = (tile_base_g + tile_offset + ks * k_tile_step_words)[lane];
            }
            if (kc != 0u) detail::lds_barrier();
            store_xbuf(vload);
            detail::lds_barrier();
            int32x2_t a[8];
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                a[ks] = exl3_detail::mul24::fast_decode_tile_rate8<true>(tw[ks], lane);
            }
            run_wmma_proj(xscales_g_group + kc, a, acc_g);

            const uint8_t* const xcodes_u_kc = xcodes_u_base + kc * 128u + sub * 16u;
#pragma unroll
            for (uint32_t p = 0u; p < kLoadPasses; ++p) {
                const uint32_t r = p * kLoadRowsPerPass + row_base;
                const uint32_t r_safe = r < active_rows ? r : (active_rows - 1u);
                const uint32x4_t raw = *reinterpret_cast<const uint32x4_t*>(xcodes_u_kc + r_safe * orig_k);
                const uint32_t m = 0u - ((valid_masks >> p) & 1u);
                vload[p] = uint32x4_t{raw[0] & m, raw[1] & m, raw[2] & m, raw[3] & m};
            }
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                tw[ks] = (tile_base_u + tile_offset + ks * k_tile_step_words)[lane];
            }
            detail::lds_barrier();
            store_xbuf(vload);
            detail::lds_barrier();
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                a[ks] = exl3_detail::mul24::fast_decode_tile_rate8<true>(tw[ks], lane);
            }
            run_wmma_proj(xscales_u_group + kc, a, acc_u);
            tile_offset += 8u * k_tile_step_words;
        }
    } else for (uint32_t kc = 0u; kc < k_chunks; ++kc) {
        const uint8_t* const xcodes_g_kc = xcodes_g_base + kc * 128u + sub * 16u;
        const uint8_t* const xcodes_u_kc = xcodes_u_base + kc * 128u + sub * 16u;
        uint32x4_t vload_g[kLoadPasses];
#pragma unroll
        for (uint32_t p = 0u; p < kLoadPasses; ++p) {
            const uint32_t r = p * kLoadRowsPerPass + row_base;
            const uint32_t r_safe = r < active_rows ? r : (active_rows - 1u);
            const uint32x4_t raw = *reinterpret_cast<const uint32x4_t*>(xcodes_g_kc + r_safe * orig_k);
            const uint32_t m = 0u - ((valid_masks >> p) & 1u);
            vload_g[p] = uint32x4_t{raw[0] & m, raw[1] & m, raw[2] & m, raw[3] & m};
        }
        if (kc != 0u) detail::lds_barrier();
        store_xbuf(vload_g);
        detail::lds_barrier();
        int32x2_t a[8];
        decode_8(tile_base_g, tile_offset, a);
        run_wmma_proj(xscales_g_group + kc, a, acc_g);

        uint32x4_t vload_u[kLoadPasses];
#pragma unroll
        for (uint32_t p = 0u; p < kLoadPasses; ++p) {
            const uint32_t r = p * kLoadRowsPerPass + row_base;
            const uint32_t r_safe = r < active_rows ? r : (active_rows - 1u);
            const uint32x4_t raw = *reinterpret_cast<const uint32x4_t*>(xcodes_u_kc + r_safe * orig_k);
            const uint32_t m = 0u - ((valid_masks >> p) & 1u);
            vload_u[p] = uint32x4_t{raw[0] & m, raw[1] & m, raw[2] & m, raw[3] & m};
        }
        detail::lds_barrier();
        store_xbuf(vload_u);
        detail::lds_barrier();
        decode_8(tile_base_u, tile_offset, a);
        run_wmma_proj(xscales_u_group + kc, a, acc_u);
        tile_offset += 8u * k_tile_step_words;
    }

    detail::lds_barrier();
    const float scale = kInvSqrt128 * ::shelf::quantization::exl3::kExl3Int8GridStep;
    const uint16_t* svh_g = static_cast<const uint16_t*>(gate.svh);
    const uint16_t* svh_u = static_cast<const uint16_t*>(up.svh);
    const uint64_t down_suh_index = gate.exl3_mod4_packed != 0u
        ? static_cast<uint64_t>(
              ::shelf::quantization::exl3::exl3_mod4_block_offset(expert, gate.exl3_mod4_packed))
        : static_cast<uint64_t>(expert);
    const uint16_t* down_suh_e =
        down_suh + down_suh_index * (down_suh_batch_stride / sizeof(uint16_t));
    const uint32_t down_chunks = orig_out_features / 128u;
    const uint32_t down_chunk_idx = n0 / 128u;
    const uint32_t lane16_swiz = lane16 & 7u;
    const bool mid = bf16_intermediate != 0u;

    const uint32_t col = n0 + lane * 4u;
    const uint32x2_t sg_raw = *reinterpret_cast<const uint32x2_t*>(svh_g + col);
    const f32x4_t svh_g_val{
        __half2float(__ushort_as_half(static_cast<uint16_t>(sg_raw[0] & 0xFFFFu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(sg_raw[0] >> 16u))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(sg_raw[1] & 0xFFFFu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(sg_raw[1] >> 16u)))};
    const uint32x2_t su_raw = *reinterpret_cast<const uint32x2_t*>(svh_u + col);
    const f32x4_t svh_u_val{
        __half2float(__ushort_as_half(static_cast<uint16_t>(su_raw[0] & 0xFFFFu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(su_raw[0] >> 16u))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(su_raw[1] & 0xFFFFu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(su_raw[1] >> 16u)))};
    const uint32x2_t sd_raw = *reinterpret_cast<const uint32x2_t*>(down_suh_e + col);
    const f32x4_t down_suh_val{
        __half2float(__ushort_as_half(static_cast<uint16_t>(sd_raw[0] & 0xFFFFu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(sd_raw[0] >> 16u))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(sd_raw[1] & 0xFFFFu))),
        __half2float(__ushort_as_half(static_cast<uint16_t>(sd_raw[1] >> 16u)))};

#pragma unroll
    for (uint32_t g = 0u; g < kGroups; ++g) {
        if (g >= active_groups) break;
        const uint32_t batch_rows =
            (g + 1u) * kRowTile <= active_rows ? kRowTile : (active_rows - g * kRowTile);
        const uint32_t base_c4 = warp * 4u + lane_high * 2u;
        const uint32_t s0 = (base_c4 + 0u) ^ lane16_swiz;
        const uint32_t s1 = (base_c4 + 1u) ^ lane16_swiz;
        *reinterpret_cast<f32x4_t*>(stage.accum[0] + lane16 * kOutBlockBase + (s0 << 2u)) =
            f32x4_t{acc_g[g][0], acc_g[g][1], acc_g[g][2], acc_g[g][3]};
        *reinterpret_cast<f32x4_t*>(stage.accum[0] + lane16 * kOutBlockBase + (s1 << 2u)) =
            f32x4_t{acc_g[g][4], acc_g[g][5], acc_g[g][6], acc_g[g][7]};
        *reinterpret_cast<f32x4_t*>(stage.accum[1] + lane16 * kOutBlockBase + (s0 << 2u)) =
            f32x4_t{acc_u[g][0], acc_u[g][1], acc_u[g][2], acc_u[g][3]};
        *reinterpret_cast<f32x4_t*>(stage.accum[1] + lane16 * kOutBlockBase + (s1 << 2u)) =
            f32x4_t{acc_u[g][4], acc_u[g][5], acc_u[g][6], acc_u[g][7]};
        detail::lds_barrier();
#pragma unroll
        for (uint32_t ri = 0u; ri < 2u; ++ri) {
            const uint32_t r_local = warp * 2u + ri;
            if (r_local >= batch_rows) continue;
            const uint32_t r = g * kRowTile + r_local;
            const uint32_t c4 = lane ^ (r_local & 7u);
            const f32x4_t vg = *reinterpret_cast<const f32x4_t*>(
                stage.accum[0] + r_local * kOutBlockBase + (c4 << 2u));
            float vg0 = vg[0], vg1 = vg[1], vg2 = vg[2], vg3 = vg[3];
            exl3_detail::fwht128(vg0, vg1, vg2, vg3, lane);
            const float g0v = __bfloat162float(__float2bfloat16(vg0 * scale * svh_g_val[0]));
            const float g1v = __bfloat162float(__float2bfloat16(vg1 * scale * svh_g_val[1]));
            const float g2v = __bfloat162float(__float2bfloat16(vg2 * scale * svh_g_val[2]));
            const float g3v = __bfloat162float(__float2bfloat16(vg3 * scale * svh_g_val[3]));

            const f32x4_t vu = *reinterpret_cast<const f32x4_t*>(
                stage.accum[1] + r_local * kOutBlockBase + (c4 << 2u));
            float vu0 = vu[0], vu1 = vu[1], vu2 = vu[2], vu3 = vu[3];
            exl3_detail::fwht128(vu0, vu1, vu2, vu3, lane);
            const float u0v = __bfloat162float(__float2bfloat16(vu0 * scale * svh_u_val[0]));
            const float u1v = __bfloat162float(__float2bfloat16(vu1 * scale * svh_u_val[1]));
            const float u2v = __bfloat162float(__float2bfloat16(vu2 * scale * svh_u_val[2]));
            const float u3v = __bfloat162float(__float2bfloat16(vu3 * scale * svh_u_val[3]));

            float a0 = exl3_swiglu_value(g0v, u0v, mid) * down_suh_val[0];
            float a1 = exl3_swiglu_value(g1v, u1v, mid) * down_suh_val[1];
            float a2 = exl3_swiglu_value(g2v, u2v, mid) * down_suh_val[2];
            float a3 = exl3_swiglu_value(g3v, u3v, mid) * down_suh_val[3];
            exl3_detail::fwht128(a0, a1, a2, a3, lane);
            a0 *= kInvSqrt128;
            a1 *= kInvSqrt128;
            a2 *= kInvSqrt128;
            a3 *= kInvSqrt128;
            float peak = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
            peak = fmaxf(peak, __shfl_xor(peak, 16, 32));
            peak = fmaxf(peak, __shfl_xor(peak, 8, 32));
            peak = fmaxf(peak, __shfl_xor(peak, 4, 32));
            peak = fmaxf(peak, __shfl_xor(peak, 2, 32));
            peak = fmaxf(peak, __shfl_xor(peak, 1, 32));
            const float qscale = peak / 127.0f;
            const float inv = qscale > 0.0f ? 1.0f / qscale : 0.0f;
            auto quant = [&](float v) -> uint32_t {
                const float q = fminf(fmaxf(rintf(v * inv), -128.0f), 127.0f);
                return static_cast<uint32_t>(static_cast<int32_t>(q)) & 0xFFu;
            };
            const uint32_t packed = quant(a0) | (quant(a1) << 8u) | (quant(a2) << 16u) | (quant(a3) << 24u);
            const uint32_t out_row = group_base * kRowTile + r;
            *reinterpret_cast<uint32_t*>(down_codes + static_cast<size_t>(out_row) * orig_out_features + col) = packed;
            if (lane == 0u) {
                down_scales[static_cast<size_t>(out_row) * down_chunks + down_chunk_idx] = qscale;
            }
        }
        if (g + 1u < active_groups) {
            detail::lds_barrier();
        }
    }
}

template <uint32_t kGroups, uint32_t RateX2>
__global__ __launch_bounds__(kThreads)
void gemm_mul24_grouped_kernel_prerot_gate_up_swiglu(
    Exl3GemmArgs gate,
    Exl3GemmArgs up,
    Exl3GroupedChunkMap chunk_map,
    const uint16_t* down_suh,
    uint64_t down_suh_batch_stride,
    uint8_t* down_codes,
    float* down_scales,
    uint32_t bf16_intermediate) {
    gemm_mul24_grouped_prerot_gate_up_swiglu_body<kGroups, RateX2>(
        gate, up, chunk_map, down_suh, down_suh_batch_stride,
        down_codes, down_scales, bf16_intermediate);
}

__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8, 8)))
void gemm_mul24_grouped_kernel_prerot_gate_up_swiglu_4_r8(
    Exl3GemmArgs gate,
    Exl3GemmArgs up,
    Exl3GroupedChunkMap chunk_map,
    const uint16_t* down_suh,
    uint64_t down_suh_batch_stride,
    uint8_t* down_codes,
    float* down_scales,
    uint32_t bf16_intermediate) {
    gemm_mul24_grouped_prerot_gate_up_swiglu_body<4u, 8u>(
        gate, up, chunk_map, down_suh, down_suh_batch_stride,
        down_codes, down_scales, bf16_intermediate);
}

__global__ __launch_bounds__(kThreads)
void gemm_mul24_grouped_kernel_prerot_gate_up_swiglu_6_r8(
    Exl3GemmArgs gate,
    Exl3GemmArgs up,
    Exl3GroupedChunkMap chunk_map,
    const uint16_t* down_suh,
    uint64_t down_suh_batch_stride,
    uint8_t* down_codes,
    float* down_scales,
    uint32_t bf16_intermediate) {
    gemm_mul24_grouped_prerot_gate_up_swiglu_body<6u, 8u>(
        gate, up, chunk_map, down_suh, down_suh_batch_stride,
        down_codes, down_scales, bf16_intermediate);
}

template <uint32_t kGroups, uint32_t kNTiles, uint32_t RateX2>
__global__ __launch_bounds__(kThreads)
void gemm_mul24_grouped_kernel_prerot_down_combine(
    Exl3GemmArgs args,
    Exl3GroupedChunkMap chunk_map,
    Exl3GroupedCombineEpilogue combine) {
    gemm_mul24_grouped_prerot_body<kGroups, kNTiles, RateX2, false, false, true>(
        args, chunk_map, nullptr, 0u, nullptr, 0u, nullptr, nullptr, 0u, combine);
}

__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8, 8)))
void gemm_mul24_grouped_kernel_prerot_down_combine_4_2_r8(
    Exl3GemmArgs args,
    Exl3GroupedChunkMap chunk_map,
    Exl3GroupedCombineEpilogue combine) {
    gemm_mul24_grouped_prerot_body<4u, 2u, 8u, false, false, true>(
        args, chunk_map, nullptr, 0u, nullptr, 0u, nullptr, nullptr, 0u, combine);
}

__global__ __launch_bounds__(128u)
void exl3_grouped_combine_prep_kernel(
    int32_t* __restrict__ row_dst_slot,
    float* __restrict__ packed_weight,
    uint32_t* __restrict__ tok_count,
    const float* __restrict__ sel_weight,
    const int32_t* __restrict__ slot_row_of,
    uint32_t tokens,
    uint32_t top_k,
    uint32_t row_capacity) {
    constexpr uint32_t kWarps = 4u;
    constexpr uint32_t kMaxK = kMoeRouterMaxTopK;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t t = blockIdx.x * kWarps + warp;
    if (t >= tokens) return;

    __shared__ int32_t s_row[kWarps][kMaxK];
    __shared__ float s_w[kWarps][kMaxK];
    const uint64_t base = static_cast<uint64_t>(t) * top_k;

    if (lane < top_k) {
        s_row[warp][lane] = slot_row_of[base + lane];
        s_w[warp][lane] = sel_weight[base + lane];
    }
    __syncwarp();

    if (lane == 0u) {
        for (uint32_t i = 1u; i < top_k; ++i) {
            const int32_t kr = s_row[warp][i];
            const float kw = s_w[warp][i];
            int32_t j = static_cast<int32_t>(i) - 1;
            while (j >= 0 && s_row[warp][j] > kr) {
                s_row[warp][j + 1] = s_row[warp][j];
                s_w[warp][j + 1] = s_w[warp][j];
                --j;
            }
            s_row[warp][j + 1] = kr;
            s_w[warp][j + 1] = kw;
        }
        uint32_t cnt = 0u;
        for (uint32_t i = 0u; i < top_k; ++i) {
            const int32_t r = s_row[warp][i];
            if (r >= 0 && static_cast<uint32_t>(r) < row_capacity) {
                const uint32_t slot = static_cast<uint32_t>(base) + cnt;
                row_dst_slot[r] = static_cast<int32_t>(slot);
                packed_weight[slot] = s_w[warp][i];
                ++cnt;
            }
        }
        tok_count[t] = cnt;
    }
}

template <uint32_t kGroups, uint32_t kNTiles, uint32_t RateX2, bool kPairK, bool kNMajor>
__device__ __forceinline__ void gemm_mul24_grouped_body(Exl3GemmArgs args) {
    constexpr uint32_t kOutBlock = kOutBlockBase * kNTiles;
    constexpr uint32_t kNTilesPerBlock = kOutBlock / 16u;
    constexpr uint32_t kRows = kRowTile * kGroups;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t lane_high = lane >> 4;
    const uint32_t n0 = blockIdx.x * kOutBlock;
    const uint32_t group_index = blockIdx.z;
    const uint32_t orig_k = args.k;
    uint32_t r0 = 0u;
    uint32_t active_rows = 0u;
    uint32_t group_base = 0u;
    if (!exl3_detail::resolve_group_plan<kGroups>(args, group_index, r0, active_rows, group_base))
        return;
    if (n0 >= args.out_features) return;

    constexpr uint32_t kXqPitch = kPairK ? kXqPitch2 : kXqPitch1;
    constexpr uint32_t kStageChunks = kPairK ? 2u : 1u;

    __shared__ __align__(16) uint8_t xbuf[kRows * kXqPitch];
    __shared__ __align__(16) float xs[kRows * kStageChunks];
    __shared__ __align__(16) float accum[kRowTile * kOutBlock];

    const uint16_t* suh = static_cast<const uint16_t*>(args.suh);
    const uint16_t* svh = static_cast<const uint16_t*>(args.svh);
    const shelf::bf16_t* input = static_cast<const shelf::bf16_t*>(args.input);
    const uint32_t n_tiles_total = args.out_features / 16u;
    const uint32_t* trellis = static_cast<const uint32_t*>(args.trellis);

    uint32_t rate = RateX2;
    if constexpr (RateX2 == 0u) {
        const auto entry = args.expert_rates[args.group_expert[group_index]];
        rate = entry.rate_x2;
        trellis += entry.word_offset;
    }
    const uint32_t k_chunks = args.k / 128u;
    const uint32_t k_tiles = args.k / 16u;
    const uint32_t n_tile = blockIdx.x * kNTilesPerBlock + warp * kNTiles;
    const uint32_t kWords = 4u * rate;
    const uint32_t kBits = 128u * rate;
    const uint32_t base_bit = (lane * 4u * rate + rate / 2u + kBits - 16u) % kBits;
    const uint32_t off = base_bit & 31u;
    const uint32_t i0 = base_bit >> 5u;
    const uint32_t i1 = (i0 + 1u) % kWords;
    const uint32_t i2 = (i0 + 2u) % kWords;

    auto stage_chunks = [&]<uint32_t kNc>(uint32_t first_kc) {
        detail::lds_barrier();
        const uint32_t total_tasks = kNc * active_rows;
        for (uint32_t task = warp; task < total_tasks; task += 8u) {
            const uint32_t c = task / active_rows;
            const uint32_t r = task - c * active_rows;
            const uint32_t k_base = (first_kc + c) * 128u;
            int32_t token = static_cast<int32_t>(r);
            if (args.row_token != nullptr) token = args.row_token[group_index * kRowTile + r];
            if (token < 0) {
                if (lane == 0u) xs[c * kRows + r] = 0.f;
                continue;
            }
            if (args.pre_rotated_codes != nullptr) {
                const uint32_t chunks = orig_k / 128u;
                const size_t group_row = static_cast<size_t>(group_base) * kRowTile + r;
                const uint8_t* src = static_cast<const uint8_t*>(args.pre_rotated_codes) +
                                     group_row * orig_k + k_base + lane * 4u;
                *reinterpret_cast<uint32_t*>(xbuf + r * kXqPitch + c * 128u + lane * 4u) =
                    *reinterpret_cast<const uint32_t*>(src);
                if (lane == 0u)
                    xs[c * kRows + r] = args.pre_rotated_scales[group_row * chunks + first_kc + c];
                continue;
            }
            const uint32_t input_row =
                args.row_token != nullptr ? static_cast<uint32_t>(token) : r;
            const shelf::bf16_t* src =
                input + static_cast<uint64_t>(input_row) * args.input_row_stride +
                k_base + lane * 4u;
            float v0 = bf16_value(src + 0) * __half2float(__ushort_as_half(suh[k_base + lane * 4u + 0u]));
            float v1 = bf16_value(src + 1) * __half2float(__ushort_as_half(suh[k_base + lane * 4u + 1u]));
            float v2 = bf16_value(src + 2) * __half2float(__ushort_as_half(suh[k_base + lane * 4u + 2u]));
            float v3 = bf16_value(src + 3) * __half2float(__ushort_as_half(suh[k_base + lane * 4u + 3u]));
            exl3_detail::fwht128(v0, v1, v2, v3, lane);
            v0 *= kInvSqrt128;
            v1 *= kInvSqrt128;
            v2 *= kInvSqrt128;
            v3 *= kInvSqrt128;
            float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            peak = fmaxf(peak, __shfl_xor(peak, 16, 32));
            peak = fmaxf(peak, __shfl_xor(peak, 8, 32));
            peak = fmaxf(peak, __shfl_xor(peak, 4, 32));
            peak = fmaxf(peak, __shfl_xor(peak, 2, 32));
            peak = fmaxf(peak, __shfl_xor(peak, 1, 32));
            const float scale = peak / 127.0f;
            const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
            auto quant = [&](float v) -> uint32_t {
                const float q = fminf(fmaxf(rintf(v * inv), -128.0f), 127.0f);
                return static_cast<uint32_t>(static_cast<int32_t>(q)) & 0xFFu;
            };
            const uint32_t packed = quant(v0) | (quant(v1) << 8) | (quant(v2) << 16) | (quant(v3) << 24);
            *reinterpret_cast<uint32_t*>(xbuf + r * kXqPitch + c * 128u + lane * 4u) = packed;
            if (lane == 0u) xs[c * kRows + r] = scale;
        }
        if (threadIdx.x < kNc * kRows) {
            const uint32_t r = threadIdx.x % kRows;
            if (r >= active_rows) xs[threadIdx.x] = 0.f;
        }
        detail::lds_barrier();
    };

    const float scale = kInvSqrt128 * ::shelf::quantization::exl3::kExl3Int8GridStep;

    if (active_rows <= 2u) {
        float acc_s[kNTiles][2];
#pragma unroll
        for (uint32_t t = 0u; t < kNTiles; ++t) {
            acc_s[t][0] = 0.f;
            acc_s[t][1] = 0.f;
        }
        auto run_small = [&]<uint32_t kNc>(uint32_t first_kc) {
            stage_chunks.template operator()<kNc>(first_kc);
            int32_t acci_s[kNTiles][2];
#pragma unroll
            for (uint32_t t = 0u; t < kNTiles; ++t) {
                acci_s[t][0] = 0;
                acci_s[t][1] = 0;
            }
            auto flush_s = [&](uint32_t c) {
                const float s0 = xs[c * kRows + 0u];
                const float s1 = active_rows > 1u ? xs[c * kRows + 1u] : 0.f;
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t) {
                    const int32_t d0 = acci_s[t][0] + __shfl_xor(acci_s[t][0], 16, 32);
                    acc_s[t][0] += static_cast<float>(d0) * s0;
                    acci_s[t][0] = 0;
                    if (active_rows > 1u) {
                        const int32_t d1 = acci_s[t][1] + __shfl_xor(acci_s[t][1], 16, 32);
                        acc_s[t][1] += static_cast<float>(d1) * s1;
                        acci_s[t][1] = 0;
                    }
                }
            };
            auto dot_step = [&](uint32_t ks, const int32x2_t (&a)[kNTiles]) {
                const int32x2_t x0 = *reinterpret_cast<const int32x2_t*>(
                    xbuf + ks * 16u + lane_high * 8u);
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t) {
                    acci_s[t][0] = exl3_sdot4(a[t][0], x0[0], acci_s[t][0]);
                    acci_s[t][0] = exl3_sdot4(a[t][1], x0[1], acci_s[t][0]);
                }
                if (active_rows > 1u) {
                    const int32x2_t x1 = *reinterpret_cast<const int32x2_t*>(
                        xbuf + kXqPitch + ks * 16u + lane_high * 8u);
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t) {
                        acci_s[t][1] = exl3_sdot4(a[t][0], x1[0], acci_s[t][1]);
                        acci_s[t][1] = exl3_sdot4(a[t][1], x1[1], acci_s[t][1]);
                    }
                }
            };
            if constexpr (RateX2 == 8u) {
#pragma unroll
                for (uint32_t kh = 0u; kh < 2u * kNc; ++kh) {
                    uint32_t tw_buf[kNTiles][4];
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint32_t ks = kh * 4u + j;
#pragma unroll
                        for (uint32_t t = 0u; t < kNTiles; ++t) {
                            const uint32_t* tile = trellis +
                                (kNMajor ? static_cast<uint64_t>(n_tile + t) * k_tiles + first_kc * 8u + ks
                                         : static_cast<uint64_t>(first_kc * 8u + ks) * n_tiles_total + n_tile + t) * 32u;
                            tw_buf[t][j] = tile[lane];
                        }
                    }
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        int32x2_t a[kNTiles];
#pragma unroll
                        for (uint32_t t = 0u; t < kNTiles; ++t) {
                            const TrellisWords tw{0u, tw_buf[t][j], 0u};
                            a[t] = decode_packed_from_words<8u>(tw, lane, 0u, 8u);
                        }
                        dot_step(kh * 4u + j, a);
                    }
                    if ((kh & 1u) == 1u) flush_s(kh >> 1u);
                }
            } else if constexpr (RateX2 == 10u) {
                constexpr uint32_t kWords10 = 40u;
                const uint32_t kt_stride = static_cast<uint32_t>(kNMajor ? kWords10 : (n_tiles_total * kWords10));
#pragma unroll
                for (uint32_t kq = 0u; kq < 2u * kNc; ++kq) {
                    uint32_t w[kNTiles][5];
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t) {
                        const uint32_t* tile = trellis +
                            (kNMajor ? static_cast<uint64_t>(n_tile + t) * k_tiles + first_kc * 8u + kq * 4u
                                     : static_cast<uint64_t>(first_kc * 8u + kq * 4u) * n_tiles_total + n_tile + t) * kWords10;
                        exl3_detail::mul24::fast_load4_rate10(tile + lane, kt_stride, lane, kNMajor, w[t]);
                    }
                    int32x2_t a[kNTiles];
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t)
                        a[t] = exl3_detail::mul24::fast_decode_tile_rate10<0u, true>(w[t][0], w[t][1], lane);
                    dot_step(kq * 4u + 0u, a);
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t)
                        a[t] = exl3_detail::mul24::fast_decode_tile_rate10<1u, true>(w[t][1], w[t][2], lane);
                    dot_step(kq * 4u + 1u, a);
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t)
                        a[t] = exl3_detail::mul24::fast_decode_tile_rate10<2u, true>(w[t][2], w[t][3], lane);
                    dot_step(kq * 4u + 2u, a);
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t)
                        a[t] = exl3_detail::mul24::fast_decode_tile_rate10<3u, true>(w[t][3], w[t][4], lane);
                    dot_step(kq * 4u + 3u, a);
                    if ((kq & 1u) == 1u) flush_s(kq >> 1u);
                }
            } else if constexpr (RateX2 == 12u) {
                constexpr uint32_t kWords12 = 48u;
                const uint32_t kt_stride = static_cast<uint32_t>(kNMajor ? kWords12 : (n_tiles_total * kWords12));
#pragma unroll
                for (uint32_t kq = 0u; kq < 4u * kNc; ++kq) {
                    uint32_t w[kNTiles][3];
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t) {
                        const uint32_t* tile = trellis +
                            (kNMajor ? static_cast<uint64_t>(n_tile + t) * k_tiles + first_kc * 8u + kq * 2u
                                     : static_cast<uint64_t>(first_kc * 8u + kq * 2u) * n_tiles_total + n_tile + t) * kWords12;
                        exl3_detail::mul24::fast_load2_rate12(tile + lane, kt_stride, lane_high, kNMajor, w[t]);
                    }
                    int32x2_t a[kNTiles];
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t)
                        a[t] = exl3_detail::mul24::fast_decode_tile_rate12<false, true>(w[t][0], w[t][1], lane);
                    dot_step(kq * 2u + 0u, a);
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t)
                        a[t] = exl3_detail::mul24::fast_decode_tile_rate12<true, true>(w[t][1], w[t][2], lane);
                    dot_step(kq * 2u + 1u, a);
                    if ((kq & 3u) == 3u) flush_s(kq >> 2u);
                }
            } else {
#pragma unroll 2
                for (uint32_t ks = 0u; ks < 8u * kNc; ++ks) {
                    int32x2_t a[kNTiles];
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t) {
                        const uint32_t* tile = trellis +
                            (kNMajor ? static_cast<uint64_t>(n_tile + t) * k_tiles + first_kc * 8u + ks
                                     : static_cast<uint64_t>(first_kc * 8u + ks) * n_tiles_total + n_tile + t) * kWords;
                        const TrellisWords tw = load_trellis_words<RateX2>(tile, lane, i0, i1, i2);
                        a[t] = decode_packed_from_words<RateX2>(tw, lane, off, rate);
                    }
                    dot_step(ks, a);
                    if ((ks & 7u) == 7u) flush_s(ks >> 3u);
                }
            }
        };
        if constexpr (kPairK) {
            uint32_t kc = 0u;
            for (; kc + 1u < k_chunks; kc += 2u) run_small.template operator()<2u>(kc);
            if (kc < k_chunks) run_small.template operator()<1u>(kc);
        } else {
            for (uint32_t kc = 0u; kc < k_chunks; ++kc) run_small.template operator()<1u>(kc);
        }
        if (lane_high == 0u) {
#pragma unroll
            for (uint32_t t = 0u; t < kNTiles; ++t) {
                accum[0u * kOutBlock + (warp * kNTiles + t) * 16u + lane16] = acc_s[t][0];
                if (active_rows > 1u) {
                    accum[1u * kOutBlock + (warp * kNTiles + t) * 16u + lane16] = acc_s[t][1];
                }
            }
        }
        detail::lds_barrier();
        const uint32_t ep_tasks = active_rows * kNTiles;
        if (warp < ep_tasks) {
            const uint32_t r = warp / kNTiles;
            const uint32_t cb = warp - r * kNTiles;
            const float* src = accum + r * kOutBlock + cb * 128u + lane * 4u;
            float v0 = src[0];
            float v1 = src[1];
            float v2 = src[2];
            float v3 = src[3];
            exl3_detail::fwht128(v0, v1, v2, v3, lane);
            const uint32_t col = n0 + cb * 128u + lane * 4u;
            const float y0 = v0 * scale * __half2float(__ushort_as_half(svh[col + 0]));
            const float y1 = v1 * scale * __half2float(__ushort_as_half(svh[col + 1]));
            const float y2 = v2 * scale * __half2float(__ushort_as_half(svh[col + 2]));
            const float y3 = v3 * scale * __half2float(__ushort_as_half(svh[col + 3]));
            const uint64_t out_base = static_cast<uint64_t>(r) * args.output_row_stride + col;
            if (args.output_dtype == 0u) {
                shelf::bf16_t* dst = static_cast<shelf::bf16_t*>(args.output) + out_base;
                dst[0] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y0))};
                dst[1] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y1))};
                dst[2] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y2))};
                dst[3] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y3))};
            } else {
                float* dst = static_cast<float*>(args.output) + out_base;
                dst[0] = y0;
                dst[1] = y1;
                dst[2] = y2;
                dst[3] = y3;
            }
        }
        return;
    }

    f32x8_t acc[kGroups][kNTiles];
#pragma unroll
    for (uint32_t g = 0u; g < kGroups; ++g)
#pragma unroll
        for (uint32_t t = 0u; t < kNTiles; ++t) acc[g][t] = f32x8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto run_chunks = [&]<uint32_t kNc>(uint32_t first_kc) {
        stage_chunks.template operator()<kNc>(first_kc);

        int32x8_t acci[kGroups][kNTiles];

#pragma unroll
            for (uint32_t g = 0u; g < kGroups; ++g)
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t)
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) acci[g][t][j] = 0;

        auto flush_chunk = [&](uint32_t c) {
#pragma unroll
            for (uint32_t g = 0u; g < kGroups; ++g) {
                const float row_scale = xs[c * kRows + g * kRowTile + lane16];
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t)
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j)
                        acc[g][t][j] += static_cast<float>(acci[g][t][j]) * row_scale;
            }
#pragma unroll
            for (uint32_t g = 0u; g < kGroups; ++g)
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t)
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) acci[g][t][j] = 0;
        };
        auto mma_step = [&](uint32_t ks, const int32x2_t (&a)[kNTiles]) {
#pragma unroll
            for (uint32_t g = 0u; g < kGroups; ++g) {
                if constexpr (kGroups > 1u) {
                    if (g * kRowTile >= active_rows) continue;
                }
                const int32x2_t b = *reinterpret_cast<const int32x2_t*>(
                    xbuf + (g * kRowTile + lane16) * kXqPitch + ks * 16u + lane_high * 8u);
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t) {
                    acci[g][t] = exl3_wmma_iu8(a[t], b, acci[g][t]);
                }
            }
        };
        if constexpr (RateX2 == 8u) {
#pragma unroll
            for (uint32_t kh = 0u; kh < 2u * kNc; ++kh) {
                uint32_t tw_buf[kNTiles][4];
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t ks = kh * 4u + j;
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t) {
                        const uint32_t* tile = trellis +
                            (kNMajor ? static_cast<uint64_t>(n_tile + t) * k_tiles + first_kc * 8u + ks
                                     : static_cast<uint64_t>(first_kc * 8u + ks) * n_tiles_total + n_tile + t) * 32u;
                        tw_buf[t][j] = tile[lane];
                    }
                }
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    int32x2_t a[kNTiles];
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t) {
                        const TrellisWords tw{0u, tw_buf[t][j], 0u};
                        a[t] = decode_packed_from_words<8u>(tw, lane, 0u, 8u);
                    }
                    mma_step(kh * 4u + j, a);
                }
                if ((kh & 1u) == 1u) flush_chunk(kh >> 1u);
            }
        } else if constexpr (RateX2 == 10u) {
            constexpr uint32_t kWords10 = 40u;
            const uint32_t kt_stride = static_cast<uint32_t>(kNMajor ? kWords10 : (n_tiles_total * kWords10));
#pragma unroll
            for (uint32_t kq = 0u; kq < 2u * kNc; ++kq) {
                uint32_t w[kNTiles][5];
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t) {
                    const uint32_t* tile = trellis +
                        (kNMajor ? static_cast<uint64_t>(n_tile + t) * k_tiles + first_kc * 8u + kq * 4u
                                 : static_cast<uint64_t>(first_kc * 8u + kq * 4u) * n_tiles_total + n_tile + t) * kWords10;
                    exl3_detail::mul24::fast_load4_rate10(tile + lane, kt_stride, lane, kNMajor, w[t]);
                }
                int32x2_t a[kNTiles];
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t)
                    a[t] = exl3_detail::mul24::fast_decode_tile_rate10<0u, true>(w[t][0], w[t][1], lane);
                mma_step(kq * 4u + 0u, a);
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t)
                    a[t] = exl3_detail::mul24::fast_decode_tile_rate10<1u, true>(w[t][1], w[t][2], lane);
                mma_step(kq * 4u + 1u, a);
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t)
                    a[t] = exl3_detail::mul24::fast_decode_tile_rate10<2u, true>(w[t][2], w[t][3], lane);
                mma_step(kq * 4u + 2u, a);
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t)
                    a[t] = exl3_detail::mul24::fast_decode_tile_rate10<3u, true>(w[t][3], w[t][4], lane);
                mma_step(kq * 4u + 3u, a);
                if ((kq & 1u) == 1u) flush_chunk(kq >> 1u);
            }
        } else if constexpr (RateX2 == 12u) {
            constexpr uint32_t kWords12 = 48u;
            const uint32_t kt_stride = static_cast<uint32_t>(kNMajor ? kWords12 : (n_tiles_total * kWords12));
#pragma unroll
            for (uint32_t kq = 0u; kq < 4u * kNc; ++kq) {
                uint32_t w[kNTiles][3];
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t) {
                    const uint32_t* tile = trellis +
                        (kNMajor ? static_cast<uint64_t>(n_tile + t) * k_tiles + first_kc * 8u + kq * 2u
                                 : static_cast<uint64_t>(first_kc * 8u + kq * 2u) * n_tiles_total + n_tile + t) * kWords12;
                    exl3_detail::mul24::fast_load2_rate12(tile + lane, kt_stride, lane_high, kNMajor, w[t]);
                }
                int32x2_t a[kNTiles];
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t)
                    a[t] = exl3_detail::mul24::fast_decode_tile_rate12<false, true>(w[t][0], w[t][1], lane);
                mma_step(kq * 2u + 0u, a);
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t)
                    a[t] = exl3_detail::mul24::fast_decode_tile_rate12<true, true>(w[t][1], w[t][2], lane);
                mma_step(kq * 2u + 1u, a);
                if ((kq & 3u) == 3u) flush_chunk(kq >> 2u);
            }
        } else {
        constexpr uint32_t kTileUnroll = RateX2 == 6u && kNTiles == 2u && !kPairK ? 8u : 2u;
#pragma unroll kTileUnroll
        for (uint32_t ks = 0u; ks < 8u * kNc; ++ks) {
            int32x2_t a[kNTiles];
#pragma unroll
            for (uint32_t t = 0u; t < kNTiles; ++t) {
                const uint32_t* tile =
                    trellis + (kNMajor ? static_cast<uint64_t>(n_tile + t) * k_tiles + first_kc * 8u + ks
                                         : static_cast<uint64_t>(first_kc * 8u + ks) * n_tiles_total + n_tile + t) * kWords;
                const TrellisWords tw = load_trellis_words<RateX2>(tile, lane, i0, i1, i2);
                a[t] = decode_packed_from_words<RateX2>(tw, lane, off, rate);
            }
            mma_step(ks, a);
            if ((ks & 7u) == 7u) flush_chunk(ks >> 3u);
        }
        }
    };

    if constexpr (kPairK) {
        uint32_t kc = 0u;
        for (; kc + 1u < k_chunks; kc += 2u) run_chunks.template operator()<2u>(kc);
        if (kc < k_chunks) run_chunks.template operator()<1u>(kc);
    } else {
        for (uint32_t kc = 0u; kc < k_chunks; ++kc) run_chunks.template operator()<1u>(kc);
    }

#pragma unroll
    for (uint32_t g = 0u; g < kGroups; ++g) {
        if constexpr (kGroups > 1u) {
            if (g * kRowTile >= active_rows) continue;
        }
#pragma unroll
        for (uint32_t t = 0u; t < kNTiles; ++t)
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j)
                accum[lane16 * kOutBlock + (warp * kNTiles + t) * 16u + lane_high * 8u + j] = acc[g][t][j];
        detail::lds_barrier();
#pragma unroll
        for (uint32_t ri = 0u; ri < 2u; ++ri) {
            const uint32_t r = g * kRowTile + warp * 2u + ri;
            if (r >= active_rows) continue;
#pragma unroll
            for (uint32_t cb = 0u; cb < kNTiles; ++cb) {
                const float* src = accum + (r - g * kRowTile) * kOutBlock + cb * 128u + lane * 4u;
                float v0 = src[0];
                float v1 = src[1];
                float v2 = src[2];
                float v3 = src[3];
                exl3_detail::fwht128(v0, v1, v2, v3, lane);
                const uint32_t col = n0 + cb * 128u + lane * 4u;
                const float y0 = v0 * scale * __half2float(__ushort_as_half(svh[col + 0]));
                const float y1 = v1 * scale * __half2float(__ushort_as_half(svh[col + 1]));
                const float y2 = v2 * scale * __half2float(__ushort_as_half(svh[col + 2]));
                const float y3 = v3 * scale * __half2float(__ushort_as_half(svh[col + 3]));
                const uint64_t out_base = static_cast<uint64_t>(r) * args.output_row_stride + col;
                if (args.output_dtype == 0u) {
                    shelf::bf16_t* dst = static_cast<shelf::bf16_t*>(args.output) + out_base;
                    dst[0] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y0))};
                    dst[1] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y1))};
                    dst[2] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y2))};
                    dst[3] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y3))};
                } else {
                    float* dst = static_cast<float*>(args.output) + out_base;
                    dst[0] = y0;
                    dst[1] = y1;
                    dst[2] = y2;
                    dst[3] = y3;
                }
            }
        }
        if constexpr (kGroups > 1u) {
            detail::lds_barrier();
        }
    }
}

template <uint32_t kGroups, uint32_t kNTiles, uint32_t RateX2, bool kPairK, bool kNMajor>
__global__ __launch_bounds__(kThreads)

void gemm_mul24_grouped_kernel(Exl3GemmArgs args) {
    gemm_mul24_grouped_body<kGroups, kNTiles, RateX2, kPairK, kNMajor>(args);
}

template <uint32_t kGroups, uint32_t kNTiles, uint32_t RateX2, bool kPairK, bool kNMajor>
__global__ __launch_bounds__(kThreads)

void gemm_mul24_grouped_kernel_gate(Exl3GemmArgs args) {
    gemm_mul24_grouped_body<kGroups, kNTiles, RateX2, kPairK, kNMajor>(args);
}

template <uint32_t kGroups, uint32_t kNTiles, uint32_t RateX2, bool kPairK, bool kNMajor = false>
hipError_t launch_one(const Exl3GemmArgs& args, dim3 grid, hipStream_t stream) {
    if constexpr (kNTiles == 1u)
        gemm_mul24_grouped_kernel_gate<kGroups, kNTiles, RateX2, kPairK, kNMajor>
            <<<grid, kThreads, 0, stream>>>(args);
    else
        gemm_mul24_grouped_kernel<kGroups, kNTiles, RateX2, kPairK, kNMajor>
            <<<grid, kThreads, 0, stream>>>(args);
    return hipGetLastError();
}

// The N-major tile order exists only for the 3/4-bit planes the CPU MoE path shares. A
// separate instantiation keeps the canonical kernels' code unchanged.
template <uint32_t kGroups, uint32_t kNTiles, uint32_t RateX2>
hipError_t launch_nmajor(const Exl3GemmArgs& args, dim3 grid, hipStream_t stream, bool pair_k) {
    if constexpr (RateX2 == 6u || RateX2 == 8u)
        return pair_k ? launch_one<kGroups, kNTiles, RateX2, true, true>(args, grid, stream)
                      : launch_one<kGroups, kNTiles, RateX2, false, true>(args, grid, stream);
    else
        return hipErrorInvalidValue;
}

template <uint32_t kGroups, uint32_t kNTiles>
hipError_t launch_bits(const Exl3GemmArgs& args, dim3 grid, hipStream_t stream) {
    // Pairing two K chunks halves the stage barriers. It pays off when the K loop is long
    // and the per-chunk WMMA count is small (gate/up); down has 5 chunks and regresses.
    const bool pair_k = (args.k / 128u) >= 8u;
#define SHELF_MUL24_BITS(B) \
    case B: \
        if (args.nmajor) return launch_nmajor<kGroups, kNTiles, B>(args, grid, stream, pair_k); \
        return pair_k ? launch_one<kGroups, kNTiles, B, true>(args, grid, stream) \
                      : launch_one<kGroups, kNTiles, B, false>(args, grid, stream);
    switch (args.expert_rates ? 0u : 2u * args.ka + args.half) {
        SHELF_MUL24_BITS(0u);
        SHELF_MUL24_BITS(2u);
        SHELF_MUL24_BITS(4u);
        SHELF_MUL24_BITS(5u);
        SHELF_MUL24_BITS(6u);
        SHELF_MUL24_BITS(7u);
        SHELF_MUL24_BITS(8u);
        SHELF_MUL24_BITS(9u);
        SHELF_MUL24_BITS(10u);
        SHELF_MUL24_BITS(12u);
        SHELF_MUL24_BITS(14u);
        SHELF_MUL24_BITS(16u);
        default: return hipErrorInvalidValue;
    }
#undef SHELF_MUL24_BITS
    return hipGetLastError();
}

template <uint32_t kGroups, uint32_t kNTiles, uint32_t RateX2>
hipError_t launch_prerot_nmajor(const Exl3GemmArgs& args, dim3 grid, hipStream_t stream,
                                Exl3GroupedChunkMap chunk_map) {
    if constexpr (RateX2 == 6u || RateX2 == 8u) {
        gemm_mul24_grouped_kernel_prerot<kGroups, kNTiles, RateX2, true>
            <<<grid, kThreads, 0, stream>>>(args, chunk_map);
        return hipGetLastError();
    } else {
        return hipErrorInvalidValue;
    }
}

template <uint32_t kGroups, uint32_t kNTiles>
hipError_t launch_prerot_bits(const Exl3GemmArgs& args, dim3 grid, hipStream_t stream,
                              Exl3GroupedChunkMap chunk_map) {
#define SHELF_MUL24_PREROT_BITS(B) \
    case B: \
        if (args.nmajor) return launch_prerot_nmajor<kGroups, kNTiles, B>(args, grid, stream, chunk_map); \
        gemm_mul24_grouped_kernel_prerot<kGroups, kNTiles, B, false> \
            <<<grid, kThreads, 0, stream>>>(args, chunk_map); \
        return hipGetLastError();
    switch (args.expert_rates ? 0u : 2u * args.ka + args.half) {
        SHELF_MUL24_PREROT_BITS(0u);
        SHELF_MUL24_PREROT_BITS(2u);
        SHELF_MUL24_PREROT_BITS(4u);
        SHELF_MUL24_PREROT_BITS(5u);
        SHELF_MUL24_PREROT_BITS(6u);
        SHELF_MUL24_PREROT_BITS(7u);
        SHELF_MUL24_PREROT_BITS(8u);
        SHELF_MUL24_PREROT_BITS(9u);
        SHELF_MUL24_PREROT_BITS(10u);
        SHELF_MUL24_PREROT_BITS(12u);
        SHELF_MUL24_PREROT_BITS(14u);
        SHELF_MUL24_PREROT_BITS(16u);
        default: return hipErrorInvalidValue;
    }
#undef SHELF_MUL24_PREROT_BITS
}

template <uint32_t kNTiles>
hipError_t launch_groups(const Exl3GemmArgs& args, dim3 grid, hipStream_t stream,
                         Exl3GroupedChunkMap chunk_map) {
    if (args.pre_rotated_codes != nullptr && args.groups >= 4u &&
        (reinterpret_cast<uintptr_t>(args.pre_rotated_codes) & 15u) == 0u &&
        ((reinterpret_cast<uintptr_t>(args.svh) | args.svh_batch_stride) & 7u) == 0u) {
        if constexpr (kNTiles == 1u) {
            if (args.groups >= 8u) return launch_prerot_bits<8u, 1u>(args, grid, stream, chunk_map);
            if (args.groups >= 6u) return launch_prerot_bits<6u, 1u>(args, grid, stream, chunk_map);
            return launch_prerot_bits<4u, 1u>(args, grid, stream, chunk_map);
        } else {
            return launch_prerot_bits<4u, 2u>(args, grid, stream, chunk_map);
        }
    }
    if (chunk_map.chunks != nullptr) return hipErrorInvalidValue;
    return args.groups >= 2u ? launch_bits<2u, kNTiles>(args, grid, stream)
                             : launch_bits<1u, kNTiles>(args, grid, stream);
}

}  // namespace

namespace {

constexpr uint32_t kActivateWarps = 8u;
constexpr uint32_t kActivateThreads = kActivateWarps * 32u;

__device__ __forceinline__ void exl3_rotate_quantize_128(
    float v0, float v1, float v2, float v3, uint32_t lane,
    uint8_t* codes_dst, float* scale_dst) {
    exl3_detail::fwht128(v0, v1, v2, v3, lane);
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;
    float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    peak = fmaxf(peak, __shfl_xor(peak, 16, 32));
    peak = fmaxf(peak, __shfl_xor(peak, 8, 32));
    peak = fmaxf(peak, __shfl_xor(peak, 4, 32));
    peak = fmaxf(peak, __shfl_xor(peak, 2, 32));
    peak = fmaxf(peak, __shfl_xor(peak, 1, 32));
    const float scale = peak / 127.0f;
    const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    auto quant = [&](float v) -> uint32_t {
        const float q = fminf(fmaxf(rintf(v * inv), -128.0f), 127.0f);
        return static_cast<uint32_t>(static_cast<int32_t>(q)) & 0xFFu;
    };
    const uint32_t packed = quant(v0) | (quant(v1) << 8u) | (quant(v2) << 16u) | (quant(v3) << 24u);
    *reinterpret_cast<uint32_t*>(codes_dst) = packed;
    if (lane == 0u) *scale_dst = scale;
}

__global__ void __launch_bounds__(kActivateThreads) exl3_grouped_activate_rowblock_kernel(
    const shelf::bf16_t* __restrict__ input,
    const uint16_t* __restrict__ suh,
    uint8_t* __restrict__ codes,
    float* __restrict__ scales,
    const uint32_t* __restrict__ group_expert,
    const uint32_t* __restrict__ group_rows,
    const uint32_t* __restrict__ group_count,
    const uint32_t* __restrict__ group_row_base,
    const int32_t* __restrict__ row_token,
    uint32_t row_capacity,
    uint32_t k,
    uint32_t input_row_stride,
    uint64_t suh_batch_stride,
    uint32_t exl3_mod4_packed) {
    const uint32_t row = blockIdx.x;
    if (row >= row_capacity) return;
    const uint32_t group = row / kRowTile;
    if (group >= group_count[0]) return;
    const uint32_t local = row % kRowTile;
    if (local >= group_rows[group]) return;
    const uint32_t base = group_row_base != nullptr ? group_row_base[group] : group;
    const uint32_t out_row = base * kRowTile + local;
    int32_t token = static_cast<int32_t>(out_row);
    if (row_token != nullptr) token = row_token[out_row];
    if (token < 0) return;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t expert = group_expert[group];
    const bool mod4_rowk =
        ::shelf::quantization::exl3::exl3_mod4_axis(exl3_mod4_packed) ==
        ::shelf::quantization::exl3::kExl3Mod4AxisRowK;
    const size_t suh_index = mod4_rowk
        ? static_cast<size_t>(
              ::shelf::quantization::exl3::exl3_mod4_block_offset(expert, exl3_mod4_packed))
        : static_cast<size_t>(expert);
    const uint16_t* suh_e = suh + suh_index * (suh_batch_stride / sizeof(uint16_t));
    const shelf::bf16_t* src = input + static_cast<uint64_t>(token) * input_row_stride;
    const uint32_t chunks = k / 128u;
    const uint32_t active_chunks = mod4_rowk
        ? ::shelf::quantization::exl3::exl3_mod4_expert_blocks(expert, exl3_mod4_packed)
        : chunks;
    const bool vec_suh = (reinterpret_cast<uintptr_t>(suh_e) & 7u) == 0u;
    const bool vec_src = (reinterpret_cast<uintptr_t>(src) & 7u) == 0u;
    for (uint32_t c = warp; c < active_chunks; c += kActivateWarps) {
        const uint32_t off = c * 128u + lane * 4u;
        float s0, s1, s2, s3;
        if (vec_suh) {
            const uint32x2_t sp = *reinterpret_cast<const uint32x2_t*>(suh_e + off);
            s0 = __half2float(__ushort_as_half(static_cast<uint16_t>(sp[0] & 0xFFFFu)));
            s1 = __half2float(__ushort_as_half(static_cast<uint16_t>(sp[0] >> 16u)));
            s2 = __half2float(__ushort_as_half(static_cast<uint16_t>(sp[1] & 0xFFFFu)));
            s3 = __half2float(__ushort_as_half(static_cast<uint16_t>(sp[1] >> 16u)));
        } else {
            s0 = __half2float(__ushort_as_half(suh_e[off + 0u]));
            s1 = __half2float(__ushort_as_half(suh_e[off + 1u]));
            s2 = __half2float(__ushort_as_half(suh_e[off + 2u]));
            s3 = __half2float(__ushort_as_half(suh_e[off + 3u]));
        }
        float v0, v1, v2, v3;
        if (vec_src) {
            const uint32x2_t xp = *reinterpret_cast<const uint32x2_t*>(src + off);
            v0 = __uint_as_float((xp[0] & 0xFFFFu) << 16u) * s0;
            v1 = __uint_as_float(xp[0] & 0xFFFF0000u) * s1;
            v2 = __uint_as_float((xp[1] & 0xFFFFu) << 16u) * s2;
            v3 = __uint_as_float(xp[1] & 0xFFFF0000u) * s3;
        } else {
            v0 = bf16_value(src + off + 0u) * s0;
            v1 = bf16_value(src + off + 1u) * s1;
            v2 = bf16_value(src + off + 2u) * s2;
            v3 = bf16_value(src + off + 3u) * s3;
        }
        exl3_rotate_quantize_128(
            v0, v1, v2, v3, lane,
            codes + static_cast<size_t>(out_row) * k + off,
            scales + static_cast<size_t>(out_row) * chunks + c);
    }
}

__device__ __forceinline__ void build_chunk_map_block(
    const uint32_t* __restrict__ group_expert,
    const uint32_t* __restrict__ group_rows,
    const uint32_t* __restrict__ group_count,
    const uint32_t* __restrict__ expert_group_begin,
    const uint32_t* __restrict__ group_row_base,
    uint2* __restrict__ chunk_map,
    uint32_t* __restrict__ chunk_count,
    uint32_t k_groups,
    uint32_t chunk_cap) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n_groups = group_count[0];
    __shared__ uint32_t s_wave_cnt[2][kActivateWarps];
    uint32_t running = 0u;
    uint32_t buf = 0u;
    for (uint32_t base = 0u; base < n_groups; base += kActivateThreads) {
        const uint32_t g = base + tid;
        bool is_head = false;
        uint2 entry{0u, 0u};
        if (g < n_groups) {
            const uint32_t e = group_expert[g];
            const bool starts = expert_group_begin == nullptr ||
                ((g - expert_group_begin[e]) % k_groups) == 0u;
            if (starts) {
                uint32_t rows_here = group_rows[g];
                if (expert_group_begin != nullptr && k_groups > 1u) {
                    const uint32_t lim = (g + k_groups) < n_groups ? (g + k_groups) : n_groups;
                    for (uint32_t gi = g + 1u; gi < lim; ++gi) {
                        if (group_expert[gi] != e) break;
                        rows_here += group_rows[gi];
                    }
                }
                if (rows_here > 0u) {
                    const uint32_t cap_rows = kRowTile * k_groups;
                    const uint32_t active_rows = rows_here < cap_rows ? rows_here : cap_rows;
                    const uint32_t gbase = group_row_base != nullptr ? group_row_base[g] : g;
                    is_head = true;
                    entry.x = (e & 0xFFFFu) | (active_rows << 16u);
                    entry.y = gbase;
                }
            }
        }
        const uint32_t mask = static_cast<uint32_t>(__ballot(is_head));
        const uint32_t lane_off = __popc(mask & ((1u << lane) - 1u));
        const uint32_t wave_cnt = __popc(mask);
        if (lane == 0u) s_wave_cnt[buf][warp] = wave_cnt;
        detail::lds_barrier();
        uint32_t wave_off = 0u;
        uint32_t strip_total = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < kActivateWarps; ++w) {
            const uint32_t c = s_wave_cnt[buf][w];
            if (w < warp) wave_off += c;
            strip_total += c;
        }
        const uint32_t out_idx = running + wave_off + lane_off;
        if (is_head && out_idx < chunk_cap) {
            chunk_map[out_idx] = entry;
        }
        running += strip_total;
        buf ^= 1u;
    }
    if (tid == 0u) {
        chunk_count[0] = running < chunk_cap ? running : chunk_cap;
    }
}

template <bool kPair>
__global__ void __launch_bounds__(kActivateThreads) exl3_grouped_activate_pair_kernel(
    const shelf::bf16_t* __restrict__ input,
    const uint16_t* __restrict__ suh_a,
    const uint16_t* __restrict__ suh_b,
    uint8_t* __restrict__ codes_a,
    float* __restrict__ scales_a,
    uint8_t* __restrict__ codes_b,
    float* __restrict__ scales_b,
    const uint32_t* __restrict__ group_expert,
    const uint32_t* __restrict__ group_rows,
    const uint32_t* __restrict__ group_count,
    const uint32_t* __restrict__ group_row_base,
    const int32_t* __restrict__ row_token,
    uint32_t row_capacity,
    uint32_t group_cap,
    uint32_t k,
    uint32_t input_row_stride,
    uint64_t suh_a_batch_stride,
    uint64_t suh_b_batch_stride,
    const uint32_t* __restrict__ expert_group_begin,
    uint2* __restrict__ chunk_map,
    uint32_t* __restrict__ chunk_count,
    uint32_t chunk_k_groups,
    uint32_t chunk_cap) {
    const uint32_t group = blockIdx.x;
    if (group == group_cap) {
        if (chunk_map != nullptr && chunk_count != nullptr && chunk_k_groups > 0u && chunk_cap > 0u) {
            build_chunk_map_block(
                group_expert, group_rows, group_count, expert_group_begin,
                group_row_base, chunk_map, chunk_count, chunk_k_groups, chunk_cap);
        }
        return;
    }
    if (group >= group_count[0]) return;
    const uint32_t base = group_row_base != nullptr ? group_row_base[group] : group;
    if (base >= group_cap) return;
    const uint32_t max_local = min(kRowTile, row_capacity - base * kRowTile);
    const uint32_t g_rows = group_rows[group];
    const uint32_t rows_in_group = g_rows < max_local ? g_rows : max_local;
    if (rows_in_group == 0u) return;
    const uint32_t tid = threadIdx.x;
    __shared__ int32_t s_tok[kRowTile];
    if (tid < rows_in_group) {
        const uint32_t out_row = base * kRowTile + tid;
        s_tok[tid] = row_token != nullptr ? row_token[out_row] : static_cast<int32_t>(out_row);
    }
    detail::lds_barrier();
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t expert = __builtin_amdgcn_readfirstlane(group_expert[group]);
    const uint16_t* sa_e = suh_a + static_cast<size_t>(expert) * suh_a_batch_stride / sizeof(uint16_t);
    const uint16_t* sb_e = kPair
        ? (suh_b + static_cast<size_t>(expert) * suh_b_batch_stride / sizeof(uint16_t))
        : nullptr;
    const uint32_t chunks = k / 128u;
    const bool vec_sa = (reinterpret_cast<uintptr_t>(sa_e) & 7u) == 0u;
    const bool vec_sb = kPair && (reinterpret_cast<uintptr_t>(sb_e) & 7u) == 0u;
    const bool vec_in = (reinterpret_cast<uintptr_t>(input) & 7u) == 0u &&
                        (input_row_stride & 3u) == 0u;
    for (uint32_t c = warp; c < chunks; c += kActivateWarps) {
        const uint32_t off = c * 128u + lane * 4u;
        float sa0, sa1, sa2, sa3;
        if (vec_sa) {
            const uint32x2_t sp = *reinterpret_cast<const uint32x2_t*>(sa_e + off);
            sa0 = __half2float(__ushort_as_half(static_cast<uint16_t>(sp[0] & 0xFFFFu)));
            sa1 = __half2float(__ushort_as_half(static_cast<uint16_t>(sp[0] >> 16u)));
            sa2 = __half2float(__ushort_as_half(static_cast<uint16_t>(sp[1] & 0xFFFFu)));
            sa3 = __half2float(__ushort_as_half(static_cast<uint16_t>(sp[1] >> 16u)));
        } else {
            sa0 = __half2float(__ushort_as_half(sa_e[off + 0u]));
            sa1 = __half2float(__ushort_as_half(sa_e[off + 1u]));
            sa2 = __half2float(__ushort_as_half(sa_e[off + 2u]));
            sa3 = __half2float(__ushort_as_half(sa_e[off + 3u]));
        }
        float sb0 = 0.0f, sb1 = 0.0f, sb2 = 0.0f, sb3 = 0.0f;
        if constexpr (kPair) {
            if (vec_sb) {
                const uint32x2_t sp = *reinterpret_cast<const uint32x2_t*>(sb_e + off);
                sb0 = __half2float(__ushort_as_half(static_cast<uint16_t>(sp[0] & 0xFFFFu)));
                sb1 = __half2float(__ushort_as_half(static_cast<uint16_t>(sp[0] >> 16u)));
                sb2 = __half2float(__ushort_as_half(static_cast<uint16_t>(sp[1] & 0xFFFFu)));
                sb3 = __half2float(__ushort_as_half(static_cast<uint16_t>(sp[1] >> 16u)));
            } else {
                sb0 = __half2float(__ushort_as_half(sb_e[off + 0u]));
                sb1 = __half2float(__ushort_as_half(sb_e[off + 1u]));
                sb2 = __half2float(__ushort_as_half(sb_e[off + 2u]));
                sb3 = __half2float(__ushort_as_half(sb_e[off + 3u]));
            }
        }
        for (uint32_t local = 0u; local < rows_in_group; ++local) {
            const int32_t token = s_tok[local];
            if (token < 0) continue;
            const uint32_t out_row = base * kRowTile + local;
            const shelf::bf16_t* src = input + static_cast<uint64_t>(token) * input_row_stride;
            float x0, x1, x2, x3;
            if (vec_in) {
                const uint32x2_t xp = *reinterpret_cast<const uint32x2_t*>(src + off);
                x0 = __uint_as_float((xp[0] & 0xFFFFu) << 16u);
                x1 = __uint_as_float(xp[0] & 0xFFFF0000u);
                x2 = __uint_as_float((xp[1] & 0xFFFFu) << 16u);
                x3 = __uint_as_float(xp[1] & 0xFFFF0000u);
            } else {
                x0 = bf16_value(src + off + 0u);
                x1 = bf16_value(src + off + 1u);
                x2 = bf16_value(src + off + 2u);
                x3 = bf16_value(src + off + 3u);
            }
            exl3_rotate_quantize_128(
                x0 * sa0, x1 * sa1, x2 * sa2, x3 * sa3, lane,
                codes_a + static_cast<size_t>(out_row) * k + off,
                scales_a + static_cast<size_t>(out_row) * chunks + c);
            if constexpr (kPair) {
                exl3_rotate_quantize_128(
                    x0 * sb0, x1 * sb1, x2 * sb2, x3 * sb3, lane,
                    codes_b + static_cast<size_t>(out_row) * k + off,
                    scales_b + static_cast<size_t>(out_row) * chunks + c);
            }
        }
    }
}

template <bool kPair>
__global__ void __launch_bounds__(kActivateThreads) exl3_grouped_activate_pair_token_kernel(
    const shelf::bf16_t* __restrict__ input,
    const uint16_t* __restrict__ suh_a,
    const uint16_t* __restrict__ suh_b,
    uint8_t* __restrict__ codes_a,
    float* __restrict__ scales_a,
    uint8_t* __restrict__ codes_b,
    float* __restrict__ scales_b,
    const int32_t* __restrict__ sel_expert,
    const int32_t* __restrict__ slot_row_of,
    uint32_t tokens,
    uint32_t top_k,
    uint32_t row_capacity,
    uint32_t k,
    uint32_t input_row_stride,
    uint64_t suh_a_batch_stride,
    uint64_t suh_b_batch_stride,
    const uint32_t* __restrict__ group_expert,
    const uint32_t* __restrict__ group_rows,
    const uint32_t* __restrict__ group_count,
    const uint32_t* __restrict__ expert_group_begin,
    const uint32_t* __restrict__ group_row_base,
    uint2* __restrict__ chunk_map,
    uint32_t* __restrict__ chunk_count,
    uint32_t chunk_k_groups,
    uint32_t chunk_cap) {
    const uint32_t t = blockIdx.x;
    if (t == tokens) {
        if (chunk_map != nullptr && chunk_count != nullptr && chunk_k_groups > 0u && chunk_cap > 0u) {
            build_chunk_map_block(
                group_expert, group_rows, group_count, expert_group_begin,
                group_row_base, chunk_map, chunk_count, chunk_k_groups, chunk_cap);
        }
        return;
    }
    const uint32_t tid = threadIdx.x;
    __shared__ int32_t s_exp[kMoeRouterMaxTopK];
    __shared__ int32_t s_row[kMoeRouterMaxTopK];
    if (tid < top_k) {
        const size_t idx = static_cast<size_t>(t) * top_k + tid;
        s_exp[tid] = sel_expert[idx];
        s_row[tid] = slot_row_of[idx];
    }
    detail::lds_barrier();
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t chunks = k / 128u;
    const uint64_t sa_stride_u16 = suh_a_batch_stride / sizeof(uint16_t);
    const uint64_t sb_stride_u16 = kPair ? (suh_b_batch_stride / sizeof(uint16_t)) : 0u;
    const bool vec_sa = ((reinterpret_cast<uintptr_t>(suh_a) | suh_a_batch_stride) & 7u) == 0u;
    const bool vec_sb = kPair && (((reinterpret_cast<uintptr_t>(suh_b) | suh_b_batch_stride) & 7u) == 0u);
    const bool vec_in = (reinterpret_cast<uintptr_t>(input) & 7u) == 0u &&
                        (input_row_stride & 3u) == 0u;
    const shelf::bf16_t* const src = input + static_cast<uint64_t>(t) * input_row_stride;
    for (uint32_t c = warp; c < chunks; c += kActivateWarps) {
        const uint32_t off = c * 128u + lane * 4u;
        float x0, x1, x2, x3;
        if (vec_in) {
            const uint32x2_t xp = *reinterpret_cast<const uint32x2_t*>(src + off);
            x0 = __uint_as_float((xp[0] & 0xFFFFu) << 16u);
            x1 = __uint_as_float(xp[0] & 0xFFFF0000u);
            x2 = __uint_as_float((xp[1] & 0xFFFFu) << 16u);
            x3 = __uint_as_float(xp[1] & 0xFFFF0000u);
        } else {
            x0 = bf16_value(src + off + 0u);
            x1 = bf16_value(src + off + 1u);
            x2 = bf16_value(src + off + 2u);
            x3 = bf16_value(src + off + 3u);
        }
        for (uint32_t j = 0u; j < top_k; ++j) {
            const int32_t exp = s_exp[j];
            const int32_t out_row = s_row[j];
            if (exp < 0 || out_row < 0 || static_cast<uint32_t>(out_row) >= row_capacity) continue;
            const uint16_t* sa_e = suh_a + static_cast<size_t>(exp) * sa_stride_u16;
            float sa0, sa1, sa2, sa3;
            if (vec_sa) {
                const uint32x2_t sp = *reinterpret_cast<const uint32x2_t*>(sa_e + off);
                sa0 = __half2float(__ushort_as_half(static_cast<uint16_t>(sp[0] & 0xFFFFu)));
                sa1 = __half2float(__ushort_as_half(static_cast<uint16_t>(sp[0] >> 16u)));
                sa2 = __half2float(__ushort_as_half(static_cast<uint16_t>(sp[1] & 0xFFFFu)));
                sa3 = __half2float(__ushort_as_half(static_cast<uint16_t>(sp[1] >> 16u)));
            } else {
                sa0 = __half2float(__ushort_as_half(sa_e[off + 0u]));
                sa1 = __half2float(__ushort_as_half(sa_e[off + 1u]));
                sa2 = __half2float(__ushort_as_half(sa_e[off + 2u]));
                sa3 = __half2float(__ushort_as_half(sa_e[off + 3u]));
            }
            exl3_rotate_quantize_128(
                x0 * sa0, x1 * sa1, x2 * sa2, x3 * sa3, lane,
                codes_a + static_cast<size_t>(out_row) * k + off,
                scales_a + static_cast<size_t>(out_row) * chunks + c);
            if constexpr (kPair) {
                const uint16_t* sb_e = suh_b + static_cast<size_t>(exp) * sb_stride_u16;
                float sb0, sb1, sb2, sb3;
                if (vec_sb) {
                    const uint32x2_t sp = *reinterpret_cast<const uint32x2_t*>(sb_e + off);
                    sb0 = __half2float(__ushort_as_half(static_cast<uint16_t>(sp[0] & 0xFFFFu)));
                    sb1 = __half2float(__ushort_as_half(static_cast<uint16_t>(sp[0] >> 16u)));
                    sb2 = __half2float(__ushort_as_half(static_cast<uint16_t>(sp[1] & 0xFFFFu)));
                    sb3 = __half2float(__ushort_as_half(static_cast<uint16_t>(sp[1] >> 16u)));
                } else {
                    sb0 = __half2float(__ushort_as_half(sb_e[off + 0u]));
                    sb1 = __half2float(__ushort_as_half(sb_e[off + 1u]));
                    sb2 = __half2float(__ushort_as_half(sb_e[off + 2u]));
                    sb3 = __half2float(__ushort_as_half(sb_e[off + 3u]));
                }
                exl3_rotate_quantize_128(
                    x0 * sb0, x1 * sb1, x2 * sb2, x3 * sb3, lane,
                    codes_b + static_cast<size_t>(out_row) * k + off,
                    scales_b + static_cast<size_t>(out_row) * chunks + c);
            }
        }
    }
}

template <bool kSwiglu>
__global__ void __launch_bounds__(kActivateThreads) exl3_grouped_activate_kernel(
    const shelf::bf16_t* __restrict__ input,
    const shelf::bf16_t* __restrict__ gate,
    const shelf::bf16_t* __restrict__ up,
    uint32_t gate_row_stride,
    uint32_t up_row_stride,
    uint32_t bf16_intermediate,
    const uint16_t* __restrict__ suh,
    uint8_t* __restrict__ codes,
    float* __restrict__ scales,
    const uint32_t* __restrict__ group_expert,
    const uint32_t* __restrict__ group_rows,
    const uint32_t* __restrict__ group_count,
    const uint32_t* __restrict__ group_row_base,
    const int32_t* __restrict__ row_token,
    uint32_t row_capacity,
    uint32_t k,
    uint32_t input_row_stride,
    uint64_t suh_batch_stride,
    uint32_t exl3_mod4_packed) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * kActivateWarps + warp;
    if (row >= row_capacity) return;
    const uint32_t group = row / kRowTile;
    if (group >= group_count[0]) return;
    const uint32_t local = row % kRowTile;
    if (local >= group_rows[group]) return;
    const uint32_t base = group_row_base != nullptr ? group_row_base[group] : group;
    const uint32_t out_row = base * kRowTile + local;
    int32_t token = static_cast<int32_t>(out_row);
    if (row_token != nullptr) token = row_token[out_row];
    if (token < 0) return;
    const uint32_t expert = group_expert[group];
    const bool mod4_rowk =
        ::shelf::quantization::exl3::exl3_mod4_axis(exl3_mod4_packed) ==
        ::shelf::quantization::exl3::kExl3Mod4AxisRowK;
    const size_t suh_index = mod4_rowk
        ? static_cast<size_t>(
              ::shelf::quantization::exl3::exl3_mod4_block_offset(expert, exl3_mod4_packed))
        : static_cast<size_t>(expert);
    const uint16_t* suh_e = suh + suh_index * (suh_batch_stride / sizeof(uint16_t));
    const shelf::bf16_t* src = input + static_cast<uint64_t>(token) * input_row_stride;
    const shelf::bf16_t* gate_row = gate + static_cast<uint64_t>(token) * gate_row_stride;
    const shelf::bf16_t* up_row = up + static_cast<uint64_t>(token) * up_row_stride;
    const uint32_t chunks = k / 128u;
    const uint32_t active_chunks = mod4_rowk
        ? ::shelf::quantization::exl3::exl3_mod4_expert_blocks(expert, exl3_mod4_packed)
        : chunks;
    const bool vec_suh = (reinterpret_cast<uintptr_t>(suh_e) & 7u) == 0u;
    const bool vec_src = !kSwiglu && (reinterpret_cast<uintptr_t>(src) & 7u) == 0u;
    const bool vec_gu = kSwiglu && (reinterpret_cast<uintptr_t>(gate_row) & 7u) == 0u &&
                        (reinterpret_cast<uintptr_t>(up_row) & 7u) == 0u;
    for (uint32_t c = 0u; c < active_chunks; ++c) {
        const uint32_t k_base = c * 128u;
        const uint32_t off = k_base + lane * 4u;
        float s0, s1, s2, s3;
        if (vec_suh) {
            const uint32x2_t sp = *reinterpret_cast<const uint32x2_t*>(suh_e + off);
            s0 = __half2float(__ushort_as_half(static_cast<uint16_t>(sp[0] & 0xFFFFu)));
            s1 = __half2float(__ushort_as_half(static_cast<uint16_t>(sp[0] >> 16u)));
            s2 = __half2float(__ushort_as_half(static_cast<uint16_t>(sp[1] & 0xFFFFu)));
            s3 = __half2float(__ushort_as_half(static_cast<uint16_t>(sp[1] >> 16u)));
        } else {
            s0 = __half2float(__ushort_as_half(suh_e[off + 0u]));
            s1 = __half2float(__ushort_as_half(suh_e[off + 1u]));
            s2 = __half2float(__ushort_as_half(suh_e[off + 2u]));
            s3 = __half2float(__ushort_as_half(suh_e[off + 3u]));
        }
        float v0, v1, v2, v3;
        if constexpr (kSwiglu) {
            float g0, g1, g2, g3, u0, u1, u2, u3;
            if (vec_gu) {
                const uint32x2_t gp = *reinterpret_cast<const uint32x2_t*>(gate_row + off);
                const uint32x2_t up_p = *reinterpret_cast<const uint32x2_t*>(up_row + off);
                g0 = __uint_as_float((gp[0] & 0xFFFFu) << 16u);
                g1 = __uint_as_float(gp[0] & 0xFFFF0000u);
                g2 = __uint_as_float((gp[1] & 0xFFFFu) << 16u);
                g3 = __uint_as_float(gp[1] & 0xFFFF0000u);
                u0 = __uint_as_float((up_p[0] & 0xFFFFu) << 16u);
                u1 = __uint_as_float(up_p[0] & 0xFFFF0000u);
                u2 = __uint_as_float((up_p[1] & 0xFFFFu) << 16u);
                u3 = __uint_as_float(up_p[1] & 0xFFFF0000u);
            } else {
                g0 = bf16_value(gate_row + off + 0u);
                g1 = bf16_value(gate_row + off + 1u);
                g2 = bf16_value(gate_row + off + 2u);
                g3 = bf16_value(gate_row + off + 3u);
                u0 = bf16_value(up_row + off + 0u);
                u1 = bf16_value(up_row + off + 1u);
                u2 = bf16_value(up_row + off + 2u);
                u3 = bf16_value(up_row + off + 3u);
            }
            v0 = exl3_swiglu_value(g0, u0, bf16_intermediate != 0u) * s0;
            v1 = exl3_swiglu_value(g1, u1, bf16_intermediate != 0u) * s1;
            v2 = exl3_swiglu_value(g2, u2, bf16_intermediate != 0u) * s2;
            v3 = exl3_swiglu_value(g3, u3, bf16_intermediate != 0u) * s3;
        } else {
            if (vec_src) {
                const uint32x2_t xp = *reinterpret_cast<const uint32x2_t*>(src + off);
                v0 = __uint_as_float((xp[0] & 0xFFFFu) << 16u) * s0;
                v1 = __uint_as_float(xp[0] & 0xFFFF0000u) * s1;
                v2 = __uint_as_float((xp[1] & 0xFFFFu) << 16u) * s2;
                v3 = __uint_as_float(xp[1] & 0xFFFF0000u) * s3;
            } else {
                v0 = bf16_value(src + off + 0u) * s0;
                v1 = bf16_value(src + off + 1u) * s1;
                v2 = bf16_value(src + off + 2u) * s2;
                v3 = bf16_value(src + off + 3u) * s3;
            }
        }
        exl3_detail::fwht128(v0, v1, v2, v3, lane);
        v0 *= kInvSqrt128;
        v1 *= kInvSqrt128;
        v2 *= kInvSqrt128;
        v3 *= kInvSqrt128;
        float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        peak = fmaxf(peak, __shfl_xor(peak, 16, 32));
        peak = fmaxf(peak, __shfl_xor(peak, 8, 32));
        peak = fmaxf(peak, __shfl_xor(peak, 4, 32));
        peak = fmaxf(peak, __shfl_xor(peak, 2, 32));
        peak = fmaxf(peak, __shfl_xor(peak, 1, 32));
        const float scale = peak / 127.0f;
        const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
        auto quant = [&](float v) -> uint32_t {
            const float q = fminf(fmaxf(rintf(v * inv), -128.0f), 127.0f);
            return static_cast<uint32_t>(static_cast<int32_t>(q)) & 0xFFu;
        };
        const uint32_t packed = quant(v0) | (quant(v1) << 8) | (quant(v2) << 16) |
                                (quant(v3) << 24);
        *reinterpret_cast<uint32_t*>(codes + static_cast<size_t>(out_row) * k + off) = packed;
        if (lane == 0u) scales[static_cast<size_t>(out_row) * chunks + c] = scale;
    }
}

}  // namespace

hipError_t launch_exl3_grouped_activate(
    const void* input,
    const void* suh,
    void* codes,
    float* scales,
    const uint32_t* group_expert,
    const uint32_t* group_rows,
    const uint32_t* group_count,
    const uint32_t* group_row_base,
    const int32_t* row_token,
    uint32_t row_capacity,
    uint32_t k,
    uint32_t input_row_stride,
    uint64_t suh_batch_stride,
    hipStream_t stream,
    uint32_t exl3_mod4_packed) {
    if (input == nullptr || suh == nullptr || codes == nullptr || scales == nullptr ||
        group_expert == nullptr || group_rows == nullptr || group_count == nullptr)
        return hipErrorInvalidValue;
    if (row_capacity == 0u || k == 0u || (k % 128u) != 0u ||
        (reinterpret_cast<uintptr_t>(codes) & 3u) != 0u) return hipErrorInvalidValue;
    if (k >= 1024u) {
        const dim3 grid(row_capacity);
        exl3_grouped_activate_rowblock_kernel<<<grid, kActivateThreads, 0, stream>>>(
            static_cast<const shelf::bf16_t*>(input), static_cast<const uint16_t*>(suh),
            static_cast<uint8_t*>(codes), scales, group_expert, group_rows, group_count,
            group_row_base, row_token, row_capacity, k, input_row_stride, suh_batch_stride,
            exl3_mod4_packed);
        return hipGetLastError();
    }
    const dim3 grid((row_capacity + kActivateWarps - 1u) / kActivateWarps);
    exl3_grouped_activate_kernel<false><<<grid, kActivateThreads, 0, stream>>>(
        static_cast<const shelf::bf16_t*>(input), nullptr, nullptr, 0u, 0u, 0u,
        static_cast<const uint16_t*>(suh), static_cast<uint8_t*>(codes), scales,
        group_expert, group_rows, group_count, group_row_base, row_token, row_capacity, k,
        input_row_stride, suh_batch_stride, exl3_mod4_packed);
    return hipGetLastError();
}

hipError_t launch_exl3_grouped_activate_pair(
    const void* input,
    const void* suh_a,
    const void* suh_b,
    void* codes_a,
    float* scales_a,
    void* codes_b,
    float* scales_b,
    const uint32_t* group_expert,
    const uint32_t* group_rows,
    const uint32_t* group_count,
    const uint32_t* group_row_base,
    const int32_t* row_token,
    uint32_t row_capacity,
    uint32_t k,
    uint32_t input_row_stride,
    uint64_t suh_a_batch_stride,
    uint64_t suh_b_batch_stride,
    hipStream_t stream,
    const uint32_t* expert_group_begin,
    uint2* chunk_map,
    uint32_t* chunk_count,
    uint32_t chunk_k_groups,
    uint32_t chunk_cap,
    const int32_t* sel_expert,
    const int32_t* slot_row_of,
    uint32_t tokens,
    uint32_t top_k) {
    const bool has_b = suh_b != nullptr || codes_b != nullptr || scales_b != nullptr;
    if (input == nullptr || suh_a == nullptr || codes_a == nullptr || scales_a == nullptr ||
        (has_b && (suh_b == nullptr || codes_b == nullptr || scales_b == nullptr)) ||
        group_expert == nullptr || group_rows == nullptr || group_count == nullptr)
        return hipErrorInvalidValue;
    if (row_capacity == 0u || k == 0u || (k % 128u) != 0u ||
        (reinterpret_cast<uintptr_t>(codes_a) & 3u) != 0u ||
        (has_b && (reinterpret_cast<uintptr_t>(codes_b) & 3u) != 0u))
        return hipErrorInvalidValue;
    const uint32_t group_cap = 1u + (row_capacity - 1u) / kRowTile;
    const bool build_chunks =
        chunk_map != nullptr && chunk_count != nullptr && chunk_k_groups > 0u && chunk_cap > 0u;
    if ((chunk_map != nullptr || chunk_count != nullptr || chunk_k_groups != 0u || chunk_cap != 0u) &&
        (!build_chunks || (chunk_k_groups != 4u && chunk_k_groups != 6u && chunk_k_groups != 8u)))
        return hipErrorInvalidValue;
    if (sel_expert != nullptr && slot_row_of != nullptr && tokens > 0u &&
        top_k > 0u && top_k <= kMoeRouterMaxTopK) {
        const dim3 grid(build_chunks ? (tokens + 1u) : tokens);
        if (has_b) {
            exl3_grouped_activate_pair_token_kernel<true><<<grid, kActivateThreads, 0, stream>>>(
                static_cast<const shelf::bf16_t*>(input),
                static_cast<const uint16_t*>(suh_a), static_cast<const uint16_t*>(suh_b),
                static_cast<uint8_t*>(codes_a), scales_a,
                static_cast<uint8_t*>(codes_b), scales_b,
                sel_expert, slot_row_of, tokens, top_k, row_capacity, k, input_row_stride,
                suh_a_batch_stride, suh_b_batch_stride, group_expert, group_rows, group_count,
                expert_group_begin, group_row_base, chunk_map, chunk_count, chunk_k_groups, chunk_cap);
        } else {
            exl3_grouped_activate_pair_token_kernel<false><<<grid, kActivateThreads, 0, stream>>>(
                static_cast<const shelf::bf16_t*>(input),
                static_cast<const uint16_t*>(suh_a), nullptr,
                static_cast<uint8_t*>(codes_a), scales_a,
                nullptr, nullptr,
                sel_expert, slot_row_of, tokens, top_k, row_capacity, k, input_row_stride,
                suh_a_batch_stride, 0u, group_expert, group_rows, group_count,
                expert_group_begin, group_row_base, chunk_map, chunk_count, chunk_k_groups, chunk_cap);
        }
        return hipGetLastError();
    }
    const dim3 grid(build_chunks ? (group_cap + 1u) : group_cap);
    if (has_b) {
        exl3_grouped_activate_pair_kernel<true><<<grid, kActivateThreads, 0, stream>>>(
            static_cast<const shelf::bf16_t*>(input),
            static_cast<const uint16_t*>(suh_a), static_cast<const uint16_t*>(suh_b),
            static_cast<uint8_t*>(codes_a), scales_a,
            static_cast<uint8_t*>(codes_b), scales_b,
            group_expert, group_rows, group_count, group_row_base, row_token,
            row_capacity, group_cap, k, input_row_stride, suh_a_batch_stride, suh_b_batch_stride,
            expert_group_begin, chunk_map, chunk_count, chunk_k_groups, chunk_cap);
    } else {
        exl3_grouped_activate_pair_kernel<false><<<grid, kActivateThreads, 0, stream>>>(
            static_cast<const shelf::bf16_t*>(input),
            static_cast<const uint16_t*>(suh_a), nullptr,
            static_cast<uint8_t*>(codes_a), scales_a,
            nullptr, nullptr,
            group_expert, group_rows, group_count, group_row_base, row_token,
            row_capacity, group_cap, k, input_row_stride, suh_a_batch_stride, 0u,
            expert_group_begin, chunk_map, chunk_count, chunk_k_groups, chunk_cap);
    }
    return hipGetLastError();
}

hipError_t launch_exl3_mul24_grouped_prerot_up_swiglu_activate(
    const Exl3GemmArgs& up,
    const void* gate_out,
    uint32_t gate_row_stride,
    const void* down_suh,
    uint64_t down_suh_batch_stride,
    void* down_codes,
    float* down_scales,
    uint32_t bf16_intermediate,
    uint32_t grid_x,
    uint32_t grid_z,
    hipStream_t stream,
    Exl3GroupedChunkMap chunk_map) {
    if (!detail::device_supports_gfx12_wmma()) return hipErrorNotSupported;
    if (!chunk_map.valid_for(up.groups >= 8u ? 8u : up.groups >= 6u ? 6u : 4u))
        return hipErrorInvalidValue;
    if (up.trellis == nullptr || up.svh == nullptr || up.pre_rotated_codes == nullptr ||
        up.pre_rotated_scales == nullptr || up.group_expert == nullptr ||
        up.group_rows == nullptr || up.group_count == nullptr ||
        gate_out == nullptr || down_suh == nullptr || down_codes == nullptr ||
        down_scales == nullptr) {
        return hipErrorInvalidValue;
    }
    if (up.nmajor || up.expert_rates != nullptr || up.k == 0u || (up.k % 128u) != 0u ||
        up.out_features == 0u || (up.out_features % kOutBlockBase) != 0u ||
        grid_x != up.out_features / kOutBlockBase || grid_z == 0u ||
        gate_row_stride < up.out_features || (gate_row_stride & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(up.pre_rotated_codes) & 15u) != 0u ||
        ((reinterpret_cast<uintptr_t>(up.svh) | up.svh_batch_stride) & 7u) != 0u ||
        ((reinterpret_cast<uintptr_t>(gate_out)) & 7u) != 0u ||
        ((reinterpret_cast<uintptr_t>(down_suh) | down_suh_batch_stride) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(down_codes) & 3u) != 0u ||
        up.groups < 4u) {
        return hipErrorNotSupported;
    }
    const uint32_t rate_x2 = 2u * up.ka + up.half;
    if (rate_x2 != 6u && rate_x2 != 8u && rate_x2 != 10u && rate_x2 != 12u) return hipErrorNotSupported;
    const dim3 grid(grid_x, 1u, grid_z);
    auto launch_rate = [&]<uint32_t kG>() -> hipError_t {
        if (rate_x2 == 8u) {
            gemm_mul24_grouped_kernel_prerot_up_swiglu<kG, 8u><<<grid, kThreads, 0, stream>>>(
                up, chunk_map, static_cast<const shelf::bf16_t*>(gate_out), gate_row_stride,
                static_cast<const uint16_t*>(down_suh), down_suh_batch_stride,
                static_cast<uint8_t*>(down_codes), down_scales, bf16_intermediate);
        } else if (rate_x2 == 10u) {
            gemm_mul24_grouped_kernel_prerot_up_swiglu<kG, 10u><<<grid, kThreads, 0, stream>>>(
                up, chunk_map, static_cast<const shelf::bf16_t*>(gate_out), gate_row_stride,
                static_cast<const uint16_t*>(down_suh), down_suh_batch_stride,
                static_cast<uint8_t*>(down_codes), down_scales, bf16_intermediate);
        } else if (rate_x2 == 12u) {
            gemm_mul24_grouped_kernel_prerot_up_swiglu<kG, 12u><<<grid, kThreads, 0, stream>>>(
                up, chunk_map, static_cast<const shelf::bf16_t*>(gate_out), gate_row_stride,
                static_cast<const uint16_t*>(down_suh), down_suh_batch_stride,
                static_cast<uint8_t*>(down_codes), down_scales, bf16_intermediate);
        } else {
            gemm_mul24_grouped_kernel_prerot_up_swiglu<kG, 6u><<<grid, kThreads, 0, stream>>>(
                up, chunk_map, static_cast<const shelf::bf16_t*>(gate_out), gate_row_stride,
                static_cast<const uint16_t*>(down_suh), down_suh_batch_stride,
                static_cast<uint8_t*>(down_codes), down_scales, bf16_intermediate);
        }
        return hipGetLastError();
    };
    if (up.groups >= 8u) return launch_rate.template operator()<8u>();
    if (up.groups >= 6u) return launch_rate.template operator()<6u>();
    return launch_rate.template operator()<4u>();
}

hipError_t launch_exl3_mul24_grouped_prerot_gate_up_swiglu_activate(
    const Exl3GemmArgs& gate,
    const Exl3GemmArgs& up,
    const void* down_suh,
    uint64_t down_suh_batch_stride,
    void* down_codes,
    float* down_scales,
    uint32_t bf16_intermediate,
    uint32_t n_tiles,
    uint32_t grid_x,
    uint32_t grid_z,
    hipStream_t stream,
    Exl3GroupedChunkMap chunk_map) {
    if (!detail::device_supports_gfx12_wmma()) return hipErrorNotSupported;
    if (n_tiles != 1u) return hipErrorInvalidValue;
    const uint32_t k_groups = gate.groups >= 6u ? 6u : 4u;
    if (!chunk_map.valid_for(k_groups) || chunk_map.chunks == nullptr) return hipErrorInvalidValue;
    if (gate.trellis == nullptr || gate.svh == nullptr || gate.pre_rotated_codes == nullptr ||
        gate.pre_rotated_scales == nullptr || up.trellis == nullptr || up.svh == nullptr ||
        up.pre_rotated_codes == nullptr || up.pre_rotated_scales == nullptr ||
        down_suh == nullptr || down_codes == nullptr || down_scales == nullptr) {
        return hipErrorInvalidValue;
    }
    if (gate.nmajor || up.nmajor || gate.expert_rates != nullptr || up.expert_rates != nullptr ||
        gate.k == 0u || (gate.k % 128u) != 0u || gate.k != up.k ||
        gate.out_features == 0u || gate.out_features != up.out_features ||
        (gate.out_features % kOutBlockBase) != 0u ||
        grid_x != gate.out_features / kOutBlockBase || grid_z == 0u ||
        gate.ka != up.ka || gate.half != up.half ||
        gate.exl3_mod4_packed != up.exl3_mod4_packed ||
        (reinterpret_cast<uintptr_t>(gate.pre_rotated_codes) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(up.pre_rotated_codes) & 15u) != 0u ||
        ((reinterpret_cast<uintptr_t>(gate.svh) | gate.svh_batch_stride) & 7u) != 0u ||
        ((reinterpret_cast<uintptr_t>(up.svh) | up.svh_batch_stride) & 7u) != 0u ||
        ((reinterpret_cast<uintptr_t>(down_suh) | down_suh_batch_stride) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(down_codes) & 3u) != 0u ||
        gate.groups < 4u) {
        return hipErrorNotSupported;
    }
    const uint32_t rate_x2 = 2u * gate.ka + gate.half;
    if (rate_x2 != 6u && rate_x2 != 8u && rate_x2 != 10u && rate_x2 != 12u) return hipErrorNotSupported;
    const dim3 grid(grid_x, 1u, grid_z);
    if (k_groups == 6u) {
        if (rate_x2 == 8u) {
            gemm_mul24_grouped_kernel_prerot_gate_up_swiglu_6_r8<<<grid, kThreads, 0, stream>>>(
                gate, up, chunk_map, static_cast<const uint16_t*>(down_suh), down_suh_batch_stride,
                static_cast<uint8_t*>(down_codes), down_scales, bf16_intermediate);
        } else if (rate_x2 == 10u) {
            gemm_mul24_grouped_kernel_prerot_gate_up_swiglu<6u, 10u><<<grid, kThreads, 0, stream>>>(
                gate, up, chunk_map, static_cast<const uint16_t*>(down_suh), down_suh_batch_stride,
                static_cast<uint8_t*>(down_codes), down_scales, bf16_intermediate);
        } else if (rate_x2 == 12u) {
            gemm_mul24_grouped_kernel_prerot_gate_up_swiglu<6u, 12u><<<grid, kThreads, 0, stream>>>(
                gate, up, chunk_map, static_cast<const uint16_t*>(down_suh), down_suh_batch_stride,
                static_cast<uint8_t*>(down_codes), down_scales, bf16_intermediate);
        } else {
            gemm_mul24_grouped_kernel_prerot_gate_up_swiglu<6u, 6u><<<grid, kThreads, 0, stream>>>(
                gate, up, chunk_map, static_cast<const uint16_t*>(down_suh), down_suh_batch_stride,
                static_cast<uint8_t*>(down_codes), down_scales, bf16_intermediate);
        }
        return hipGetLastError();
    }
    if (rate_x2 == 8u) {
        gemm_mul24_grouped_kernel_prerot_gate_up_swiglu_4_r8<<<grid, kThreads, 0, stream>>>(
            gate, up, chunk_map, static_cast<const uint16_t*>(down_suh), down_suh_batch_stride,
            static_cast<uint8_t*>(down_codes), down_scales, bf16_intermediate);
    } else if (rate_x2 == 10u) {
        gemm_mul24_grouped_kernel_prerot_gate_up_swiglu<4u, 10u><<<grid, kThreads, 0, stream>>>(
            gate, up, chunk_map, static_cast<const uint16_t*>(down_suh), down_suh_batch_stride,
            static_cast<uint8_t*>(down_codes), down_scales, bf16_intermediate);
    } else if (rate_x2 == 12u) {
        gemm_mul24_grouped_kernel_prerot_gate_up_swiglu<4u, 12u><<<grid, kThreads, 0, stream>>>(
            gate, up, chunk_map, static_cast<const uint16_t*>(down_suh), down_suh_batch_stride,
            static_cast<uint8_t*>(down_codes), down_scales, bf16_intermediate);
    } else {
        gemm_mul24_grouped_kernel_prerot_gate_up_swiglu<4u, 6u><<<grid, kThreads, 0, stream>>>(
            gate, up, chunk_map, static_cast<const uint16_t*>(down_suh), down_suh_batch_stride,
            static_cast<uint8_t*>(down_codes), down_scales, bf16_intermediate);
    }
    return hipGetLastError();
}

hipError_t launch_exl3_grouped_combine_prep(
    int32_t* row_dst_slot,
    float* packed_weight,
    uint32_t* tok_count,
    const float* sel_weight,
    const int32_t* slot_row_of,
    uint32_t tokens,
    uint32_t top_k,
    uint32_t row_capacity,
    hipStream_t stream) {
    if (row_dst_slot == nullptr || packed_weight == nullptr || tok_count == nullptr ||
        sel_weight == nullptr || slot_row_of == nullptr || tokens == 0u ||
        top_k == 0u || top_k > kMoeRouterMaxTopK || row_capacity == 0u) {
        return hipErrorInvalidValue;
    }
    const uint64_t total_slots64 = static_cast<uint64_t>(tokens) * top_k;
    if (total_slots64 > INT32_MAX) return hipErrorInvalidValue;
    const hipError_t merr = hipMemsetAsync(
        row_dst_slot, 0xFF, static_cast<size_t>(row_capacity) * sizeof(int32_t), stream);
    if (merr != hipSuccess) return merr;
    const uint32_t blocks = (tokens + 3u) / 4u;
    exl3_grouped_combine_prep_kernel<<<blocks, 128u, 0, stream>>>(
        row_dst_slot, packed_weight, tok_count, sel_weight, slot_row_of,
        tokens, top_k, row_capacity);
    return hipGetLastError();
}

hipError_t launch_exl3_mul24_grouped_prerot_down_combine(
    const Exl3GemmArgs& args,
    const Exl3GroupedCombineEpilogue& combine,
    uint32_t n_tiles,
    uint32_t grid_x,
    uint32_t grid_z,
    hipStream_t stream,
    Exl3GroupedChunkMap chunk_map) {
    if (!detail::device_supports_gfx12_wmma()) return hipErrorNotSupported;
    if (n_tiles != 1u && n_tiles != 2u) return hipErrorInvalidValue;
    if (n_tiles == 2u && quantization::exl3::exl3_mod4_axis(args.exl3_mod4_packed) ==
                             quantization::exl3::kExl3Mod4AxisColN) {
        return hipErrorInvalidValue;
    }
    const uint32_t tile_groups =
        n_tiles == 2u ? 4u : (args.groups >= 8u ? 8u : args.groups >= 6u ? 6u : 4u);
    if (!chunk_map.valid_for(tile_groups)) return hipErrorInvalidValue;
    if (args.trellis == nullptr || args.svh == nullptr || args.pre_rotated_codes == nullptr ||
        args.pre_rotated_scales == nullptr || args.group_expert == nullptr ||
        args.group_rows == nullptr || args.group_count == nullptr ||
        combine.packed_bf16 == nullptr || combine.row_dst_slot == nullptr ||
        combine.max_dst_slots == 0u || combine.max_dst_slots > INT32_MAX ||
        combine.row_stride < args.out_features || args.output == nullptr || args.output_dtype != 0u ||
        (combine.row_stride & 3u) != 0u || (reinterpret_cast<uintptr_t>(combine.packed_bf16) & 7u) != 0u ||
        combine.row_capacity == 0u) {
        return hipErrorInvalidValue;
    }
    if (args.nmajor || args.expert_rates != nullptr || args.k == 0u || (args.k % 128u) != 0u ||
        args.out_features == 0u || args.out_features % (kOutBlockBase * n_tiles) != 0u ||
        grid_x != args.out_features / (kOutBlockBase * n_tiles) || grid_z == 0u ||
        (reinterpret_cast<uintptr_t>(args.pre_rotated_codes) & 15u) != 0u ||
        ((reinterpret_cast<uintptr_t>(args.svh) | args.svh_batch_stride) & 7u) != 0u ||
        args.groups < 4u) {
        return hipErrorNotSupported;
    }
    const uint32_t rate_x2 = 2u * args.ka + args.half;
    if (rate_x2 != 6u && rate_x2 != 8u && rate_x2 != 10u && rate_x2 != 12u) return hipErrorNotSupported;
    const dim3 grid(grid_x, 1u, grid_z);
    auto launch_rate = [&]<uint32_t kG, uint32_t kNT>() -> hipError_t {
        if (rate_x2 == 8u) {
            gemm_mul24_grouped_kernel_prerot_down_combine<kG, kNT, 8u>
                <<<grid, kThreads, 0, stream>>>(args, chunk_map, combine);
        } else if (rate_x2 == 10u) {
            gemm_mul24_grouped_kernel_prerot_down_combine<kG, kNT, 10u>
                <<<grid, kThreads, 0, stream>>>(args, chunk_map, combine);
        } else if (rate_x2 == 12u) {
            gemm_mul24_grouped_kernel_prerot_down_combine<kG, kNT, 12u>
                <<<grid, kThreads, 0, stream>>>(args, chunk_map, combine);
        } else {
            gemm_mul24_grouped_kernel_prerot_down_combine<kG, kNT, 6u>
                <<<grid, kThreads, 0, stream>>>(args, chunk_map, combine);
        }
        return hipGetLastError();
    };
    if (n_tiles == 2u) {
        if (rate_x2 == 8u) {
            gemm_mul24_grouped_kernel_prerot_down_combine_4_2_r8
                <<<grid, kThreads, 0, stream>>>(args, chunk_map, combine);
            return hipGetLastError();
        }
        return launch_rate.template operator()<4u, 2u>();
    }
    if (args.groups >= 8u) return launch_rate.template operator()<8u, 1u>();
    if (args.groups >= 6u) return launch_rate.template operator()<6u, 1u>();
    return launch_rate.template operator()<4u, 1u>();
}

hipError_t launch_exl3_grouped_swiglu_activate(
    const void* gate,
    const void* up,
    const void* suh,
    void* codes,
    float* scales,
    const uint32_t* group_expert,
    const uint32_t* group_rows,
    const uint32_t* group_count,
    const uint32_t* group_row_base,
    const int32_t* row_token,
    uint32_t row_capacity,
    uint32_t k,
    uint32_t gate_row_stride,
    uint32_t up_row_stride,
    uint32_t bf16_intermediate,
    uint64_t suh_batch_stride,
    hipStream_t stream,
    uint32_t exl3_mod4_packed) {
    if (gate == nullptr || up == nullptr || suh == nullptr || codes == nullptr ||
        scales == nullptr || group_expert == nullptr || group_rows == nullptr ||
        group_count == nullptr)
        return hipErrorInvalidValue;
    if (row_capacity == 0u || k == 0u || (k % 128u) != 0u ||
        (reinterpret_cast<uintptr_t>(codes) & 3u) != 0u) return hipErrorInvalidValue;
    const dim3 grid((row_capacity + kActivateWarps - 1u) / kActivateWarps);
    exl3_grouped_activate_kernel<true><<<grid, kActivateThreads, 0, stream>>>(
        nullptr, static_cast<const shelf::bf16_t*>(gate), static_cast<const shelf::bf16_t*>(up),
        gate_row_stride, up_row_stride, bf16_intermediate,
        static_cast<const uint16_t*>(suh), static_cast<uint8_t*>(codes), scales,
        group_expert, group_rows, group_count, group_row_base, row_token, row_capacity, k,
        0u, suh_batch_stride, exl3_mod4_packed);
    return hipGetLastError();
}

hipError_t launch_exl3_mul24_grouped(const Exl3GemmArgs& args, uint32_t n_tiles, uint32_t grid_x,
                                     uint32_t grid_z, hipStream_t stream,
                                     Exl3GroupedChunkMap chunk_map) {
    if (n_tiles == 2u && quantization::exl3::exl3_mod4_axis(args.exl3_mod4_packed) ==
                             quantization::exl3::kExl3Mod4AxisColN)
        return hipErrorInvalidValue;
    if (!chunk_map.valid_for(n_tiles == 2u ? 4u : (args.groups >= 8u ? 8u : args.groups >= 6u ? 6u : 4u)))
        return hipErrorInvalidValue;
    if (args.group_expert == nullptr || (n_tiles != 1u && n_tiles != 2u)) return hipErrorInvalidValue;
    if (args.k == 0u || args.k % 128u != 0u || args.out_features == 0u ||
        args.out_features % (kOutBlockBase * n_tiles) != 0u ||
        grid_x != args.out_features / (kOutBlockBase * n_tiles) || grid_z == 0u ||
        (args.pre_rotated_codes != nullptr && (args.pre_rotated_scales == nullptr ||
            (reinterpret_cast<uintptr_t>(args.pre_rotated_codes) & 3u) != 0u)))
        return hipErrorInvalidValue;
    if (args.expert_rates) {
        if (args.ka || args.half || args.trellis_batch_stride) return hipErrorInvalidValue;
    } else if (args.ka > 8u || args.half > 1u ||
               !quantization::exl3::exl3_valid_rate_x2(2u * args.ka + args.half)) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(grid_x, 1u, grid_z);
    return n_tiles == 2u ? launch_groups<2u>(args, grid, stream, chunk_map)
                         : launch_groups<1u>(args, grid, stream, chunk_map);
}

namespace {

constexpr uint32_t kGateUpThreads = 512u;
constexpr uint32_t kGateUpReduceThreads = 256u;

template <uint32_t kNTiles, uint32_t RateX2, bool kPairK, bool kNMajor = false>
__device__ __forceinline__ void gemm_mul24_grouped_gate_up_swiglu_body(
    Exl3GemmArgs gate,
    Exl3GemmArgs up,
    void* act_output,
    uint32_t act_row_stride,
    uint32_t bf16_intermediate) {
    constexpr uint32_t kOutBlock = kOutBlockBase * kNTiles;
    constexpr uint32_t kNTilesPerBlock = kOutBlock / 16u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t half = warp >> 3u;
    const uint32_t w = warp & 7u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t lane_high = lane >> 4u;
    const uint32_t n0 = blockIdx.x * kOutBlock;
    const uint32_t group_index = blockIdx.z;

    uint32_t r0 = 0u;
    uint32_t active_rows = 0u;
    uint32_t group_base = 0u;
    if (!exl3_detail::resolve_group_plan<1u>(gate, group_index, r0, active_rows, group_base))
        return;
    uint32_t u_r0 = 0u;
    uint32_t up_rows = 0u;
    uint32_t up_base = 0u;
    if (!exl3_detail::resolve_group_plan<1u>(up, group_index, u_r0, up_rows, up_base))
        return;
    if (active_rows != up_rows || group_base != up_base) return;
    if (n0 >= gate.out_features) return;

    constexpr uint32_t kXqPitch = kPairK ? kXqPitch2 : kXqPitch1;
    constexpr uint32_t kStageChunks = kPairK ? 2u : 1u;
    union WorkSmem {
        uint8_t xbuf[2][kRowTile * kXqPitch];
        float accum[2][kRowTile * kOutBlockBase];
    };
    __shared__ __align__(16) WorkSmem work;
    __shared__ __align__(16) float xs[2][kRowTile * kStageChunks];
    __shared__ __align__(16) shelf::bf16_t out_bf16[2][kRowTile * kOutBlockBase];

    Exl3GemmArgs args = (half == 0u) ? gate : up;
    const uint16_t* suh = static_cast<const uint16_t*>(args.suh);
    const uint16_t* svh = static_cast<const uint16_t*>(args.svh);
    const shelf::bf16_t* input = static_cast<const shelf::bf16_t*>(args.input);
    const uint32_t n_tiles_total = args.out_features / 16u;
    const uint32_t* trellis = static_cast<const uint32_t*>(args.trellis);
    const uint32_t k_chunks = args.k / 128u;
    const uint32_t k_tiles = args.k / 16u;
    const uint32_t n_tile = blockIdx.x * kNTilesPerBlock + w * kNTiles;

    constexpr uint32_t kWords = 4u * RateX2;
    constexpr uint32_t kBits = 128u * RateX2;
    const uint32_t base_bit = (lane * 4u * RateX2 + RateX2 / 2u + kBits - 16u) % kBits;
    const uint32_t off = base_bit & 31u;
    const uint32_t i0 = base_bit >> 5u;
    const uint32_t i1 = (i0 + 1u) % kWords;
    const uint32_t i2 = (i0 + 2u) % kWords;

    auto stage_gu_chunks = [&]<uint32_t kNc>(uint32_t first_kc) {
        detail::lds_barrier();
        const uint32_t total_tasks = kNc * active_rows;
        for (uint32_t task = w; task < total_tasks; task += 8u) {
            const uint32_t c = task / active_rows;
            const uint32_t r = task - c * active_rows;
            const uint32_t k_base = (first_kc + c) * 128u;
            int32_t token = static_cast<int32_t>(r);
            if (args.row_token != nullptr) token = args.row_token[group_index * kRowTile + r];
            if (token < 0) {
                if (lane == 0u) xs[half][c * kRowTile + r] = 0.f;
                continue;
            }
            const uint32_t input_row =
                args.row_token != nullptr ? static_cast<uint32_t>(token) : r;
            const shelf::bf16_t* src =
                input + static_cast<uint64_t>(input_row) * args.input_row_stride +
                k_base + lane * 4u;
            float v0 = bf16_value(src + 0) * __half2float(__ushort_as_half(suh[k_base + lane * 4u + 0u]));
            float v1 = bf16_value(src + 1) * __half2float(__ushort_as_half(suh[k_base + lane * 4u + 1u]));
            float v2 = bf16_value(src + 2) * __half2float(__ushort_as_half(suh[k_base + lane * 4u + 2u]));
            float v3 = bf16_value(src + 3) * __half2float(__ushort_as_half(suh[k_base + lane * 4u + 3u]));
            exl3_detail::fwht128(v0, v1, v2, v3, lane);
            v0 *= kInvSqrt128;
            v1 *= kInvSqrt128;
            v2 *= kInvSqrt128;
            v3 *= kInvSqrt128;
            float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            peak = fmaxf(peak, __shfl_xor(peak, 16, 32));
            peak = fmaxf(peak, __shfl_xor(peak, 8, 32));
            peak = fmaxf(peak, __shfl_xor(peak, 4, 32));
            peak = fmaxf(peak, __shfl_xor(peak, 2, 32));
            peak = fmaxf(peak, __shfl_xor(peak, 1, 32));
            const float scale = peak / 127.0f;
            const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
            auto quant = [&](float v) -> uint32_t {
                const float q = fminf(fmaxf(rintf(v * inv), -128.0f), 127.0f);
                return static_cast<uint32_t>(static_cast<int32_t>(q)) & 0xFFu;
            };
            const uint32_t packed = quant(v0) | (quant(v1) << 8) | (quant(v2) << 16) | (quant(v3) << 24);
            *reinterpret_cast<uint32_t*>(work.xbuf[half] + r * kXqPitch + c * 128u + lane * 4u) = packed;
            if (lane == 0u) xs[half][c * kRowTile + r] = scale;
        }
        if (w == 0u && lane < kNc * kRowTile) {
            const uint32_t r = lane % kRowTile;
            if (r >= active_rows) xs[half][lane] = 0.f;
        }
        detail::lds_barrier();
    };

    const float scale = kInvSqrt128 * ::shelf::quantization::exl3::kExl3Int8GridStep;

    if (active_rows <= 2u) {
        float acc_s[kNTiles][2];
#pragma unroll
        for (uint32_t t = 0u; t < kNTiles; ++t) {
            acc_s[t][0] = 0.f;
            acc_s[t][1] = 0.f;
        }
        auto run_gu_small = [&]<uint32_t kNc>(uint32_t first_kc) {
            stage_gu_chunks.template operator()<kNc>(first_kc);
            int32_t acci_s[kNTiles][2];
#pragma unroll
            for (uint32_t t = 0u; t < kNTiles; ++t) {
                acci_s[t][0] = 0;
                acci_s[t][1] = 0;
            }
            auto gu_flush_s = [&](uint32_t c) {
                const float s0 = xs[half][c * kRowTile + 0u];
                const float s1 = active_rows > 1u ? xs[half][c * kRowTile + 1u] : 0.f;
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t) {
                    const int32_t d0 = acci_s[t][0] + __shfl_xor(acci_s[t][0], 16, 32);
                    acc_s[t][0] += static_cast<float>(d0) * s0;
                    acci_s[t][0] = 0;
                    if (active_rows > 1u) {
                        const int32_t d1 = acci_s[t][1] + __shfl_xor(acci_s[t][1], 16, 32);
                        acc_s[t][1] += static_cast<float>(d1) * s1;
                        acci_s[t][1] = 0;
                    }
                }
            };
            auto gu_dot = [&](uint32_t ks, const int32x2_t (&a)[kNTiles]) {
                const int32x2_t x0 = *reinterpret_cast<const int32x2_t*>(
                    work.xbuf[half] + ks * 16u + lane_high * 8u);
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t) {
                    acci_s[t][0] = exl3_sdot4(a[t][0], x0[0], acci_s[t][0]);
                    acci_s[t][0] = exl3_sdot4(a[t][1], x0[1], acci_s[t][0]);
                }
                if (active_rows > 1u) {
                    const int32x2_t x1 = *reinterpret_cast<const int32x2_t*>(
                        work.xbuf[half] + kXqPitch + ks * 16u + lane_high * 8u);
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t) {
                        acci_s[t][1] = exl3_sdot4(a[t][0], x1[0], acci_s[t][1]);
                        acci_s[t][1] = exl3_sdot4(a[t][1], x1[1], acci_s[t][1]);
                    }
                }
            };
            if constexpr (RateX2 == 8u) {
#pragma unroll
                for (uint32_t kh = 0u; kh < 2u * kNc; ++kh) {
                    uint32_t tw_buf[kNTiles][4];
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint32_t ks = kh * 4u + j;
#pragma unroll
                        for (uint32_t t = 0u; t < kNTiles; ++t) {
                            const uint32_t* tile = trellis +
                                (kNMajor ? static_cast<uint64_t>(n_tile + t) * k_tiles + first_kc * 8u + ks
                                         : static_cast<uint64_t>(first_kc * 8u + ks) * n_tiles_total + n_tile + t) * 32u;
                            tw_buf[t][j] = tile[lane];
                        }
                    }
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        int32x2_t a[kNTiles];
#pragma unroll
                        for (uint32_t t = 0u; t < kNTiles; ++t) {
                            const TrellisWords tw{0u, tw_buf[t][j], 0u};
                            a[t] = decode_packed_from_words<8u>(tw, lane, 0u, 8u);
                        }
                        gu_dot(kh * 4u + j, a);
                    }
                    if ((kh & 1u) == 1u) gu_flush_s(kh >> 1u);
                }
            } else if constexpr (RateX2 == 10u) {
                const uint32_t kt_stride = n_tiles_total * kWords;
#pragma unroll
                for (uint32_t kq = 0u; kq < 2u * kNc; ++kq) {
                    uint32_t rw[kNTiles][5];
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t) {
                        const uint32_t* tile =
                            trellis + (static_cast<uint64_t>(first_kc * 8u + kq * 4u) * n_tiles_total + n_tile + t) * kWords;
                        exl3_detail::mul24::fast_load4_rate10(tile + lane, kt_stride, lane, false, rw[t]);
                    }
                    int32x2_t a[kNTiles];
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t)
                        a[t] = exl3_detail::mul24::fast_decode_tile_rate10<0u, true>(rw[t][0], rw[t][1], lane);
                    gu_dot(kq * 4u + 0u, a);
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t)
                        a[t] = exl3_detail::mul24::fast_decode_tile_rate10<1u, true>(rw[t][1], rw[t][2], lane);
                    gu_dot(kq * 4u + 1u, a);
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t)
                        a[t] = exl3_detail::mul24::fast_decode_tile_rate10<2u, true>(rw[t][2], rw[t][3], lane);
                    gu_dot(kq * 4u + 2u, a);
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t)
                        a[t] = exl3_detail::mul24::fast_decode_tile_rate10<3u, true>(rw[t][3], rw[t][4], lane);
                    gu_dot(kq * 4u + 3u, a);
                    if ((kq & 1u) == 1u) gu_flush_s(kq >> 1u);
                }
            } else if constexpr (RateX2 == 12u) {
                const uint32_t kt_stride = n_tiles_total * kWords;
#pragma unroll
                for (uint32_t kq = 0u; kq < 4u * kNc; ++kq) {
                    uint32_t rw[kNTiles][3];
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t) {
                        const uint32_t* tile =
                            trellis + (static_cast<uint64_t>(first_kc * 8u + kq * 2u) * n_tiles_total + n_tile + t) * kWords;
                        exl3_detail::mul24::fast_load2_rate12(tile + lane, kt_stride, lane_high, false, rw[t]);
                    }
                    int32x2_t a[kNTiles];
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t)
                        a[t] = exl3_detail::mul24::fast_decode_tile_rate12<false, true>(rw[t][0], rw[t][1], lane);
                    gu_dot(kq * 2u + 0u, a);
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t)
                        a[t] = exl3_detail::mul24::fast_decode_tile_rate12<true, true>(rw[t][1], rw[t][2], lane);
                    gu_dot(kq * 2u + 1u, a);
                    if ((kq & 3u) == 3u) gu_flush_s(kq >> 2u);
                }
            } else {
#pragma unroll 2
                for (uint32_t ks = 0u; ks < 8u * kNc; ++ks) {
                    int32x2_t a[kNTiles];
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t) {
                        const uint32_t* tile =
                            trellis + (static_cast<uint64_t>(first_kc * 8u + ks) * n_tiles_total + n_tile + t) * kWords;
                        const TrellisWords tw = load_trellis_words<RateX2>(tile, lane, i0, i1, i2);
                        a[t] = decode_packed_from_words<RateX2>(tw, lane, off, RateX2);
                    }
                    gu_dot(ks, a);
                    if ((ks & 7u) == 7u) gu_flush_s(ks >> 3u);
                }
            }
        };
        if constexpr (kPairK) {
            uint32_t kc = 0u;
            for (; kc + 1u < k_chunks; kc += 2u) run_gu_small.template operator()<2u>(kc);
            if (kc < k_chunks) run_gu_small.template operator()<1u>(kc);
        } else {
            for (uint32_t kc = 0u; kc < k_chunks; ++kc) run_gu_small.template operator()<1u>(kc);
        }
#pragma unroll
        for (uint32_t cb = 0u; cb < kNTiles; ++cb) {
            detail::lds_barrier();
            if (lane_high == 0u) {
                if constexpr (kNTiles == 1u) {
                    work.accum[half][0u * kOutBlockBase + w * 16u + lane16] = acc_s[0][0];
                    if (active_rows > 1u)
                        work.accum[half][1u * kOutBlockBase + w * 16u + lane16] = acc_s[0][1];
                } else {
                    if ((w >> 2u) == cb) {
                        const uint32_t local_w = (w & 3u) * 2u;
#pragma unroll
                        for (uint32_t t = 0u; t < kNTiles; ++t) {
                            work.accum[half][0u * kOutBlockBase + (local_w + t) * 16u + lane16] = acc_s[t][0];
                            if (active_rows > 1u)
                                work.accum[half][1u * kOutBlockBase + (local_w + t) * 16u + lane16] = acc_s[t][1];
                        }
                    }
                }
            }
            detail::lds_barrier();
            if (w < active_rows) {
                const uint32_t r = w;
                const float* src = work.accum[half] + r * kOutBlockBase + lane * 4u;
                float v0 = src[0];
                float v1 = src[1];
                float v2 = src[2];
                float v3 = src[3];
                exl3_detail::fwht128(v0, v1, v2, v3, lane);
                const uint32_t col = n0 + cb * kOutBlockBase + lane * 4u;
                const float y0 = v0 * scale * __half2float(__ushort_as_half(svh[col + 0u]));
                const float y1 = v1 * scale * __half2float(__ushort_as_half(svh[col + 1u]));
                const float y2 = v2 * scale * __half2float(__ushort_as_half(svh[col + 2u]));
                const float y3 = v3 * scale * __half2float(__ushort_as_half(svh[col + 3u]));
                shelf::bf16_t* smem = out_bf16[half] + r * kOutBlockBase + lane * 4u;
                smem[0] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y0))};
                smem[1] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y1))};
                smem[2] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y2))};
                smem[3] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y3))};
            }
            detail::lds_barrier();
            const uint32_t total = active_rows * kOutBlockBase;
            shelf::bf16_t* dst_base = static_cast<shelf::bf16_t*>(act_output) +
                                      static_cast<uint64_t>(group_base) * kRowTile * act_row_stride +
                                      n0 + cb * kOutBlockBase;
            if (tid < total) {
                const uint32_t r = tid >> 7u;
                const uint32_t c = tid & 127u;
                const float g = bf16_value(out_bf16[0] + tid);
                const float u = bf16_value(out_bf16[1] + tid);
                const float y = exl3_swiglu_value(g, u, bf16_intermediate != 0u);
                dst_base[static_cast<uint64_t>(r) * act_row_stride + c] =
                    shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y))};
            }
        }
        return;
    }

    f32x8_t acc[kNTiles];
#pragma unroll
    for (uint32_t t = 0u; t < kNTiles; ++t)
        acc[t] = f32x8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto run_chunks = [&]<uint32_t kNc>(uint32_t first_kc) {
        stage_gu_chunks.template operator()<kNc>(first_kc);

        int32x8_t acci[kNTiles];
#pragma unroll
        for (uint32_t t = 0u; t < kNTiles; ++t)
            acci[t] = int32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

        auto gu_flush = [&](uint32_t c) {
            const float row_scale = xs[half][c * kRowTile + lane16];
#pragma unroll
            for (uint32_t t = 0u; t < kNTiles; ++t)
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j)
                    acc[t][j] += static_cast<float>(acci[t][j]) * row_scale;
#pragma unroll
            for (uint32_t t = 0u; t < kNTiles; ++t)
                acci[t] = int32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        };
        auto gu_step = [&](uint32_t ks, const int32x2_t (&a)[kNTiles]) {
            const int32x2_t b = *reinterpret_cast<const int32x2_t*>(
                work.xbuf[half] + lane16 * kXqPitch + ks * 16u + lane_high * 8u);
#pragma unroll
            for (uint32_t t = 0u; t < kNTiles; ++t)
                acci[t] = exl3_wmma_iu8(a[t], b, acci[t]);
        };
        if constexpr (RateX2 == 8u) {
#pragma unroll
            for (uint32_t kh = 0u; kh < 2u * kNc; ++kh) {
                uint32_t tw_buf[kNTiles][4];
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t ks = kh * 4u + j;
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t) {
                        const uint32_t* tile = trellis +
                            (kNMajor ? static_cast<uint64_t>(n_tile + t) * k_tiles + first_kc * 8u + ks
                                     : static_cast<uint64_t>(first_kc * 8u + ks) * n_tiles_total + n_tile + t) * 32u;
                        tw_buf[t][j] = tile[lane];
                    }
                }
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    int32x2_t a[kNTiles];
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t) {
                        const TrellisWords tw{0u, tw_buf[t][j], 0u};
                        a[t] = decode_packed_from_words<8u>(tw, lane, 0u, 8u);
                    }
                    gu_step(kh * 4u + j, a);
                }
                if ((kh & 1u) == 1u) gu_flush(kh >> 1u);
            }
        } else if constexpr (RateX2 == 10u) {
            const uint32_t kt_stride = n_tiles_total * kWords;
#pragma unroll
            for (uint32_t kq = 0u; kq < 2u * kNc; ++kq) {
                uint32_t rw[kNTiles][5];
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t) {
                    const uint32_t* tile =
                        trellis + (static_cast<uint64_t>(first_kc * 8u + kq * 4u) * n_tiles_total + n_tile + t) * kWords;
                    exl3_detail::mul24::fast_load4_rate10(tile + lane, kt_stride, lane, false, rw[t]);
                }
                int32x2_t a[kNTiles];
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t)
                    a[t] = exl3_detail::mul24::fast_decode_tile_rate10<0u, true>(rw[t][0], rw[t][1], lane);
                gu_step(kq * 4u + 0u, a);
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t)
                    a[t] = exl3_detail::mul24::fast_decode_tile_rate10<1u, true>(rw[t][1], rw[t][2], lane);
                gu_step(kq * 4u + 1u, a);
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t)
                    a[t] = exl3_detail::mul24::fast_decode_tile_rate10<2u, true>(rw[t][2], rw[t][3], lane);
                gu_step(kq * 4u + 2u, a);
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t)
                    a[t] = exl3_detail::mul24::fast_decode_tile_rate10<3u, true>(rw[t][3], rw[t][4], lane);
                gu_step(kq * 4u + 3u, a);
                if ((kq & 1u) == 1u) gu_flush(kq >> 1u);
            }
        } else if constexpr (RateX2 == 12u) {
            const uint32_t kt_stride = n_tiles_total * kWords;
#pragma unroll
            for (uint32_t kq = 0u; kq < 4u * kNc; ++kq) {
                uint32_t rw[kNTiles][3];
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t) {
                    const uint32_t* tile =
                        trellis + (static_cast<uint64_t>(first_kc * 8u + kq * 2u) * n_tiles_total + n_tile + t) * kWords;
                    exl3_detail::mul24::fast_load2_rate12(tile + lane, kt_stride, lane_high, false, rw[t]);
                }
                int32x2_t a[kNTiles];
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t)
                    a[t] = exl3_detail::mul24::fast_decode_tile_rate12<false, true>(rw[t][0], rw[t][1], lane);
                gu_step(kq * 2u + 0u, a);
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t)
                    a[t] = exl3_detail::mul24::fast_decode_tile_rate12<true, true>(rw[t][1], rw[t][2], lane);
                gu_step(kq * 2u + 1u, a);
                if ((kq & 3u) == 3u) gu_flush(kq >> 2u);
            }
        } else {
#pragma unroll 2
        for (uint32_t ks = 0u; ks < 8u * kNc; ++ks) {
            TrellisWords tw[kNTiles];
#pragma unroll
            for (uint32_t t = 0u; t < kNTiles; ++t) {
                const uint32_t* tile =
                    trellis + (static_cast<uint64_t>(first_kc * 8u + ks) * n_tiles_total + n_tile + t) * kWords;
                tw[t] = load_trellis_words<RateX2>(tile, lane, i0, i1, i2);
            }
            int32x2_t a[kNTiles];
#pragma unroll
            for (uint32_t t = 0u; t < kNTiles; ++t) {
                a[t] = decode_packed_from_words<RateX2>(tw[t], lane, off, RateX2);
            }
            gu_step(ks, a);
            if ((ks & 7u) == 7u) gu_flush(ks >> 3u);
        }
        }
    };

    if constexpr (kPairK) {
        uint32_t kc = 0u;
        for (; kc + 1u < k_chunks; kc += 2u) run_chunks.template operator()<2u>(kc);
        if (kc < k_chunks) run_chunks.template operator()<1u>(kc);
    } else {
        for (uint32_t kc = 0u; kc < k_chunks; ++kc) run_chunks.template operator()<1u>(kc);
    }

#pragma unroll
    for (uint32_t cb = 0u; cb < kNTiles; ++cb) {
        detail::lds_barrier();
        if constexpr (kNTiles == 1u) {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j)
                work.accum[half][lane16 * kOutBlockBase + w * 16u + lane_high * 8u + j] = acc[0][j];
        } else {
            if ((w >> 2u) == cb) {
                const uint32_t local_w = (w & 3u) * 2u;
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t)
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j)
                        work.accum[half][lane16 * kOutBlockBase + (local_w + t) * 16u + lane_high * 8u + j] = acc[t][j];
            }
        }
        detail::lds_barrier();
        for (uint32_t r = w; r < active_rows; r += 8u) {
            const float* src = work.accum[half] + r * kOutBlockBase + lane * 4u;
            float v0 = src[0];
            float v1 = src[1];
            float v2 = src[2];
            float v3 = src[3];
            exl3_detail::fwht128(v0, v1, v2, v3, lane);
            const uint32_t col = n0 + cb * kOutBlockBase + lane * 4u;
            const float y0 = v0 * scale * __half2float(__ushort_as_half(svh[col + 0u]));
            const float y1 = v1 * scale * __half2float(__ushort_as_half(svh[col + 1u]));
            const float y2 = v2 * scale * __half2float(__ushort_as_half(svh[col + 2u]));
            const float y3 = v3 * scale * __half2float(__ushort_as_half(svh[col + 3u]));
            shelf::bf16_t* smem = out_bf16[half] + r * kOutBlockBase + lane * 4u;
            smem[0] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y0))};
            smem[1] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y1))};
            smem[2] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y2))};
            smem[3] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y3))};
        }
        detail::lds_barrier();
        const uint32_t total = active_rows * kOutBlockBase;
        shelf::bf16_t* dst_base = static_cast<shelf::bf16_t*>(act_output) +
                                  static_cast<uint64_t>(group_base) * kRowTile * act_row_stride +
                                  n0 + cb * kOutBlockBase;
        for (uint32_t idx = tid; idx < total; idx += kGateUpThreads) {
            const uint32_t r = idx >> 7u;
            const uint32_t c = idx & 127u;
            const float g = bf16_value(out_bf16[0] + idx);
            const float u = bf16_value(out_bf16[1] + idx);
            const float y = exl3_swiglu_value(g, u, bf16_intermediate != 0u);
            dst_base[static_cast<uint64_t>(r) * act_row_stride + c] =
                shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y))};
        }
    }
}

template <uint32_t kNTiles, uint32_t RateX2, bool kPairK>
__global__ __launch_bounds__(kGateUpThreads)
void gemm_mul24_grouped_kernel_gate_up_swiglu(
    Exl3GemmArgs gate,
    Exl3GemmArgs up,
    void* act_output,
    uint32_t act_row_stride,
    uint32_t bf16_intermediate) {
    gemm_mul24_grouped_gate_up_swiglu_body<kNTiles, RateX2, kPairK>(
        gate, up, act_output, act_row_stride, bf16_intermediate);
}

template <uint32_t RateX2, bool kPairK, bool kNMajor = false>
__device__ __forceinline__ void gemm_mul24_grouped_gate_up_swiglu_splitk_body(
    Exl3GemmArgs gate,
    Exl3GemmArgs up,
    float* __restrict__ split_partial,
    uint32_t row_stride_p) {
    constexpr uint32_t kNTilesPerBlock = kOutBlockBase / 16u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t half = warp >> 3u;
    const uint32_t w = warp & 7u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t lane_high = lane >> 4u;
    const uint32_t n_blocks = gridDim.x;
    const uint32_t splits = gridDim.y;
    const uint32_t split_idx = blockIdx.y;
    const uint32_t n0 = blockIdx.x * kOutBlockBase;
    const uint32_t group_index = blockIdx.z;

    uint32_t r0 = 0u;
    uint32_t active_rows = 0u;
    uint32_t group_base = 0u;
    if (!exl3_detail::resolve_group_plan<1u>(gate, group_index, r0, active_rows, group_base))
        return;
    uint32_t u_r0 = 0u;
    uint32_t up_rows = 0u;
    uint32_t up_base = 0u;
    if (!exl3_detail::resolve_group_plan<1u>(up, group_index, u_r0, up_rows, up_base))
        return;
    if (active_rows != up_rows || group_base != up_base) return;
    if (n0 >= gate.out_features) return;

    constexpr uint32_t kXqPitch = kPairK ? kXqPitch2 : kXqPitch1;
    constexpr uint32_t kStageChunks = kPairK ? 2u : 1u;
    __shared__ __align__(16) uint8_t xbuf[2][kRowTile * kXqPitch];
    __shared__ __align__(16) float xs[2][kRowTile * kStageChunks];

    Exl3GemmArgs args = (half == 0u) ? gate : up;
    const uint16_t* suh = static_cast<const uint16_t*>(args.suh);
    const shelf::bf16_t* input = static_cast<const shelf::bf16_t*>(args.input);
    const uint32_t n_tiles_total = args.out_features / 16u;
    const uint32_t* trellis = static_cast<const uint32_t*>(args.trellis);
    const uint32_t k_chunks = args.k / 128u;
    const uint32_t k_tiles = args.k / 16u;
    const uint32_t kc_begin = (k_chunks * split_idx) / splits;
    const uint32_t kc_end = (k_chunks * (split_idx + 1u)) / splits;
    const uint32_t n_tile = blockIdx.x * kNTilesPerBlock + w;

    constexpr uint32_t kWords = 4u * RateX2;
    constexpr uint32_t kBits = 128u * RateX2;
    const uint32_t base_bit = (lane * 4u * RateX2 + RateX2 / 2u + kBits - 16u) % kBits;
    const uint32_t off = base_bit & 31u;
    const uint32_t i0 = base_bit >> 5u;
    const uint32_t i1 = (i0 + 1u) % kWords;
    const uint32_t i2 = (i0 + 2u) % kWords;

    auto stage_sp_chunks = [&]<uint32_t kNc>(uint32_t first_kc) {
        detail::lds_barrier();
        const uint32_t total_tasks = kNc * active_rows;
        for (uint32_t task = w; task < total_tasks; task += 8u) {
            const uint32_t c = task / active_rows;
            const uint32_t r = task - c * active_rows;
            const uint32_t k_base = (first_kc + c) * 128u;
            int32_t token = static_cast<int32_t>(r);
            if (args.row_token != nullptr) token = args.row_token[group_index * kRowTile + r];
            if (token < 0) {
                if (lane == 0u) xs[half][c * kRowTile + r] = 0.f;
                continue;
            }
            const uint32_t input_row =
                args.row_token != nullptr ? static_cast<uint32_t>(token) : r;
            const shelf::bf16_t* src =
                input + static_cast<uint64_t>(input_row) * args.input_row_stride +
                k_base + lane * 4u;
            float v0 = bf16_value(src + 0) * __half2float(__ushort_as_half(suh[k_base + lane * 4u + 0u]));
            float v1 = bf16_value(src + 1) * __half2float(__ushort_as_half(suh[k_base + lane * 4u + 1u]));
            float v2 = bf16_value(src + 2) * __half2float(__ushort_as_half(suh[k_base + lane * 4u + 2u]));
            float v3 = bf16_value(src + 3) * __half2float(__ushort_as_half(suh[k_base + lane * 4u + 3u]));
            exl3_detail::fwht128(v0, v1, v2, v3, lane);
            v0 *= kInvSqrt128;
            v1 *= kInvSqrt128;
            v2 *= kInvSqrt128;
            v3 *= kInvSqrt128;
            float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            peak = fmaxf(peak, __shfl_xor(peak, 16, 32));
            peak = fmaxf(peak, __shfl_xor(peak, 8, 32));
            peak = fmaxf(peak, __shfl_xor(peak, 4, 32));
            peak = fmaxf(peak, __shfl_xor(peak, 2, 32));
            peak = fmaxf(peak, __shfl_xor(peak, 1, 32));
            const float scale = peak / 127.0f;
            const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
            auto quant = [&](float v) -> uint32_t {
                const float q = fminf(fmaxf(rintf(v * inv), -128.0f), 127.0f);
                return static_cast<uint32_t>(static_cast<int32_t>(q)) & 0xFFu;
            };
            const uint32_t packed = quant(v0) | (quant(v1) << 8) | (quant(v2) << 16) | (quant(v3) << 24);
            *reinterpret_cast<uint32_t*>(xbuf[half] + r * kXqPitch + c * 128u + lane * 4u) = packed;
            if (lane == 0u) xs[half][c * kRowTile + r] = scale;
        }
        if (w == 0u && lane < kNc * kRowTile) {
            const uint32_t r = lane % kRowTile;
            if (r >= active_rows) xs[half][lane] = 0.f;
        }
        detail::lds_barrier();
    };

    if (active_rows <= 2u) {
        float acc_s[2] = {0.f, 0.f};
        auto run_sp_small = [&]<uint32_t kNc>(uint32_t first_kc) {
            stage_sp_chunks.template operator()<kNc>(first_kc);
            int32_t acci_s[2] = {0, 0};
            auto sp_flush_s = [&](uint32_t c) {
                const int32_t d0 = acci_s[0] + __shfl_xor(acci_s[0], 16, 32);
                acc_s[0] += static_cast<float>(d0) * xs[half][c * kRowTile + 0u];
                acci_s[0] = 0;
                if (active_rows > 1u) {
                    const int32_t d1 = acci_s[1] + __shfl_xor(acci_s[1], 16, 32);
                    acc_s[1] += static_cast<float>(d1) * xs[half][c * kRowTile + 1u];
                    acci_s[1] = 0;
                }
            };
            auto sp_dot = [&](uint32_t ks, int32x2_t a) {
                const int32x2_t x0 = *reinterpret_cast<const int32x2_t*>(
                    xbuf[half] + ks * 16u + lane_high * 8u);
                acci_s[0] = exl3_sdot4(a[0], x0[0], acci_s[0]);
                acci_s[0] = exl3_sdot4(a[1], x0[1], acci_s[0]);
                if (active_rows > 1u) {
                    const int32x2_t x1 = *reinterpret_cast<const int32x2_t*>(
                        xbuf[half] + kXqPitch + ks * 16u + lane_high * 8u);
                    acci_s[1] = exl3_sdot4(a[0], x1[0], acci_s[1]);
                    acci_s[1] = exl3_sdot4(a[1], x1[1], acci_s[1]);
                }
            };
            if constexpr (RateX2 == 8u) {
#pragma unroll
                for (uint32_t kh = 0u; kh < 2u * kNc; ++kh) {
                    uint32_t tw_buf[4];
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint32_t ks = kh * 4u + j;
                        const uint32_t* tile = trellis +
                            (kNMajor ? static_cast<uint64_t>(n_tile) * k_tiles + first_kc * 8u + ks
                                     : static_cast<uint64_t>(first_kc * 8u + ks) * n_tiles_total + n_tile) * 32u;
                        tw_buf[j] = tile[lane];
                    }
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const TrellisWords tw{0u, tw_buf[j], 0u};
                        sp_dot(kh * 4u + j, decode_packed_from_words<8u>(tw, lane, 0u, 8u));
                    }
                    if ((kh & 1u) == 1u) sp_flush_s(kh >> 1u);
                }
            } else if constexpr (RateX2 == 10u) {
                const uint32_t kt_stride = n_tiles_total * kWords;
#pragma unroll
                for (uint32_t kq = 0u; kq < 2u * kNc; ++kq) {
                    uint32_t rw[5];
                    const uint32_t* tile =
                        trellis + (static_cast<uint64_t>(first_kc * 8u + kq * 4u) * n_tiles_total + n_tile) * kWords;
                    exl3_detail::mul24::fast_load4_rate10(tile + lane, kt_stride, lane, false, rw);
                    sp_dot(kq * 4u + 0u, exl3_detail::mul24::fast_decode_tile_rate10<0u, true>(rw[0], rw[1], lane));
                    sp_dot(kq * 4u + 1u, exl3_detail::mul24::fast_decode_tile_rate10<1u, true>(rw[1], rw[2], lane));
                    sp_dot(kq * 4u + 2u, exl3_detail::mul24::fast_decode_tile_rate10<2u, true>(rw[2], rw[3], lane));
                    sp_dot(kq * 4u + 3u, exl3_detail::mul24::fast_decode_tile_rate10<3u, true>(rw[3], rw[4], lane));
                    if ((kq & 1u) == 1u) sp_flush_s(kq >> 1u);
                }
            } else if constexpr (RateX2 == 12u) {
                const uint32_t kt_stride = n_tiles_total * kWords;
#pragma unroll
                for (uint32_t kq = 0u; kq < 4u * kNc; ++kq) {
                    uint32_t rw[3];
                    const uint32_t* tile =
                        trellis + (static_cast<uint64_t>(first_kc * 8u + kq * 2u) * n_tiles_total + n_tile) * kWords;
                    exl3_detail::mul24::fast_load2_rate12(tile + lane, kt_stride, lane_high, false, rw);
                    sp_dot(kq * 2u + 0u, exl3_detail::mul24::fast_decode_tile_rate12<false, true>(rw[0], rw[1], lane));
                    sp_dot(kq * 2u + 1u, exl3_detail::mul24::fast_decode_tile_rate12<true, true>(rw[1], rw[2], lane));
                    if ((kq & 3u) == 3u) sp_flush_s(kq >> 2u);
                }
            } else {
#pragma unroll 2
                for (uint32_t ks = 0u; ks < 8u * kNc; ++ks) {
                    const uint32_t* tile =
                        trellis + (static_cast<uint64_t>(first_kc * 8u + ks) * n_tiles_total + n_tile) * kWords;
                    const TrellisWords tw = load_trellis_words<RateX2>(tile, lane, i0, i1, i2);
                    sp_dot(ks, decode_packed_from_words<RateX2>(tw, lane, off, RateX2));
                    if ((ks & 7u) == 7u) sp_flush_s(ks >> 3u);
                }
            }
        };
        if constexpr (kPairK) {
            uint32_t kc = kc_begin;
            for (; kc + 1u < kc_end; kc += 2u) run_sp_small.template operator()<2u>(kc);
            if (kc < kc_end) run_sp_small.template operator()<1u>(kc);
        } else {
            for (uint32_t kc = kc_begin; kc < kc_end; ++kc) run_sp_small.template operator()<1u>(kc);
        }
        if (lane_high == 0u) {
            const size_t base_slot =
                (((static_cast<size_t>(group_index) * n_blocks + blockIdx.x) * 2u + half) * splits +
                 split_idx) *
                    row_stride_p;
            split_partial[(base_slot + 0u) * kOutBlockBase + w * 16u + lane16] = acc_s[0];
            if (active_rows > 1u) {
                split_partial[(base_slot + 1u) * kOutBlockBase + w * 16u + lane16] = acc_s[1];
            }
        }
        return;
    }

    f32x8_t acc{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto run_chunks = [&]<uint32_t kNc>(uint32_t first_kc) {
        stage_sp_chunks.template operator()<kNc>(first_kc);

        int32x8_t acci{0, 0, 0, 0, 0, 0, 0, 0};
        auto sp_flush = [&](uint32_t c) {
            const float row_scale = xs[half][c * kRowTile + lane16];
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j)
                acc[j] += static_cast<float>(acci[j]) * row_scale;
            acci = int32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        };
        auto sp_step = [&](uint32_t ks, int32x2_t a) {
            const int32x2_t b = *reinterpret_cast<const int32x2_t*>(
                xbuf[half] + lane16 * kXqPitch + ks * 16u + lane_high * 8u);
            acci = exl3_wmma_iu8(a, b, acci);
        };
        if constexpr (RateX2 == 8u) {
#pragma unroll
            for (uint32_t kh = 0u; kh < 2u * kNc; ++kh) {
                uint32_t tw_buf[4];
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t ks = kh * 4u + j;
                    const uint32_t* tile = trellis +
                        (kNMajor ? static_cast<uint64_t>(n_tile) * k_tiles + first_kc * 8u + ks
                                 : static_cast<uint64_t>(first_kc * 8u + ks) * n_tiles_total + n_tile) * 32u;
                    tw_buf[j] = tile[lane];
                }
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const TrellisWords tw{0u, tw_buf[j], 0u};
                    sp_step(kh * 4u + j, decode_packed_from_words<8u>(tw, lane, 0u, 8u));
                }
                if ((kh & 1u) == 1u) sp_flush(kh >> 1u);
            }
        } else if constexpr (RateX2 == 10u) {
            const uint32_t kt_stride = n_tiles_total * kWords;
#pragma unroll
            for (uint32_t kq = 0u; kq < 2u * kNc; ++kq) {
                uint32_t rw[5];
                const uint32_t* tile =
                    trellis + (static_cast<uint64_t>(first_kc * 8u + kq * 4u) * n_tiles_total + n_tile) * kWords;
                exl3_detail::mul24::fast_load4_rate10(tile + lane, kt_stride, lane, false, rw);
                sp_step(kq * 4u + 0u, exl3_detail::mul24::fast_decode_tile_rate10<0u, true>(rw[0], rw[1], lane));
                sp_step(kq * 4u + 1u, exl3_detail::mul24::fast_decode_tile_rate10<1u, true>(rw[1], rw[2], lane));
                sp_step(kq * 4u + 2u, exl3_detail::mul24::fast_decode_tile_rate10<2u, true>(rw[2], rw[3], lane));
                sp_step(kq * 4u + 3u, exl3_detail::mul24::fast_decode_tile_rate10<3u, true>(rw[3], rw[4], lane));
                if ((kq & 1u) == 1u) sp_flush(kq >> 1u);
            }
        } else if constexpr (RateX2 == 12u) {
            const uint32_t kt_stride = n_tiles_total * kWords;
#pragma unroll
            for (uint32_t kq = 0u; kq < 4u * kNc; ++kq) {
                uint32_t rw[3];
                const uint32_t* tile =
                    trellis + (static_cast<uint64_t>(first_kc * 8u + kq * 2u) * n_tiles_total + n_tile) * kWords;
                exl3_detail::mul24::fast_load2_rate12(tile + lane, kt_stride, lane_high, false, rw);
                sp_step(kq * 2u + 0u, exl3_detail::mul24::fast_decode_tile_rate12<false, true>(rw[0], rw[1], lane));
                sp_step(kq * 2u + 1u, exl3_detail::mul24::fast_decode_tile_rate12<true, true>(rw[1], rw[2], lane));
                if ((kq & 3u) == 3u) sp_flush(kq >> 2u);
            }
        } else {
#pragma unroll 2
        for (uint32_t ks = 0u; ks < 8u * kNc; ++ks) {
            const uint32_t* tile =
                trellis + (static_cast<uint64_t>(first_kc * 8u + ks) * n_tiles_total + n_tile) * kWords;
            const TrellisWords tw = load_trellis_words<RateX2>(tile, lane, i0, i1, i2);
            sp_step(ks, decode_packed_from_words<RateX2>(tw, lane, off, RateX2));
            if ((ks & 7u) == 7u) sp_flush(ks >> 3u);
        }
        }
    };

    if constexpr (kPairK) {
        uint32_t kc = kc_begin;
        for (; kc + 1u < kc_end; kc += 2u) run_chunks.template operator()<2u>(kc);
        if (kc < kc_end) run_chunks.template operator()<1u>(kc);
    } else {
        for (uint32_t kc = kc_begin; kc < kc_end; ++kc) run_chunks.template operator()<1u>(kc);
    }

    if (lane16 < active_rows) {
        const size_t slot =
            (((static_cast<size_t>(group_index) * n_blocks + blockIdx.x) * 2u + half) * splits +
             split_idx) *
                row_stride_p +
            lane16;
        float* dst = split_partial + slot * kOutBlockBase + w * 16u + lane_high * 8u;
        *reinterpret_cast<f32x4_t*>(dst + 0u) = f32x4_t{acc[0], acc[1], acc[2], acc[3]};
        *reinterpret_cast<f32x4_t*>(dst + 4u) = f32x4_t{acc[4], acc[5], acc[6], acc[7]};
    }
}

template <uint32_t RateX2, bool kPairK>
__global__ __launch_bounds__(kGateUpThreads)
void gemm_mul24_grouped_kernel_gate_up_swiglu_splitk(
    Exl3GemmArgs gate,
    Exl3GemmArgs up,
    float* __restrict__ split_partial,
    uint32_t row_stride_p) {
    gemm_mul24_grouped_gate_up_swiglu_splitk_body<RateX2, kPairK>(
        gate, up, split_partial, row_stride_p);
}

__device__ __forceinline__ void gemm_mul24_grouped_gate_up_swiglu_reduce_body(
    Exl3GemmArgs gate,
    Exl3GemmArgs up,
    const float* __restrict__ split_partial,
    void* __restrict__ act_output,
    uint32_t act_row_stride,
    uint32_t bf16_intermediate,
    uint32_t splits,
    uint32_t row_stride_p,
    uint32_t group_index) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t half = warp >> 2u;
    const uint32_t rw = warp & 3u;
    const uint32_t lane = tid & 31u;
    const uint32_t n_blocks = gridDim.x;
    const uint32_t n0 = blockIdx.x * kOutBlockBase;

    uint32_t r0 = 0u;
    uint32_t active_rows = 0u;
    uint32_t group_base = 0u;
    if (!exl3_detail::resolve_group_plan<1u>(gate, group_index, r0, active_rows, group_base))
        return;
    uint32_t u_r0 = 0u;
    uint32_t up_rows = 0u;
    uint32_t up_base = 0u;
    if (!exl3_detail::resolve_group_plan<1u>(up, group_index, u_r0, up_rows, up_base))
        return;
    if (active_rows != up_rows || group_base != up_base) return;
    if (n0 >= gate.out_features) return;

    __shared__ __align__(16) shelf::bf16_t out_bf16[2][kRowTile * kOutBlockBase];
    const uint16_t* svh = static_cast<const uint16_t*>(half == 0u ? gate.svh : up.svh);
    const float scale = kInvSqrt128 * ::shelf::quantization::exl3::kExl3Int8GridStep;
    const size_t base_half =
        ((static_cast<size_t>(group_index) * n_blocks + blockIdx.x) * 2u + half) * splits;

    for (uint32_t r = rw; r < active_rows; r += 4u) {
        f32x4_t sum{0.f, 0.f, 0.f, 0.f};
        for (uint32_t s = 0u; s < splits; ++s) {
            const float* src =
                split_partial + ((base_half + s) * row_stride_p + r) * kOutBlockBase + lane * 4u;
            sum += *reinterpret_cast<const f32x4_t*>(src);
        }
        float v0 = sum[0];
        float v1 = sum[1];
        float v2 = sum[2];
        float v3 = sum[3];
        exl3_detail::fwht128(v0, v1, v2, v3, lane);
        const uint32_t col = n0 + lane * 4u;
        const float y0 = v0 * scale * __half2float(__ushort_as_half(svh[col + 0u]));
        const float y1 = v1 * scale * __half2float(__ushort_as_half(svh[col + 1u]));
        const float y2 = v2 * scale * __half2float(__ushort_as_half(svh[col + 2u]));
        const float y3 = v3 * scale * __half2float(__ushort_as_half(svh[col + 3u]));
        shelf::bf16_t* smem = out_bf16[half] + r * kOutBlockBase + lane * 4u;
        smem[0] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y0))};
        smem[1] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y1))};
        smem[2] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y2))};
        smem[3] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y3))};
    }
    detail::lds_barrier();

    const uint32_t total = active_rows * kOutBlockBase;
    shelf::bf16_t* dst_base = static_cast<shelf::bf16_t*>(act_output) +
                              static_cast<uint64_t>(group_base) * kRowTile * act_row_stride + n0;
    for (uint32_t idx = tid; idx < total; idx += kGateUpReduceThreads) {
        const uint32_t r = idx >> 7u;
        const uint32_t c = idx & 127u;
        const float g = bf16_value(out_bf16[0] + idx);
        const float u = bf16_value(out_bf16[1] + idx);
        const float y = exl3_swiglu_value(g, u, bf16_intermediate != 0u);
        dst_base[static_cast<uint64_t>(r) * act_row_stride + c] =
            shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y))};
    }
}

__global__ __launch_bounds__(kGateUpReduceThreads)
void gemm_mul24_grouped_gate_up_swiglu_reduce_kernel(
    Exl3GemmArgs gate,
    Exl3GemmArgs up,
    const float* __restrict__ split_partial,
    void* __restrict__ act_output,
    uint32_t act_row_stride,
    uint32_t bf16_intermediate,
    uint32_t splits,
    uint32_t row_stride_p) {
    gemm_mul24_grouped_gate_up_swiglu_reduce_body(
        gate, up, split_partial, act_output, act_row_stride, bf16_intermediate,
        splits, row_stride_p, blockIdx.y);
}

template <uint32_t kNTiles, uint32_t RateX2>
hipError_t launch_gate_up_swiglu_one(
    const Exl3GemmArgs& gate,
    const Exl3GemmArgs& up,
    void* act_output,
    uint32_t act_row_stride,
    uint32_t bf16_intermediate,
    dim3 grid,
    bool pair_k,
    hipStream_t stream) {
    if (pair_k) {
        gemm_mul24_grouped_kernel_gate_up_swiglu<kNTiles, RateX2, true>
            <<<grid, kGateUpThreads, 0, stream>>>(
                gate, up, act_output, act_row_stride, bf16_intermediate);
    } else {
        gemm_mul24_grouped_kernel_gate_up_swiglu<kNTiles, RateX2, false>
            <<<grid, kGateUpThreads, 0, stream>>>(
                gate, up, act_output, act_row_stride, bf16_intermediate);
    }
    return hipGetLastError();
}

template <uint32_t RateX2>
hipError_t launch_gate_up_swiglu_splitk_one(
    const Exl3GemmArgs& gate,
    const Exl3GemmArgs& up,
    float* split_partial,
    void* act_output,
    uint32_t act_row_stride,
    uint32_t bf16_intermediate,
    uint32_t n_blocks,
    uint32_t splits,
    uint32_t group_capacity,
    uint32_t row_stride_p,
    bool pair_k,
    hipStream_t stream) {
    const dim3 grid(n_blocks, splits, group_capacity);
    if (pair_k) {
        gemm_mul24_grouped_kernel_gate_up_swiglu_splitk<RateX2, true>
            <<<grid, kGateUpThreads, 0, stream>>>(gate, up, split_partial, row_stride_p);
    } else {
        gemm_mul24_grouped_kernel_gate_up_swiglu_splitk<RateX2, false>
            <<<grid, kGateUpThreads, 0, stream>>>(gate, up, split_partial, row_stride_p);
    }
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;
    const dim3 reduce_grid(n_blocks, group_capacity);
    gemm_mul24_grouped_gate_up_swiglu_reduce_kernel
        <<<reduce_grid, kGateUpReduceThreads, 0, stream>>>(
            gate, up, split_partial, act_output, act_row_stride, bf16_intermediate, splits,
            row_stride_p);
    return hipGetLastError();
}

uint32_t select_gate_up_splits(
    uint32_t n_blocks,
    uint32_t group_capacity,
    uint32_t k_chunks,
    uint32_t row_stride_p,
    uint64_t split_partial_bytes) {
    if (k_chunks < 8u || n_blocks == 0u || group_capacity == 0u || row_stride_p == 0u) return 1u;
    const uint64_t base_blocks = static_cast<uint64_t>(n_blocks) * group_capacity;
    uint32_t target = 1u;
    if (base_blocks <= 32ull) {
        target = (k_chunks % 5u == 0u) ? 5u : 4u;
    } else if (base_blocks <= 64ull) {
        target = (k_chunks % 4u == 0u) ? 4u : 2u;
    } else if (base_blocks <= 96ull) {
        target = 2u;
    }
    if (target <= 1u) return 1u;
    const uint64_t per_split =
        base_blocks * 2ull * row_stride_p * kOutBlockBase * sizeof(float);
    while (target > 1u && (k_chunks < target * 2u || per_split * target > split_partial_bytes)) {
        --target;
    }
    return target;
}

}

hipError_t launch_exl3_mul24_grouped_gate_up_swiglu(
    const Exl3GemmArgs& gate,
    const Exl3GemmArgs& up,
    void* act_output,
    uint32_t act_row_stride,
    uint32_t bf16_intermediate,
    uint32_t group_capacity,
    uint32_t n_tiles,
    hipStream_t stream,
    float* split_partial,
    uint64_t split_partial_bytes,
    uint32_t max_rows_per_group) {
    if (gate.trellis == nullptr || gate.suh == nullptr || gate.svh == nullptr ||
        gate.input == nullptr || up.trellis == nullptr || up.suh == nullptr ||
        up.svh == nullptr || up.input == nullptr || act_output == nullptr ||
        gate.group_expert == nullptr || gate.group_rows == nullptr ||
        gate.group_count == nullptr || up.group_expert == nullptr ||
        up.group_rows == nullptr || up.group_count == nullptr) {
        return hipErrorInvalidValue;
    }
    if (gate.out_features == 0u || gate.out_features != up.out_features ||
        gate.k == 0u || gate.k != up.k || (gate.k % 128u) != 0u ||
        gate.input_row_stride < gate.k || up.input_row_stride < up.k ||
        act_row_stride < gate.out_features || group_capacity == 0u ||
        group_capacity > 65535u || (n_tiles != 1u && n_tiles != 2u) ||
        (gate.out_features % (kOutBlockBase * n_tiles)) != 0u) {
        return hipErrorInvalidValue;
    }
    if (gate.nmajor || up.nmajor || gate.expert_rates != nullptr || up.expert_rates != nullptr ||
        gate.ka != up.ka || gate.half != up.half ||
        gate.exl3_mod4_packed != up.exl3_mod4_packed ||
        (gate.exl3_mod4_packed != 0u && n_tiles != 1u)) {
        return hipErrorNotSupported;
    }
    const uint32_t rate_x2 = 2u * gate.ka + gate.half;
    if (rate_x2 != 6u && rate_x2 != 8u && rate_x2 != 10u && rate_x2 != 12u) return hipErrorNotSupported;
    const uint32_t k_chunks = gate.k / 128u;
    if (n_tiles == 1u && split_partial != nullptr && split_partial_bytes != 0u &&
        (reinterpret_cast<uintptr_t>(split_partial) & 15u) == 0u && max_rows_per_group != 0u) {
        const uint32_t n_blocks = gate.out_features / kOutBlockBase;
        const uint32_t row_stride_p = max_rows_per_group < kRowTile ? max_rows_per_group : kRowTile;
        const uint32_t splits =
            select_gate_up_splits(n_blocks, group_capacity, k_chunks, row_stride_p, split_partial_bytes);
        if (splits > 1u) {
            const bool pair_k = (k_chunks / splits) >= 2u;
            switch (rate_x2) {
                case 8u:
                    return launch_gate_up_swiglu_splitk_one<8u>(
                        gate, up, split_partial, act_output, act_row_stride, bf16_intermediate,
                        n_blocks, splits, group_capacity, row_stride_p, pair_k, stream);
                case 10u:
                    return launch_gate_up_swiglu_splitk_one<10u>(
                        gate, up, split_partial, act_output, act_row_stride, bf16_intermediate,
                        n_blocks, splits, group_capacity, row_stride_p, pair_k, stream);
                case 12u:
                    return launch_gate_up_swiglu_splitk_one<12u>(
                        gate, up, split_partial, act_output, act_row_stride, bf16_intermediate,
                        n_blocks, splits, group_capacity, row_stride_p, pair_k, stream);
                default:
                    return launch_gate_up_swiglu_splitk_one<6u>(
                        gate, up, split_partial, act_output, act_row_stride, bf16_intermediate,
                        n_blocks, splits, group_capacity, row_stride_p, pair_k, stream);
            }
        }
    }
    const dim3 grid(gate.out_features / (kOutBlockBase * n_tiles), 1u, group_capacity);
    const bool pair_k = k_chunks >= 8u;
    if (n_tiles == 2u) {
        switch (rate_x2) {
            case 8u:
                return launch_gate_up_swiglu_one<2u, 8u>(gate, up, act_output, act_row_stride, bf16_intermediate, grid, pair_k, stream);
            case 10u:
                return launch_gate_up_swiglu_one<2u, 10u>(gate, up, act_output, act_row_stride, bf16_intermediate, grid, pair_k, stream);
            case 12u:
                return launch_gate_up_swiglu_one<2u, 12u>(gate, up, act_output, act_row_stride, bf16_intermediate, grid, pair_k, stream);
            default:
                return launch_gate_up_swiglu_one<2u, 6u>(gate, up, act_output, act_row_stride, bf16_intermediate, grid, pair_k, stream);
        }
    }
    switch (rate_x2) {
        case 8u:
            return launch_gate_up_swiglu_one<1u, 8u>(gate, up, act_output, act_row_stride, bf16_intermediate, grid, pair_k, stream);
        case 10u:
            return launch_gate_up_swiglu_one<1u, 10u>(gate, up, act_output, act_row_stride, bf16_intermediate, grid, pair_k, stream);
        case 12u:
            return launch_gate_up_swiglu_one<1u, 12u>(gate, up, act_output, act_row_stride, bf16_intermediate, grid, pair_k, stream);
        default:
            return launch_gate_up_swiglu_one<1u, 6u>(gate, up, act_output, act_row_stride, bf16_intermediate, grid, pair_k, stream);
    }
}

#if defined(SHELF_GPU_MCU_HSACO)
extern "C" __global__ __launch_bounds__(kGateUpThreads)
void shelf_gpu_mcu_exl3_grouped_gate_up_swiglu_r8_nt1(
    const ::shelf::runtime::gpu_mcu::McuExl3GateUpSwigluArgs* args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    gemm_mul24_grouped_gate_up_swiglu_body<1u, 8u, true, false>(
        args->gate, args->up, args->act_output, args->act_row_stride,
        args->bf16_intermediate);
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(kGateUpThreads)
void shelf_gpu_mcu_exl3_grouped_gate_up_swiglu_r8_nt1_nmajor(
    const ::shelf::runtime::gpu_mcu::McuExl3GateUpSwigluArgs* args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    gemm_mul24_grouped_gate_up_swiglu_body<1u, 8u, true, true>(
        args->gate, args->up, args->act_output, args->act_row_stride,
        args->bf16_intermediate);
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(kGateUpThreads)
void shelf_gpu_mcu_exl3_grouped_gate_up_swiglu_r8_nt2(
    const ::shelf::runtime::gpu_mcu::McuExl3GateUpSwigluArgs* args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    gemm_mul24_grouped_gate_up_swiglu_body<2u, 8u, true>(
        args->gate, args->up, args->act_output, args->act_row_stride,
        args->bf16_intermediate);
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(kGateUpThreads)
void shelf_gpu_mcu_exl3_grouped_gate_up_swiglu_splitk_r8(
    const ::shelf::runtime::gpu_mcu::McuExl3GateUpSwigluArgs* args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    gemm_mul24_grouped_gate_up_swiglu_splitk_body<8u, true, false>(
        args->gate, args->up, args->split_partial, args->row_stride_p);
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(kGateUpThreads)
void shelf_gpu_mcu_exl3_grouped_gate_up_swiglu_splitk_r8_nmajor(
    const ::shelf::runtime::gpu_mcu::McuExl3GateUpSwigluArgs* args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    gemm_mul24_grouped_gate_up_swiglu_splitk_body<8u, true, true>(
        args->gate, args->up, args->split_partial, args->row_stride_p);
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(kGateUpReduceThreads)
void shelf_gpu_mcu_exl3_grouped_gate_up_swiglu_reduce(
    const ::shelf::runtime::gpu_mcu::McuExl3GateUpSwigluArgs* args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    gemm_mul24_grouped_gate_up_swiglu_reduce_body(
        args->gate, args->up, args->split_partial, args->act_output,
        args->act_row_stride, args->bf16_intermediate, args->splits,
        args->row_stride_p, blockIdx.z);
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(kThreads)
void shelf_gpu_mcu_exl3_grouped_down_r8_nt1(const Exl3GemmArgs* args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    gemm_mul24_grouped_body<1u, 1u, 8u, false, false>(*args);
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(kThreads)
void shelf_gpu_mcu_exl3_grouped_down_r8_nt1_nmajor(const Exl3GemmArgs* args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    gemm_mul24_grouped_body<1u, 1u, 8u, false, true>(*args);
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(kThreads)
void shelf_gpu_mcu_exl3_grouped_linear_r8_nt1_pk_nmajor(const Exl3GemmArgs* args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    gemm_mul24_grouped_body<1u, 1u, 8u, true, true>(*args);
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(kThreads)
void shelf_gpu_mcu_exl3_grouped_down_r8_nt2(const Exl3GemmArgs* args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    gemm_mul24_grouped_body<1u, 2u, 8u, false, false>(*args);
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_exl3_b1_rotate_pair(
    const ::shelf::runtime::gpu_mcu::McuExl3B1RotatePairArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t chunks = a->k >> 7u;
    const uint16_t* suh = blockIdx.x == 0u ? a->suh0 : a->suh1;
    uint8_t* codes = reinterpret_cast<uint8_t*>(blockIdx.x == 0u ? a->codes0 : a->codes1);
    float* scales = blockIdx.x == 0u ? a->scales0 : a->scales1;
    if (suh != nullptr && codes != nullptr && scales != nullptr) {
        for (uint32_t c = warp; c < chunks; c += 8u) {
            const uint32_t off = c * 128u + lane * 4u;
            const uint32x2_t xp = *reinterpret_cast<const uint32x2_t*>(a->input + off);
            const uint32x2_t sp = *reinterpret_cast<const uint32x2_t*>(suh + off);
            const float v0 = __uint_as_float((xp[0] & 0xFFFFu) << 16u) *
                             __half2float(__ushort_as_half(static_cast<uint16_t>(sp[0] & 0xFFFFu)));
            const float v1 = __uint_as_float(xp[0] & 0xFFFF0000u) *
                             __half2float(__ushort_as_half(static_cast<uint16_t>(sp[0] >> 16u)));
            const float v2 = __uint_as_float((xp[1] & 0xFFFFu) << 16u) *
                             __half2float(__ushort_as_half(static_cast<uint16_t>(sp[1] & 0xFFFFu)));
            const float v3 = __uint_as_float(xp[1] & 0xFFFF0000u) *
                             __half2float(__ushort_as_half(static_cast<uint16_t>(sp[1] >> 16u)));
            exl3_rotate_quantize_128(v0, v1, v2, v3, lane, codes + off, scales + c);
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_exl3_b1_gdn_norm_gate_rotate(
    const ::shelf::runtime::gpu_mcu::McuExl3B1NormGateRotateArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = blockIdx.x * 8u + warp;
    if (g < a->num_heads) {
        const uint32_t col = g * 128u + lane * 4u;
        const float4 xv = *reinterpret_cast<const float4*>(a->rec_out + col);
        float sum = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            sum += __shfl_xor(sum, off);
        }
        const float inv = rsqrtf(sum * (1.0f / 128.0f) + a->eps);
        const uint2 wt = *reinterpret_cast<const uint2*>(a->norm_weight + lane * 4u);
        const uint2 gt = *reinterpret_cast<const uint2*>(a->z + col);
        const uint32x2_t sp = *reinterpret_cast<const uint32x2_t*>(a->suh + col);
        auto b2f = [](uint32_t b) -> float { return __uint_as_float((b & 0xFFFFu) << 16u); };
        auto f2b = [](float v) -> uint32_t {
            return static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(v)));
        };
        auto fn = [&](float xval, uint32_t wb, uint32_t gb, uint16_t su) -> float {
            const float rounded = b2f(f2b(xval * inv));
            const float norm = rounded * b2f(wb);
            const float z = b2f(gb);
            const float gval = 1.0f / (1.0f + __expf(-z));
            const float prod = b2f(f2b(norm * gval));
            return prod * __half2float(__ushort_as_half(su));
        };
        const float v0 = fn(xv.x, wt.x & 0xFFFFu, gt.x & 0xFFFFu, static_cast<uint16_t>(sp[0] & 0xFFFFu));
        const float v1 = fn(xv.y, wt.x >> 16u, gt.x >> 16u, static_cast<uint16_t>(sp[0] >> 16u));
        const float v2 = fn(xv.z, wt.y & 0xFFFFu, gt.y & 0xFFFFu, static_cast<uint16_t>(sp[1] & 0xFFFFu));
        const float v3 = fn(xv.w, wt.y >> 16u, gt.y >> 16u, static_cast<uint16_t>(sp[1] >> 16u));
        exl3_rotate_quantize_128(v0, v1, v2, v3, lane,
                                 reinterpret_cast<uint8_t*>(a->codes) + col,
                                 a->scales + g);
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

template <bool kSplitK, uint32_t kWarps = 8u, uint32_t kRateX2 = 8u>
__device__ __forceinline__ void exl3_b1_r8_nmajor_core(
    const uint32_t* __restrict__ trellis,
    const uint16_t* __restrict__ svh,
    const int8_t* __restrict__ codes,
    const float* __restrict__ scales,
    float* __restrict__ yprime,
    ::shelf::bf16_t* __restrict__ output,
    uint32_t n,
    uint32_t k,
    uint32_t local_bx) {
    constexpr uint32_t kOutBlock = kWarps * 16u;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t lane_high = lane >> 4u;
    const uint32_t n0 = local_bx * kOutBlock;
    if (n0 >= n) return;
    const uint32_t n_tile = local_bx * kWarps + warp;
    const uint32_t k_chunks = k >> 7u;
    const uint32_t k_tiles = k >> 4u;
    const uint32_t splits = kSplitK ? gridDim.y : 1u;
    const uint32_t split_idx = kSplitK ? blockIdx.y : 0u;
    const uint32_t kc_begin = (k_chunks * split_idx) / splits;
    const uint32_t kc_end = (k_chunks * (split_idx + 1u)) / splits;

    constexpr uint32_t kWords = (kRateX2 == 12u) ? 48u : 32u;
    const uint32_t* tile_base = trellis + static_cast<uint64_t>(n_tile) * k_tiles * kWords;
    float acc = 0.f;
    for (uint32_t kc = kc_begin; kc < kc_end; ++kc) {
        int32_t acci = 0;
        const uint32_t* tile_kc = tile_base + static_cast<uint64_t>(kc) * (8u * kWords);
        const int8_t* x_kc = codes + kc * 128u + lane_high * 8u;
        if constexpr (kRateX2 == 12u) {
#pragma unroll
            for (uint32_t kq = 0u; kq < 4u; ++kq) {
                uint32_t w[3];
                exl3_detail::mul24::fast_load2_rate12(
                    tile_kc + static_cast<uint64_t>(kq * 2u) * 48u + lane, 48u, lane_high, true, w);
                const int32x2_t w0 =
                    exl3_detail::mul24::fast_decode_tile_rate12<false, true>(w[0], w[1], lane);
                const int32x2_t x0 = *reinterpret_cast<const int32x2_t*>(x_kc + (kq * 2u + 0u) * 16u);
                acci = exl3_sdot4(w0[0], x0[0], acci);
                acci = exl3_sdot4(w0[1], x0[1], acci);
                const int32x2_t w1 =
                    exl3_detail::mul24::fast_decode_tile_rate12<true, true>(w[1], w[2], lane);
                const int32x2_t x1 = *reinterpret_cast<const int32x2_t*>(x_kc + (kq * 2u + 1u) * 16u);
                acci = exl3_sdot4(w1[0], x1[0], acci);
                acci = exl3_sdot4(w1[1], x1[1], acci);
            }
        } else {
#pragma unroll
            for (uint32_t kh = 0u; kh < 4u; ++kh) {
                const uint32_t tw0 = tile_kc[(kh * 2u + 0u) * 32u + lane];
                const uint32_t tw1 = tile_kc[(kh * 2u + 1u) * 32u + lane];
                const int32x2_t w0 = decode_packed_from_words<8u>(TrellisWords{0u, tw0, 0u}, lane, 0u, 8u);
                const int32x2_t x0 = *reinterpret_cast<const int32x2_t*>(x_kc + (kh * 2u + 0u) * 16u);
                acci = exl3_sdot4(w0[0], x0[0], acci);
                acci = exl3_sdot4(w0[1], x0[1], acci);
                const int32x2_t w1 = decode_packed_from_words<8u>(TrellisWords{0u, tw1, 0u}, lane, 0u, 8u);
                const int32x2_t x1 = *reinterpret_cast<const int32x2_t*>(x_kc + (kh * 2u + 1u) * 16u);
                acci = exl3_sdot4(w1[0], x1[0], acci);
                acci = exl3_sdot4(w1[1], x1[1], acci);
            }
        }
        const int32_t d = acci + __shfl_xor(acci, 16, 32);
        acc += static_cast<float>(d) * scales[kc];
    }

    if constexpr (kSplitK) {
        if (lane_high == 0u) {
            yprime[static_cast<size_t>(split_idx) * n + n0 + warp * 16u + lane16] = acc;
        }
    } else {
        __shared__ __align__(16) float smem[128];
        if (lane_high == 0u) {
            smem[warp * 16u + lane16] = acc;
        }
        __syncthreads();
        if (warp == 0u) {
            float v0 = smem[lane * 4u + 0u];
            float v1 = smem[lane * 4u + 1u];
            float v2 = smem[lane * 4u + 2u];
            float v3 = smem[lane * 4u + 3u];
            exl3_detail::fwht128(v0, v1, v2, v3, lane);
            const float sc = kInvSqrt128 * ::shelf::quantization::exl3::kExl3Int8GridStep;
            const uint32_t col = n0 + lane * 4u;
            const uint32x2_t sv = *reinterpret_cast<const uint32x2_t*>(svh + col);
            const float y0 = v0 * sc * __half2float(__ushort_as_half(static_cast<uint16_t>(sv[0] & 0xFFFFu)));
            const float y1 = v1 * sc * __half2float(__ushort_as_half(static_cast<uint16_t>(sv[0] >> 16u)));
            const float y2 = v2 * sc * __half2float(__ushort_as_half(static_cast<uint16_t>(sv[1] & 0xFFFFu)));
            const float y3 = v3 * sc * __half2float(__ushort_as_half(static_cast<uint16_t>(sv[1] >> 16u)));
            const uint32_t b0 = __bfloat16_as_ushort(__float2bfloat16(y0));
            const uint32_t b1 = __bfloat16_as_ushort(__float2bfloat16(y1));
            const uint32_t b2 = __bfloat16_as_ushort(__float2bfloat16(y2));
            const uint32_t b3 = __bfloat16_as_ushort(__float2bfloat16(y3));
            *reinterpret_cast<uint32x2_t*>(output + col) =
                uint32x2_t{b0 | (b1 << 16u), b2 | (b3 << 16u)};
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_exl3_b1_r8_nmajor_s1(
    const ::shelf::runtime::gpu_mcu::McuExl3B1LinearArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    exl3_b1_r8_nmajor_core<false, 8u>(
        a->trellis, a->svh, a->codes, a->scales, a->yprime, a->output,
        a->n, a->k, blockIdx.x);
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(10, 12)))
void shelf_gpu_mcu_exl3_b1_r8_nmajor_pair_s1(
    const ::shelf::runtime::gpu_mcu::McuExl3B1LinearPairArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    if (blockIdx.x < a->blocks0) {
        exl3_b1_r8_nmajor_core<false, 8u>(
            a->trellis0, a->svh0, a->codes0, a->scales0, nullptr, a->output0,
            a->n0, a->k, blockIdx.x);
    } else {
        exl3_b1_r8_nmajor_core<false, 8u>(
            a->trellis1, a->svh1, a->codes1, a->scales1, nullptr, a->output1,
            a->n1, a->k, blockIdx.x - a->blocks0);
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(10, 12)))
void shelf_gpu_mcu_exl3_b1_r8_nmajor_splitk(
    const ::shelf::runtime::gpu_mcu::McuExl3B1LinearArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    if (a->rate_x2 == 12u) {
        exl3_b1_r8_nmajor_core<true, 4u, 12u>(
            a->trellis, a->svh, a->codes, a->scales, a->yprime, a->output,
            a->n, a->k, blockIdx.x);
    } else {
        exl3_b1_r8_nmajor_core<true, 4u, 8u>(
            a->trellis, a->svh, a->codes, a->scales, a->yprime, a->output,
            a->n, a->k, blockIdx.x);
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

template <bool kNMajor>
__device__ __forceinline__ void exl3_b1_down512_r8_body(Exl3GemmArgs args) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t lane_high = lane >> 4u;
    const uint32_t n0 = blockIdx.x * 128u;
    const uint32_t group_index = blockIdx.z;
    uint32_t r0 = 0u;
    uint32_t active_rows = 0u;
    uint32_t group_base = 0u;
    if (!exl3_detail::resolve_group_plan<1u>(args, group_index, r0, active_rows, group_base))
        return;
    if (n0 >= args.out_features || args.k != 512u) return;

    __shared__ __align__(16) uint8_t xbuf[512];
    __shared__ __align__(16) float xs[4];
    __shared__ __align__(16) float smem[128];

    const uint16_t* suh = static_cast<const uint16_t*>(args.suh);
    const uint16_t* svh = static_cast<const uint16_t*>(args.svh);
    const shelf::bf16_t* input = static_cast<const shelf::bf16_t*>(args.input);
    if (warp < 4u) {
        const uint32_t off = warp * 128u + lane * 4u;
        const uint32x2_t xp = *reinterpret_cast<const uint32x2_t*>(input + off);
        const uint32x2_t sp = *reinterpret_cast<const uint32x2_t*>(suh + off);
        const float v0 = __uint_as_float((xp[0] & 0xFFFFu) << 16u) *
                         __half2float(__ushort_as_half(static_cast<uint16_t>(sp[0] & 0xFFFFu)));
        const float v1 = __uint_as_float(xp[0] & 0xFFFF0000u) *
                         __half2float(__ushort_as_half(static_cast<uint16_t>(sp[0] >> 16u)));
        const float v2 = __uint_as_float((xp[1] & 0xFFFFu) << 16u) *
                         __half2float(__ushort_as_half(static_cast<uint16_t>(sp[1] & 0xFFFFu)));
        const float v3 = __uint_as_float(xp[1] & 0xFFFF0000u) *
                         __half2float(__ushort_as_half(static_cast<uint16_t>(sp[1] >> 16u)));
        exl3_rotate_quantize_128(v0, v1, v2, v3, lane, xbuf + off, xs + warp);
    }
    __syncthreads();

    const uint32_t n_tiles_total = args.out_features >> 4u;
    const uint32_t n_tile = blockIdx.x * 8u + warp;
    const uint32_t* trellis = static_cast<const uint32_t*>(args.trellis);
    float acc = 0.f;
#pragma unroll
    for (uint32_t kc = 0u; kc < 4u; ++kc) {
        int32_t acci = 0;
        const uint8_t* x_kc = xbuf + kc * 128u + lane_high * 8u;
#pragma unroll
        for (uint32_t kh = 0u; kh < 4u; ++kh) {
            const uint32_t ks0 = kc * 8u + kh * 2u;
            const uint32_t ks1 = ks0 + 1u;
            const uint32_t* t0 = trellis +
                (kNMajor ? (static_cast<uint64_t>(n_tile) * 32u + ks0)
                         : (static_cast<uint64_t>(ks0) * n_tiles_total + n_tile)) * 32u;
            const uint32_t* t1 = trellis +
                (kNMajor ? (static_cast<uint64_t>(n_tile) * 32u + ks1)
                         : (static_cast<uint64_t>(ks1) * n_tiles_total + n_tile)) * 32u;
            const uint32_t tw0 = t0[lane];
            const uint32_t tw1 = t1[lane];
            const int32x2_t w0 = decode_packed_from_words<8u>(TrellisWords{0u, tw0, 0u}, lane, 0u, 8u);
            const int32x2_t x0 = *reinterpret_cast<const int32x2_t*>(x_kc + (kh * 2u + 0u) * 16u);
            acci = exl3_sdot4(w0[0], x0[0], acci);
            acci = exl3_sdot4(w0[1], x0[1], acci);
            const int32x2_t w1 = decode_packed_from_words<8u>(TrellisWords{0u, tw1, 0u}, lane, 0u, 8u);
            const int32x2_t x1 = *reinterpret_cast<const int32x2_t*>(x_kc + (kh * 2u + 1u) * 16u);
            acci = exl3_sdot4(w1[0], x1[0], acci);
            acci = exl3_sdot4(w1[1], x1[1], acci);
        }
        const int32_t d = acci + __shfl_xor(acci, 16, 32);
        acc += static_cast<float>(d) * xs[kc];
    }

    if (lane_high == 0u) {
        smem[warp * 16u + lane16] = acc;
    }
    __syncthreads();
    if (warp == 0u) {
        float v0 = smem[lane * 4u + 0u];
        float v1 = smem[lane * 4u + 1u];
        float v2 = smem[lane * 4u + 2u];
        float v3 = smem[lane * 4u + 3u];
        exl3_detail::fwht128(v0, v1, v2, v3, lane);
        const float sc = kInvSqrt128 * ::shelf::quantization::exl3::kExl3Int8GridStep;
        const uint32_t col = n0 + lane * 4u;
        const uint32x2_t sv = *reinterpret_cast<const uint32x2_t*>(svh + col);
        const float y0 = v0 * sc * __half2float(__ushort_as_half(static_cast<uint16_t>(sv[0] & 0xFFFFu)));
        const float y1 = v1 * sc * __half2float(__ushort_as_half(static_cast<uint16_t>(sv[0] >> 16u)));
        const float y2 = v2 * sc * __half2float(__ushort_as_half(static_cast<uint16_t>(sv[1] & 0xFFFFu)));
        const float y3 = v3 * sc * __half2float(__ushort_as_half(static_cast<uint16_t>(sv[1] >> 16u)));
        const uint32_t b0 = __bfloat16_as_ushort(__float2bfloat16(y0));
        const uint32_t b1 = __bfloat16_as_ushort(__float2bfloat16(y1));
        const uint32_t b2 = __bfloat16_as_ushort(__float2bfloat16(y2));
        const uint32_t b3 = __bfloat16_as_ushort(__float2bfloat16(y3));
        *reinterpret_cast<uint32x2_t*>(static_cast<shelf::bf16_t*>(args.output) + col) =
            uint32x2_t{b0 | (b1 << 16u), b2 | (b3 << 16u)};
    }
}

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(10, 12)))
void shelf_gpu_mcu_exl3_b1_routed_down_r8(const Exl3GemmArgs* args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    exl3_b1_down512_r8_body<false>(*args);
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(10, 12)))
void shelf_gpu_mcu_exl3_b1_shared_down_r8(const Exl3GemmArgs* args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    exl3_b1_down512_r8_body<true>(*args);
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(32)
void shelf_gpu_mcu_exl3_b1_r8_reduce_bf16(
    const ::shelf::runtime::gpu_mcu::McuExl3B1LinearArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col = blockIdx.x * 128u + lane * 4u;
    if (col < a->n) {
        float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
        for (uint32_t s = 0u; s < a->splits; ++s) {
            const float4 p = *reinterpret_cast<const float4*>(
                a->yprime + static_cast<size_t>(s) * a->n + col);
            v0 += p.x;
            v1 += p.y;
            v2 += p.z;
            v3 += p.w;
        }
        exl3_detail::fwht128(v0, v1, v2, v3, lane);
        const float sc = kInvSqrt128 * ::shelf::quantization::exl3::kExl3Int8GridStep;
        const uint32x2_t sv = *reinterpret_cast<const uint32x2_t*>(a->svh + col);
        const float y0 = v0 * sc * __half2float(__ushort_as_half(static_cast<uint16_t>(sv[0] & 0xFFFFu)));
        const float y1 = v1 * sc * __half2float(__ushort_as_half(static_cast<uint16_t>(sv[0] >> 16u)));
        const float y2 = v2 * sc * __half2float(__ushort_as_half(static_cast<uint16_t>(sv[1] & 0xFFFFu)));
        const float y3 = v3 * sc * __half2float(__ushort_as_half(static_cast<uint16_t>(sv[1] >> 16u)));
        const uint32_t b0 = __bfloat16_as_ushort(__float2bfloat16(y0));
        const uint32_t b1 = __bfloat16_as_ushort(__float2bfloat16(y1));
        const uint32_t b2 = __bfloat16_as_ushort(__float2bfloat16(y2));
        const uint32_t b3 = __bfloat16_as_ushort(__float2bfloat16(y3));
        *reinterpret_cast<uint32x2_t*>(a->output + col) =
            uint32x2_t{b0 | (b1 << 16u), b2 | (b3 << 16u)};
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_exl3_b1_rotate_quad(
    const ::shelf::runtime::gpu_mcu::McuExl3B1RotateQuadArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    const uint32_t which = blockIdx.x;
    if (which < 4u && a->suh[which] != nullptr) {
        const uint32_t warp = threadIdx.x >> 5u;
        const uint32_t lane = threadIdx.x & 31u;
        const uint16_t* suh = a->suh[which];
        uint8_t* codes = reinterpret_cast<uint8_t*>(a->codes[which]);
        float* scales = a->scales[which];
        const uint32_t chunks = a->k >> 7u;
        for (uint32_t c = warp; c < chunks; c += 8u) {
            const uint32_t off = c * 128u + lane * 4u;
            const uint32x2_t xp = *reinterpret_cast<const uint32x2_t*>(a->input + off);
            const uint32x2_t sp = *reinterpret_cast<const uint32x2_t*>(suh + off);
            const float v0 = __uint_as_float((xp[0] & 0xFFFFu) << 16u) *
                             __half2float(__ushort_as_half(static_cast<uint16_t>(sp[0] & 0xFFFFu)));
            const float v1 = __uint_as_float(xp[0] & 0xFFFF0000u) *
                             __half2float(__ushort_as_half(static_cast<uint16_t>(sp[0] >> 16u)));
            const float v2 = __uint_as_float((xp[1] & 0xFFFFu) << 16u) *
                             __half2float(__ushort_as_half(static_cast<uint16_t>(sp[1] & 0xFFFFu)));
            const float v3 = __uint_as_float(xp[1] & 0xFFFF0000u) *
                             __half2float(__ushort_as_half(static_cast<uint16_t>(sp[1] >> 16u)));
            exl3_rotate_quantize_128(v0, v1, v2, v3, lane, codes + off, scales + c);
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(10, 12)))
void shelf_gpu_mcu_exl3_b1_r8_nmajor_quad_s1(
    const ::shelf::runtime::gpu_mcu::McuExl3B1LinearQuadArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    const uint32_t bx = blockIdx.x;
    uint32_t w = 3u;
    uint32_t base = a->block_end[2];
    if (bx < a->block_end[0]) {
        w = 0u;
        base = 0u;
    } else if (bx < a->block_end[1]) {
        w = 1u;
        base = a->block_end[0];
    } else if (bx < a->block_end[2]) {
        w = 2u;
        base = a->block_end[1];
    }
    if (bx < a->block_end[3] && a->trellis[w] != nullptr) {
        if (a->rate_x2[w] == 12u) {
            exl3_b1_r8_nmajor_core<false, 8u, 12u>(
                a->trellis[w], a->svh[w], a->codes[w], a->scales[w], nullptr,
                a->output[w], a->n[w], a->k, bx - base);
        } else {
            exl3_b1_r8_nmajor_core<false, 8u, 8u>(
                a->trellis[w], a->svh[w], a->codes[w], a->scales[w], nullptr,
                a->output[w], a->n[w], a->k, bx - base);
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_qsa_reduce_gate_rotate_b1(
    const ::shelf::runtime::gpu_mcu::McuExl3B1ReduceGateRotateArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    constexpr uint32_t kQPerKv = 8u;
    constexpr uint32_t kD = 256u;
    constexpr uint32_t kPartialStride = kQPerKv * (2u + kD);
    const uint32_t q_head = blockIdx.x;
    const uint32_t d = threadIdx.x;
    __shared__ float smem[kD];
    if (q_head < a->q_heads) {
        const uint32_t kv_head = q_head / kQPerKv;
        const uint32_t local = q_head % kQPerKv;
        const uint32_t splits = a->splits;
        const float* base =
            a->partials + static_cast<size_t>(kv_head) * splits * kPartialStride;
        float m = -INFINITY;
        for (uint32_t s = 0u; s < splits; ++s) {
            m = fmaxf(m, base[static_cast<size_t>(s) * kPartialStride + local]);
        }
        float l = 0.0f;
        float value = 0.0f;
        if (m != -INFINITY) {
            for (uint32_t s = 0u; s < splits; ++s) {
                const size_t offset = static_cast<size_t>(s) * kPartialStride;
                const float w = __expf(base[offset + local] - m);
                l += w * base[offset + kQPerKv + local];
                value += w * base[offset + 2u * kQPerKv + local * kD + d];
            }
        }
        const float attn_val = l > 0.0f ? (value / l) : 0.0f;
        const float g = bf16_value(a->gate + q_head * kD + d);
        const float sig = __bfloat162float(__float2bfloat16(1.0f / (1.0f + __expf(-g))));
        smem[d] = __bfloat162float(__float2bfloat16(attn_val * sig));
    }
    __syncthreads();
    const uint32_t warp = d >> 5u;
    const uint32_t lane = d & 31u;
    if (q_head < a->q_heads && warp < 2u) {
        const uint32_t c = q_head * 2u + warp;
        const uint32_t off = c * 128u + lane * 4u;
        const uint32_t soff = warp * 128u + lane * 4u;
        const uint32x2_t sp = *reinterpret_cast<const uint32x2_t*>(a->suh + off);
        const float v0 = smem[soff + 0u] *
                         __half2float(__ushort_as_half(static_cast<uint16_t>(sp[0] & 0xFFFFu)));
        const float v1 = smem[soff + 1u] *
                         __half2float(__ushort_as_half(static_cast<uint16_t>(sp[0] >> 16u)));
        const float v2 = smem[soff + 2u] *
                         __half2float(__ushort_as_half(static_cast<uint16_t>(sp[1] & 0xFFFFu)));
        const float v3 = smem[soff + 3u] *
                         __half2float(__ushort_as_half(static_cast<uint16_t>(sp[1] >> 16u)));
        exl3_rotate_quantize_128(
            v0, v1, v2, v3, lane,
            reinterpret_cast<uint8_t*>(a->codes) + off,
            a->scales + c);
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}
#endif

}  // namespace shelf::kernel
