#include <shelf/kernels/arch/ple/ple_gather.h>
#if defined(SHELF_GPU_MCU_HSACO)
#include <shelf/components/gpu_mcu/infrastructure/mcu_chain.h>
#include <shelf/components/gpu_mcu/workers/moe_exl3_abi.h>
#endif

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::kernel {
namespace {

constexpr uint32_t kBlockThreads = 256u;

__device__ __forceinline__ uint16_t f32_to_bf16_rne_dev(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return 0x7FC0u;
        return static_cast<uint16_t>(u >> 16);
    }
    const uint32_t rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
    u += rounding_bias;
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float f16_bits_to_f32_dev(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint16_t load_u16_unaligned(const uint8_t* p) {
    uint16_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ uint32_t load_u32_unaligned(const uint8_t* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ uint4 load_u32x4_unaligned(const uint8_t* p) {
    uint4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ uint32_t extract_u6_dev(const uint8_t* cp, uint32_t j) {
    const uint64_t pos = static_cast<uint64_t>(j) * 6u;
    const uint64_t byte_idx = pos >> 3u;
    const uint32_t bit_off = pos & 7u;
    uint32_t v = static_cast<uint32_t>(cp[byte_idx]) >> bit_off;
    if (bit_off > 2u) {
        v |= static_cast<uint32_t>(cp[byte_idx + 1u]) << (8u - bit_off);
    }
    return v & 63u;
}

__device__ __forceinline__ float e4m3_decode_f32_dev(uint8_t x) {
    if (x == 0x7Fu || x == 0xFFu) return __uint_as_float(0x7FC00000u);
    const uint32_t sign = (static_cast<uint32_t>(x) >> 7u) & 1u;
    const uint32_t e = (static_cast<uint32_t>(x) >> 3u) & 0xFu;
    const uint32_t m = static_cast<uint32_t>(x) & 7u;
    float mag;
    if (e == 0u) {
        mag = static_cast<float>(m) * (1.0f / 512.0f);
    } else {
        mag = __uint_as_float(((e + 120u) << 23u) | (m << 20u));
    }
    return sign != 0u ? -mag : mag;
}

__device__ __forceinline__ uint4 unpack_8_nibbles_bf16(
    uint32_t pack, float s, const float* __restrict__ codebook) {
    const uint16_t b0 = f32_to_bf16_rne_dev(s * codebook[(pack >> 0u) & 15u]);
    const uint16_t b1 = f32_to_bf16_rne_dev(s * codebook[(pack >> 4u) & 15u]);
    const uint16_t b2 = f32_to_bf16_rne_dev(s * codebook[(pack >> 8u) & 15u]);
    const uint16_t b3 = f32_to_bf16_rne_dev(s * codebook[(pack >> 12u) & 15u]);
    const uint16_t b4 = f32_to_bf16_rne_dev(s * codebook[(pack >> 16u) & 15u]);
    const uint16_t b5 = f32_to_bf16_rne_dev(s * codebook[(pack >> 20u) & 15u]);
    const uint16_t b6 = f32_to_bf16_rne_dev(s * codebook[(pack >> 24u) & 15u]);
    const uint16_t b7 = f32_to_bf16_rne_dev(s * codebook[(pack >> 28u) & 15u]);
    return make_uint4(
        static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16u),
        static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16u),
        static_cast<uint32_t>(b4) | (static_cast<uint32_t>(b5) << 16u),
        static_cast<uint32_t>(b6) | (static_cast<uint32_t>(b7) << 16u));
}

__global__ __launch_bounds__(kBlockThreads) void ple_gather_ngram4_vec16_kernel(
    const PleGatherNgramHead* __restrict__ heads,
    const uint64_t* __restrict__ row_ids,
    bf16_t* __restrict__ output,
    uint32_t total_pairs,
    uint32_t head_count,
    uint32_t row_width,
    uint32_t output_row_stride) {
    const uint32_t pair_idx = blockIdx.x * (kBlockThreads >> 2u) + (threadIdx.x >> 2u);
    const uint32_t sub = threadIdx.x & 3u;
    if (pair_idx >= total_pairs) return;

    const uint32_t tok = pair_idx / head_count;
    const uint32_t h = pair_idx - tok * head_count;
    const uint64_t r = row_ids[pair_idx];
    const PleGatherNgramHead& hd = heads[h];
    const uint32_t chunks16 = row_width >> 5u;

    uint16_t* dst_base =
        reinterpret_cast<uint16_t*>(
            output + static_cast<uint64_t>(tok) * output_row_stride +
            static_cast<uint64_t>(h) * row_width);

    const bool has_interleaved = hd.interleaved_stride != 0u;
    if (r >= hd.rows || hd.codes == nullptr || (!has_interleaved && hd.scales == nullptr)) {
        const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
        for (uint32_t c = sub; c < chunks16; c += 4u) {
            uint4* d4 = reinterpret_cast<uint4*>(dst_base + c * 32u);
            d4[0] = zero;
            d4[1] = zero;
            d4[2] = zero;
            d4[3] = zero;
        }
        return;
    }

    const uint8_t* row_codes =
        hd.codes + r * (has_interleaved ? hd.interleaved_stride : hd.row_bytes);
    const uint8_t* row_scale =
        has_interleaved ? (row_codes + hd.row_bytes) : (hd.scales + r * 2u);

    uint16_t scale_bits = 0u;
    if (sub == 0u) {
        scale_bits = load_u16_unaligned(row_scale);
    }
    uint4 chunk0 = make_uint4(0u, 0u, 0u, 0u);
    if (sub < chunks16) {
        chunk0 = load_u32x4_unaligned(row_codes + sub * 16u);
    }

    const int base_lane = static_cast<int>(threadIdx.x & 28u);
    scale_bits = static_cast<uint16_t>(__shfl(static_cast<int>(scale_bits), base_lane, 32));
    const float s = f16_bits_to_f32_dev(scale_bits);

    if (s == 0.0f) {
        const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
        for (uint32_t c = sub; c < chunks16; c += 4u) {
            uint4* d4 = reinterpret_cast<uint4*>(dst_base + c * 32u);
            d4[0] = zero;
            d4[1] = zero;
            d4[2] = zero;
            d4[3] = zero;
        }
        return;
    }

    if (sub < chunks16) {
        uint4* d4 = reinterpret_cast<uint4*>(dst_base + sub * 32u);
        d4[0] = unpack_8_nibbles_bf16(chunk0.x, s, hd.codebook);
        d4[1] = unpack_8_nibbles_bf16(chunk0.y, s, hd.codebook);
        d4[2] = unpack_8_nibbles_bf16(chunk0.z, s, hd.codebook);
        d4[3] = unpack_8_nibbles_bf16(chunk0.w, s, hd.codebook);
    }
    for (uint32_t c = sub + 4u; c < chunks16; c += 4u) {
        const uint4 chunk = load_u32x4_unaligned(row_codes + c * 16u);
        uint4* d4 = reinterpret_cast<uint4*>(dst_base + c * 32u);
        d4[0] = unpack_8_nibbles_bf16(chunk.x, s, hd.codebook);
        d4[1] = unpack_8_nibbles_bf16(chunk.y, s, hd.codebook);
        d4[2] = unpack_8_nibbles_bf16(chunk.z, s, hd.codebook);
        d4[3] = unpack_8_nibbles_bf16(chunk.w, s, hd.codebook);
    }
}

__global__ __launch_bounds__(kBlockThreads) void ple_gather_ngram_general_kernel(
    const PleGatherNgramHead* __restrict__ heads,
    const uint64_t* __restrict__ row_ids,
    bf16_t* __restrict__ output,
    uint32_t total_pairs,
    uint32_t head_count,
    uint32_t row_width,
    uint32_t output_row_stride) {
    const uint32_t pair_idx = blockIdx.x * (kBlockThreads >> 4u) + (threadIdx.x >> 4u);
    const uint32_t sub = threadIdx.x & 15u;
    if (pair_idx >= total_pairs) return;

    const uint32_t tok = pair_idx / head_count;
    const uint32_t h = pair_idx - tok * head_count;
    const uint64_t r = row_ids[pair_idx];
    const PleGatherNgramHead& hd = heads[h];

    bf16_t* dst =
        output + static_cast<uint64_t>(tok) * output_row_stride +
        static_cast<uint64_t>(h) * row_width;

    const bool has_interleaved = hd.interleaved_stride != 0u;
    if (r >= hd.rows || hd.codes == nullptr || (!has_interleaved && hd.scales == nullptr)) {
        for (uint32_t j = sub; j < row_width; j += 16u) {
            dst[j] = bf16_t{0u};
        }
        return;
    }

    const uint32_t scale_bytes =
        hd.scale_bytes != 0u ? hd.scale_bytes
                             : ple_gather_ngram_scale_bytes(row_width, hd.bits);
    const uint8_t* cp =
        hd.codes + r * (has_interleaved ? hd.interleaved_stride : hd.row_bytes);
    const uint8_t* sp =
        has_interleaved ? (cp + hd.row_bytes) : (hd.scales + r * scale_bytes);
    const int base_lane = static_cast<int>(threadIdx.x & 16u);

    if (hd.bits == 6u) {
        constexpr float kInv31 = 1.0f / 31.0f;
        const uint32_t num_groups = 1u + ((row_width - 1u) >> 5u);
        for (uint32_t g = 0u; g < num_groups; ++g) {
            uint16_t scale_bits = 0u;
            if (sub == 0u) {
                scale_bits = load_u16_unaligned(sp + static_cast<uint64_t>(g) * 2u);
            }
            scale_bits = static_cast<uint16_t>(__shfl(static_cast<int>(scale_bits), base_lane, 32));
            const float s = f16_bits_to_f32_dev(scale_bits);
            const uint32_t j0 = (g << 5u) + sub;
            const uint32_t j1 = j0 + 16u;
            if (s == 0.0f) {
                if (j0 < row_width) dst[j0] = bf16_t{0u};
                if (j1 < row_width) dst[j1] = bf16_t{0u};
            } else {
                const float step = s * kInv31;
                if (j0 < row_width) {
                    const int32_t q0 = static_cast<int32_t>(extract_u6_dev(cp, j0)) - 31;
                    dst[j0] = bf16_t{f32_to_bf16_rne_dev(step * static_cast<float>(q0))};
                }
                if (j1 < row_width) {
                    const int32_t q1 = static_cast<int32_t>(extract_u6_dev(cp, j1)) - 31;
                    dst[j1] = bf16_t{f32_to_bf16_rne_dev(step * static_cast<float>(q1))};
                }
            }
        }
        return;
    }

    uint16_t scale_bits = 0u;
    if (sub == 0u) {
        scale_bits = load_u16_unaligned(sp);
    }
    scale_bits = static_cast<uint16_t>(__shfl(static_cast<int>(scale_bits), base_lane, 32));
    const float s = f16_bits_to_f32_dev(scale_bits);

    if (s == 0.0f) {
        for (uint32_t j = sub; j < row_width; j += 16u) {
            dst[j] = bf16_t{0u};
        }
        return;
    }

    if (hd.bits == 4u) {
        for (uint32_t j = sub; j < row_width; j += 16u) {
            const uint32_t idx = (static_cast<uint32_t>(cp[j >> 1u]) >> ((j & 1u) * 4u)) & 15u;
            dst[j] = bf16_t{f32_to_bf16_rne_dev(s * hd.codebook[idx])};
        }
    } else if (hd.bits == 5u) {
        for (uint32_t j = sub; j < row_width; j += 16u) {
            const uint64_t pos = static_cast<uint64_t>(j) * 5u;
            const uint64_t byte_idx = pos >> 3u;
            const uint32_t bit_off = pos & 7u;
            uint32_t idx = static_cast<uint32_t>(cp[byte_idx]) >> bit_off;
            if (bit_off > 3u) {
                idx |= static_cast<uint32_t>(cp[byte_idx + 1u]) << (8u - bit_off);
            }
            idx &= 31u;
            dst[j] = bf16_t{f32_to_bf16_rne_dev(s * hd.codebook[idx])};
        }
    } else if (hd.bits == 8u) {
        constexpr float kInv127 = 1.0f / 127.0f;
        const float step = s * kInv127;
        if ((row_width & 3u) == 0u && (reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
            const uint32_t quads = row_width >> 2u;
            uint2* dst2 = reinterpret_cast<uint2*>(dst);
            for (uint32_t q = sub; q < quads; q += 16u) {
                const uint32_t packed = load_u32_unaligned(cp + static_cast<uint64_t>(q) * 4u);
                const uint16_t b0 = f32_to_bf16_rne_dev(
                    step * static_cast<float>(static_cast<int8_t>(packed & 0xFFu)));
                const uint16_t b1 = f32_to_bf16_rne_dev(
                    step * static_cast<float>(static_cast<int8_t>((packed >> 8u) & 0xFFu)));
                const uint16_t b2 = f32_to_bf16_rne_dev(
                    step * static_cast<float>(static_cast<int8_t>((packed >> 16u) & 0xFFu)));
                const uint16_t b3 = f32_to_bf16_rne_dev(
                    step * static_cast<float>(static_cast<int8_t>((packed >> 24u) & 0xFFu)));
                dst2[q] = make_uint2(
                    static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16u),
                    static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16u));
            }
        } else {
            for (uint32_t j = sub; j < row_width; j += 16u) {
                dst[j] = bf16_t{f32_to_bf16_rne_dev(
                    step * static_cast<float>(static_cast<int8_t>(cp[j])))};
            }
        }
    } else {
        for (uint32_t j = sub; j < row_width; j += 16u) {
            dst[j] = bf16_t{0u};
        }
    }
}

__global__ __launch_bounds__(kBlockThreads) void ple_gather_fp8_kernel(
    const uint8_t* __restrict__ table,
    const uint16_t* __restrict__ head_bias_f16,
    float fp8_scale,
    uint64_t total_rows,
    const uint64_t* __restrict__ row_ids,
    bf16_t* __restrict__ output,
    uint32_t total_pairs,
    uint32_t head_count,
    uint32_t row_width,
    uint32_t output_row_stride) {
    const uint32_t pair_idx = blockIdx.x * (kBlockThreads >> 4u) + (threadIdx.x >> 4u);
    const uint32_t sub = threadIdx.x & 15u;
    if (pair_idx >= total_pairs) return;

    const uint32_t tok = pair_idx / head_count;
    const uint32_t h = pair_idx - tok * head_count;
    const uint64_t r = row_ids[pair_idx];

    bf16_t* dst =
        output + static_cast<uint64_t>(tok) * output_row_stride +
        static_cast<uint64_t>(h) * row_width;

    if (r >= total_rows || table == nullptr) {
        for (uint32_t j = sub; j < row_width; j += 16u) {
            dst[j] = bf16_t{0u};
        }
        return;
    }

    const uint8_t* src = table + r * row_width;
    const uint16_t* bias =
        head_bias_f16 != nullptr
            ? head_bias_f16 + static_cast<uint64_t>(h) * row_width
            : nullptr;

    if (bias == nullptr && (row_width & 3u) == 0u &&
        (reinterpret_cast<uintptr_t>(src) & 3u) == 0u &&
        (reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
        const uint32_t quads = row_width >> 2u;
        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(src);
        uint2* dst2 = reinterpret_cast<uint2*>(dst);
        for (uint32_t q = sub; q < quads; q += 16u) {
            const uint32_t packed = src32[q];
            const uint16_t b0 = f32_to_bf16_rne_dev(
                e4m3_decode_f32_dev(static_cast<uint8_t>(packed & 0xFFu)) * fp8_scale);
            const uint16_t b1 = f32_to_bf16_rne_dev(
                e4m3_decode_f32_dev(static_cast<uint8_t>((packed >> 8u) & 0xFFu)) * fp8_scale);
            const uint16_t b2 = f32_to_bf16_rne_dev(
                e4m3_decode_f32_dev(static_cast<uint8_t>((packed >> 16u) & 0xFFu)) * fp8_scale);
            const uint16_t b3 = f32_to_bf16_rne_dev(
                e4m3_decode_f32_dev(static_cast<uint8_t>((packed >> 24u) & 0xFFu)) * fp8_scale);
            dst2[q] = make_uint2(
                static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16u),
                static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16u));
        }
        return;
    }

    for (uint32_t j = sub; j < row_width; j += 16u) {
        float val = e4m3_decode_f32_dev(src[j]) * fp8_scale;
        if (bias != nullptr) {
            val += f16_bits_to_f32_dev(bias[j]);
        }
        dst[j] = bf16_t{f32_to_bf16_rne_dev(val)};
    }
}

}

hipError_t launch_ple_gather(const PleGatherArgs& args, hipStream_t stream) {
    if (args.row_ids == nullptr || args.output == nullptr) {
        return hipErrorInvalidValue;
    }
    if (args.num_tokens == 0u || args.head_count == 0u || args.row_width == 0u) {
        return hipErrorInvalidValue;
    }
    const uint64_t expected_width =
        static_cast<uint64_t>(args.head_count) * args.row_width;
    const uint32_t output_stride =
        args.output_row_stride != 0u ? args.output_row_stride
                                     : static_cast<uint32_t>(expected_width);
    if (output_stride < expected_width) {
        return hipErrorInvalidValue;
    }
    const uint64_t total_pairs_u64 =
        static_cast<uint64_t>(args.num_tokens) * args.head_count;
    if (total_pairs_u64 == 0u || total_pairs_u64 > 0xFFFFFFFFull) {
        return hipErrorInvalidValue;
    }
    const uint32_t total_pairs = static_cast<uint32_t>(total_pairs_u64);

    if (args.format == PleGatherFormat::Ngram) {
        if (args.ngram_heads == nullptr) return hipErrorInvalidValue;
        const bool vec16_ok =
            args.all_heads_4bit != 0u &&
            (args.row_width & 31u) == 0u &&
            (output_stride & 7u) == 0u &&
            (reinterpret_cast<uintptr_t>(args.output) & 15u) == 0u;
        if (vec16_ok) {
            const uint32_t pairs_per_block = kBlockThreads / 4u;
            const uint32_t blocks = 1u + (total_pairs - 1u) / pairs_per_block;
            ple_gather_ngram4_vec16_kernel<<<blocks, kBlockThreads, 0, stream>>>(
                args.ngram_heads, args.row_ids, args.output, total_pairs,
                args.head_count, args.row_width, output_stride);
            return hipGetLastError();
        }
        const uint32_t pairs_per_block = kBlockThreads / 16u;
        const uint32_t blocks = 1u + (total_pairs - 1u) / pairs_per_block;
        ple_gather_ngram_general_kernel<<<blocks, kBlockThreads, 0, stream>>>(
            args.ngram_heads, args.row_ids, args.output, total_pairs,
            args.head_count, args.row_width, output_stride);
        return hipGetLastError();
    }

    if (args.format == PleGatherFormat::Fp8E4M3) {
        if (args.fp8_table == nullptr || args.fp8_total_rows == 0u) {
            return hipErrorInvalidValue;
        }
        const uint32_t pairs_per_block = kBlockThreads / 16u;
        const uint32_t blocks = 1u + (total_pairs - 1u) / pairs_per_block;
        ple_gather_fp8_kernel<<<blocks, kBlockThreads, 0, stream>>>(
            args.fp8_table, args.fp8_head_bias_f16, args.fp8_scale,
            args.fp8_total_rows, args.row_ids, args.output, total_pairs,
            args.head_count, args.row_width, output_stride);
        return hipGetLastError();
    }

    return hipErrorInvalidValue;
}

namespace {

__global__ void __launch_bounds__(64) ple_fill_row_ids_device_kernel(
    PleDeviceHashParams params,
    const PleDeviceReqSlice* __restrict__ slices,
    const int32_t* __restrict__ token_ids,
    uint64_t* __restrict__ out_row_ids) {
    const uint32_t req_idx = blockIdx.x;
    const PleDeviceReqSlice& slice = slices[req_idx];
    const uint32_t head_count = params.head_count;
    const uint32_t total_out = slice.num_tokens * head_count;
    const uint32_t tail = slice.tail_count;

    auto hist_at = [&](uint32_t idx) -> int32_t {
        return idx < tail ? slice.tail[idx] : token_ids[slice.token_begin + (idx - tail)];
    };

    for (uint32_t flat = threadIdx.x; flat < total_out; flat += 64u) {
        const uint32_t local_pos = flat / head_count;
        const uint32_t head = flat - local_pos * head_count;
        const uint32_t ngram = 2u + (head / params.heads_per_ngram);
        const uint32_t position = tail + local_pos;
        uint64_t mixed = 0u;
        for (uint32_t shift = 0u; shift < ngram; ++shift) {
            int32_t token = params.eos_token_id;
            if (position >= shift) {
                bool in_segment = true;
                for (uint32_t i = position - shift; i < position; ++i) {
                    if (hist_at(i) == params.eos_token_id) {
                        in_segment = false;
                        break;
                    }
                }
                if (in_segment) token = hist_at(position - shift);
            }
            const uint64_t weighted =
                static_cast<uint64_t>(static_cast<int64_t>(token)) *
                static_cast<uint64_t>(params.layer_multipliers[shift]);
            if (shift == 0u) mixed = weighted;
            else mixed ^= weighted;
        }
        const int64_t size = params.head_vocab_sizes[head];
        int64_t remainder = static_cast<int64_t>(mixed) % size;
        if (remainder < 0) remainder += size;
        const uint64_t row_id = params.local_for_ngram != 0u
            ? static_cast<uint64_t>(remainder)
            : (static_cast<uint64_t>(params.head_offsets[head]) +
               static_cast<uint64_t>(remainder));
        out_row_ids[static_cast<size_t>(slice.row_offset + local_pos) * head_count + head] = row_id;
    }
}

}

hipError_t launch_ple_fill_row_ids_device(
    const PleDeviceHashParams& params,
    const PleDeviceReqSlice* slices_device,
    uint32_t request_count,
    const int32_t* token_ids_device,
    uint64_t* out_row_ids_device,
    hipStream_t stream) {
    if (request_count == 0u) return hipSuccess;
    if (!slices_device || !token_ids_device || !out_row_ids_device ||
        params.ngram_size < 2u || params.ngram_size > kPleDeviceMaxNgram ||
        params.heads_per_ngram == 0u || params.head_count == 0u ||
        params.head_count > kPleDeviceMaxHeads ||
        static_cast<uint64_t>(params.ngram_size - 1u) * params.heads_per_ngram != params.head_count) {
        return hipErrorInvalidValue;
    }
    for (uint32_t h = 0u; h < params.head_count; ++h) {
        if (params.head_vocab_sizes[h] <= 0) return hipErrorInvalidValue;
    }
    ple_fill_row_ids_device_kernel<<<request_count, 64, 0, stream>>>(
        params, slices_device, token_ids_device, out_row_ids_device);
    return hipGetLastError();
}

#if defined(SHELF_GPU_MCU_HSACO)
extern "C" __global__ __launch_bounds__(kBlockThreads)
void shelf_gpu_mcu_ple_gather_ngram4(const ::shelf::runtime::gpu_mcu::McuPleGatherArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    const uint32_t total_pairs = a->num_tokens * a->head_count;
    const uint32_t pair_idx = blockIdx.x * (kBlockThreads >> 2u) + (threadIdx.x >> 2u);
    const uint32_t sub = threadIdx.x & 3u;
    if (pair_idx < total_pairs && a->ngram_heads != nullptr && a->verify_tokens != nullptr &&
        a->output != nullptr && a->heads_per_ngram > 0u) {
        const uint32_t tok = pair_idx / a->head_count;
        const uint32_t h = pair_idx - tok * a->head_count;
        const uint32_t ngram = 2u + h / a->heads_per_ngram;
        const uint32_t tail = a->prefix_tail_len < (a->ngram_size - 1u)
            ? a->prefix_tail_len : (a->ngram_size - 1u);
        const uint32_t pos = tail + tok;
        auto hist_at = [&](uint32_t idx) -> int32_t {
            return idx < tail ? a->prefix_tail[a->prefix_tail_len - tail + idx]
                              : a->verify_tokens[idx - tail];
        };
        uint64_t mixed = 0u;
        for (uint32_t shift = 0u; shift < ngram; ++shift) {
            int32_t tval = a->eos_token_id;
            if (pos >= shift) {
                bool in_seg = true;
                for (uint32_t i = pos - shift; i < pos; ++i) {
                    if (hist_at(i) == a->eos_token_id) {
                        in_seg = false;
                        break;
                    }
                }
                if (in_seg) tval = hist_at(pos - shift);
            }
            const uint64_t weighted =
                static_cast<uint64_t>(static_cast<int64_t>(tval)) *
                static_cast<uint64_t>(a->layer_multipliers[shift]);
            if (shift == 0u) mixed = weighted;
            else mixed ^= weighted;
        }
        const int64_t sz = a->head_vocab_sizes[h];
        int64_t rem = sz > 0 ? (static_cast<int64_t>(mixed) % sz) : 0;
        if (rem < 0) rem += sz;
        const uint64_t r = static_cast<uint64_t>(rem);
        const PleGatherNgramHead& hd = a->ngram_heads[h];
        const uint32_t chunks16 = a->row_width >> 5u;
        uint16_t* dst_base = reinterpret_cast<uint16_t*>(
            a->output + static_cast<uint64_t>(tok) * a->output_row_stride +
            static_cast<uint64_t>(h) * a->row_width);
        const bool has_interleaved = hd.interleaved_stride != 0u;
        if (r >= hd.rows || hd.codes == nullptr || (!has_interleaved && hd.scales == nullptr)) {
            const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
            for (uint32_t c = sub; c < chunks16; c += 4u) {
                uint4* d4 = reinterpret_cast<uint4*>(dst_base + c * 32u);
                d4[0] = zero; d4[1] = zero; d4[2] = zero; d4[3] = zero;
            }
        } else {
            const uint8_t* row_codes =
                hd.codes + r * (has_interleaved ? hd.interleaved_stride : hd.row_bytes);
            const uint8_t* row_scale =
                has_interleaved ? (row_codes + hd.row_bytes) : (hd.scales + r * 2u);
            uint16_t scale_bits = 0u;
            if (sub == 0u) scale_bits = load_u16_unaligned(row_scale);
            uint4 chunk0 = make_uint4(0u, 0u, 0u, 0u);
            if (sub < chunks16) chunk0 = load_u32x4_unaligned(row_codes + sub * 16u);
            const int base_lane = static_cast<int>(threadIdx.x & 28u);
            scale_bits = static_cast<uint16_t>(__shfl(static_cast<int>(scale_bits), base_lane, 32));
            const float s = f16_bits_to_f32_dev(scale_bits);
            if (s == 0.0f) {
                const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
                for (uint32_t c = sub; c < chunks16; c += 4u) {
                    uint4* d4 = reinterpret_cast<uint4*>(dst_base + c * 32u);
                    d4[0] = zero; d4[1] = zero; d4[2] = zero; d4[3] = zero;
                }
            } else {
                if (sub < chunks16) {
                    uint4* d4 = reinterpret_cast<uint4*>(dst_base + sub * 32u);
                    d4[0] = unpack_8_nibbles_bf16(chunk0.x, s, hd.codebook);
                    d4[1] = unpack_8_nibbles_bf16(chunk0.y, s, hd.codebook);
                    d4[2] = unpack_8_nibbles_bf16(chunk0.z, s, hd.codebook);
                    d4[3] = unpack_8_nibbles_bf16(chunk0.w, s, hd.codebook);
                }
                for (uint32_t c = sub + 4u; c < chunks16; c += 4u) {
                    const uint4 chunk = load_u32x4_unaligned(row_codes + c * 16u);
                    uint4* d4 = reinterpret_cast<uint4*>(dst_base + c * 32u);
                    d4[0] = unpack_8_nibbles_bf16(chunk.x, s, hd.codebook);
                    d4[1] = unpack_8_nibbles_bf16(chunk.y, s, hd.codebook);
                    d4[2] = unpack_8_nibbles_bf16(chunk.z, s, hd.codebook);
                    d4[3] = unpack_8_nibbles_bf16(chunk.w, s, hd.codebook);
                }
            }
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}
#endif

}
