#include <shelf/kernels/optimized/attention/paged_verify.h>
#include <shelf/kernels/fused/detail/rotg4_common.h>
#include <shelf/kernels/optimized/detail/lds_barrier_device.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <cfloat>

namespace shelf::kernel {
namespace {

using Fragment = short __attribute__((ext_vector_type(8)));
using Acc = float __attribute__((ext_vector_type(8)));
using HalfFragment = _Float16 __attribute__((ext_vector_type(8)));

template <bool half_precision> __device__ __forceinline__ Acc multiply(Fragment a, Fragment b, Acc c) {
    if constexpr (half_precision)
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(HalfFragment, a),
                                                                __builtin_bit_cast(HalfFragment, b), c);
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ short half_bits(float value) {
    return __builtin_bit_cast(short, static_cast<_Float16>(value));
}

__device__ __forceinline__ short pack(float value) {
    return __bfloat16_as_short(__float2bfloat16(value));
}

__device__ __forceinline__ Fragment fragment(const short* data, unsigned half) {
    Fragment result;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i)
        result[i] = data[half * 4 + (i & 3) + (i >> 2) * 8];
    return result;
}

__global__ void rotate_queries(PagedAttentionCommonArgs a, short* rotated) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned job = blockIdx.x * 4 + threadIdx.x / 32;
    if (job >= a.q_heads * a.rows)
        return;
    const unsigned head = job % a.q_heads;
    const unsigned row = job / a.q_heads;
    const bf16_t* src = a.q + size_t(row) * a.q_row_stride + head * 256 + lane * 8;
    short* dst = rotated + size_t(job) * 256 + lane * 8;
    float x[8];
#pragma unroll
    for (unsigned e = 0; e < 8; ++e)
        x[e] = __uint_as_float(unsigned(src[e].data) << 16) *
               detail::rotg4::sign_of(lane * 8 + e, detail::rotg4::kSaltKQ);
    detail::rotg4::wht32_warp(x, lane);
#pragma unroll
    for (unsigned e = 0; e < 8; ++e)
        dst[e] = half_bits(x[e]);
}

template <KVCacheDType dtype, unsigned waves, unsigned kKBits, bool tiered>
__global__ __launch_bounds__(waves * 32) void verify_pages(PagedAttentionCommonArgs a, PagedVerifyCache cache,
                                                           float* partials, unsigned splits) {
    constexpr bool use_fp16 = (dtype == KVCacheDType::ROTG4);
    __shared__ short keys[16][264];
    __shared__ short values[256][20];
    __shared__ float key_scale[16], value_scale[16];
    const unsigned tid = threadIdx.x, lane = tid & 31, wave = tid / 32;
    const unsigned col = lane & 15, half = lane / 16;
    const unsigned head = blockIdx.y;
    const unsigned kv_head = a.kv_heads == 1u ? 0u : (a.kv_heads == 2u ? (head >> 1u) : head);
    const unsigned rows = a.rows;
    const unsigned qid = wave * 16 + col;
    const unsigned row = min(qid / 6, rows - 1);
    const unsigned qhead = head * 6 + qid % 6;
    const unsigned slot = a.row_sequence_slots[0];
    const unsigned last = a.row_positions[rows - 1];
    const unsigned visible = a.row_positions[row];
    const unsigned pages = last / 16 + 1;
    const bool valid = slot < a.max_sequences && pages <= a.block_table_stride;
    const unsigned* table = a.block_tables + size_t(valid ? slot : 0u) * a.block_table_stride;
    const unsigned step = (pages + splits - 1) / splits;
    const unsigned begin = blockIdx.x * step, end = valid ? min(pages, begin + step) : 0u;
    const short* query = reinterpret_cast<const short*>(a.q) + size_t(row) * a.q_row_stride + qhead * 256;
    if constexpr (dtype == KVCacheDType::ROTG4)
        query = reinterpret_cast<const short*>(partials +
                                               size_t(rows) * a.q_heads * splits * kPagedVerifyPartialFloats) +
                (size_t(row) * a.q_heads + qhead) * 256;
    Fragment q[16];
    Acc output[16];
#pragma unroll
    for (unsigned i = 0; i < 16; ++i) {
        q[i] = fragment(query + i * 16, half);
        output[i] = Acc{};
    }
    float maximum = -FLT_MAX, sum = 0;
    for (unsigned pg = begin; pg < end; ++pg) {
        const unsigned phys = table[pg];
        if (phys >= a.num_pages)
            continue;
        const bool host = tiered && phys >= cache.vram_pages;
        const unsigned stride = tiered ? (host ? cache.host_pages : cache.vram_pages) : a.num_pages;
        const unsigned local_page = host ? phys - cache.vram_pages : phys;
        const size_t page_index = size_t(a.layer) * stride + local_page;
        detail::lds_barrier();
        for (unsigned item = tid; item < 16 * 32; item += waves * 32) {
            const unsigned token = item / 32, dim = (item & 31) * 8;
            const unsigned source_token = min(token, last - pg * 16);
            const size_t vec = (page_index * 16 + source_token) * a.kv_heads + kv_head;
            if constexpr (dtype == KVCacheDType::ROTG4) {
                const unsigned pos = pg * 16u + source_token;
                const unsigned sid =
                    (cache.format.sink_tokens > 0u && pos < cache.format.sink_tokens &&
                     cache.page_sink_ids != nullptr && cache.sink_slots > 0u &&
                     source_token < cache.sink_slot_tokens)
                        ? cache.page_sink_ids[phys]
                        : 0xFFFFFFFFu;
                if (sid < cache.sink_slots && cache.k_sink != nullptr && cache.v_sink != nullptr) {
                    const size_t soff =
                        ((size_t(a.layer) * cache.sink_slots + sid) * cache.sink_slot_tokens + source_token) *
                            (size_t(a.kv_heads) * 256u) +
                        size_t(kv_head) * 256u + dim;
                    __builtin_memcpy(keys[token] + dim, cache.k_sink + soff, 16);
                    short v[8];
                    __builtin_memcpy(v, cache.v_sink + soff, 16);
#pragma unroll
                    for (unsigned e = 0; e < 8; ++e)
                        values[dim + e][token] = v[e];
                    if (dim == 0u) {
                        key_scale[token] = 1.0f;
                        value_scale[token] = 1.0f;
                    }
                } else {
                    {
                        constexpr unsigned kKBytes = (kKBits == 5u) ? 168u : 136u;
                        const auto* ks = (host ? cache.k_host : static_cast<const uint8_t*>(cache.k)) + vec * kKBytes;
                        const unsigned g = dim >> 5u;
                        const uint64_t khdr = detail::rotg4::load_rotg4_hdr(ks, kKBytes);
                        const uint32_t kmode = detail::rotg4::unpack_rotg4_mode(khdr);
                        const __half krg = detail::rotg4::make_rg_scale_f16(
                            detail::rotg4::unpack_rotg4_rg(khdr, g), kmode);
                        const uint32_t kw4 = reinterpret_cast<const uint32_t*>(ks)[dim >> 3u];
                        short k[8];
                        if constexpr (kKBits == 5u) {
                            const uint32_t msb_w = reinterpret_cast<const uint32_t*>(ks + 128u)[g];
                            const uint32_t msb8 = (msb_w >> (dim & 31u)) & 0xFFu;
#pragma unroll
                            for (unsigned e = 0; e < 8; ++e) {
                                const uint32_t c5 = ((kw4 >> (e * 4u)) & 0xFu) | (((msb8 >> e) & 1u) << 4u);
                                k[e] = static_cast<short>(__half_as_ushort(__hmul(
                                    __ushort_as_half(detail::rotg4::kG5F16[c5]), krg)));
                            }
                        } else {
                            const uint16_t* lut_k =
                                (kmode != 0u) ? detail::rotg4::kM4OddF16 : detail::rotg4::kG4F16;
#pragma unroll
                            for (unsigned e = 0; e < 8; ++e) {
                                k[e] = static_cast<short>(__half_as_ushort(__hmul(
                                    __ushort_as_half(lut_k[(kw4 >> (e * 4u)) & 0xFu]), krg)));
                            }
                        }
                        __builtin_memcpy(keys[token] + dim, k, 16);
                        if (dim == 0u)
                            key_scale[token] = detail::rotg4::unpack_rotg4_eff_svec(khdr);
                    }
                    {
                        constexpr unsigned kVBytes = 136u;
                        const auto* vs = (host ? cache.v_host : static_cast<const uint8_t*>(cache.v)) + vec * kVBytes;
                        const unsigned g = dim >> 5u;
                        const uint64_t vhdr = detail::rotg4::load_rotg4_hdr(vs, kVBytes);
                        const uint32_t vmode = detail::rotg4::unpack_rotg4_mode(vhdr);
                        const __half vrg = detail::rotg4::make_rg_scale_f16(
                            detail::rotg4::unpack_rotg4_rg(vhdr, g), vmode);
                        const uint32_t vw4 = reinterpret_cast<const uint32_t*>(vs)[dim >> 3u];
                        const uint16_t* lut_v =
                            (vmode != 0u) ? detail::rotg4::kM4OddF16 : detail::rotg4::kG4F16;
#pragma unroll
                        for (unsigned e = 0; e < 8; ++e) {
                            values[dim + e][token] = static_cast<short>(__half_as_ushort(__hmul(
                                __ushort_as_half(lut_v[(vw4 >> (e * 4u)) & 0xFu]), vrg)));
                        }
                        if (dim == 0u)
                            value_scale[token] = detail::rotg4::unpack_rotg4_eff_svec(vhdr);
                    }
                }
            } else {
                short k[8], v[8];
                if constexpr (dtype == KVCacheDType::FP8_E4M3) {
                    uint2 raw_k =
                        *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(cache.k) + vec * 256 + dim);
                    uint2 raw_v =
                        *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(cache.v) + vec * 256 + dim);
#pragma unroll
                    for (unsigned i = 0; i < 4; ++i) {
                        const auto kp = __builtin_amdgcn_cvt_pk_f32_fp8(
                            int((i < 2 ? raw_k.x : raw_k.y) >> ((i % 2) * 16)), false);
                        const auto vp = __builtin_amdgcn_cvt_pk_f32_fp8(
                            int((i < 2 ? raw_v.x : raw_v.y) >> ((i % 2) * 16)), false);
                        k[i * 2] = pack(kp[0]);
                        k[i * 2 + 1] = pack(kp[1]);
                        v[i * 2] = pack(vp[0]);
                        v[i * 2 + 1] = pack(vp[1]);
                    }
                    if (dim == 0) {
                        key_scale[token] = cache.k_scale[vec];
                        value_scale[token] = cache.v_scale[vec];
                    }
                } else {
                    __builtin_memcpy(k, static_cast<const short*>(cache.k) + vec * 256 + dim, 16);
                    __builtin_memcpy(v, static_cast<const short*>(cache.v) + vec * 256 + dim, 16);
                }
                __builtin_memcpy(keys[token] + dim, k, 16);
#pragma unroll
                for (unsigned e = 0; e < 8; ++e)
                    values[dim + e][token] = v[e];
            }
        }
        detail::lds_barrier();
        Acc scores{};
#pragma unroll
        for (unsigned i = 0; i < 16; ++i)
            scores = multiply<use_fp16>(fragment(keys[col] + i * 16, half), q[i], scores);
        float next = maximum;
#pragma unroll
        for (unsigned e = 0; e < 8; ++e) {
            const unsigned t = half * 8 + e;
            scores[e] *= a.scale;
            if constexpr (use_fp16 || dtype == KVCacheDType::FP8_E4M3)
                scores[e] *= key_scale[t];
            if (pg * 16 + t > visible)
                scores[e] = -FLT_MAX;
            next = fmaxf(next, scores[e]);
        }
        next = fmaxf(next, __shfl_xor(next, 16));
        const float alpha = __expf(maximum - next);
        maximum = next;
        float subtotal = 0;
        short hi[8], lo[8];
#pragma unroll
        for (unsigned e = 0; e < 8; ++e) {
            float p = scores[e] == -FLT_MAX ? 0.f : __expf(scores[e] - next);
            subtotal += p;
            if constexpr (use_fp16 || dtype == KVCacheDType::FP8_E4M3)
                p *= value_scale[half * 8 + e];
            hi[e] = use_fp16 ? half_bits(p) : pack(p);
            lo[e] = pack(p - __bfloat162float(__short_as_bfloat16(hi[e])));
        }
        sum = sum * alpha + (subtotal + __shfl_xor(subtotal, 16));
        Fragment ph, pl;
#pragma unroll
        for (unsigned e = 0; e < 4; ++e) {
            const int other = __shfl_xor(int(half ? hi[e] : hi[e + 4]), 16);
            const int residual = __shfl_xor(int(half ? lo[e] : lo[e + 4]), 16);
            ph[e] = half ? other : hi[e];
            ph[e + 4] = half ? hi[e + 4] : other;
            pl[e] = half ? residual : lo[e];
            pl[e + 4] = half ? lo[e + 4] : residual;
        }
#pragma unroll
        for (unsigned i = 0; i < 16; ++i) {
            const Fragment vf = fragment(values[i * 16 + col], half);
            output[i] *= alpha;
            output[i] = multiply<use_fp16>(vf, ph, output[i]);
            if constexpr (!use_fp16)
                output[i] = multiply<false>(vf, pl, output[i]);
        }
    }
    if (qid >= rows * 6)
        return;
    float* dst = partials + ((size_t(row) * a.q_heads + qhead) * splits + blockIdx.x) * kPagedVerifyPartialFloats;
    if (half == 0) {
        dst[0] = maximum;
        dst[1] = sum;
    }
#pragma unroll
    for (unsigned i = 0; i < 16; ++i)
#pragma unroll
        for (unsigned e = 0; e < 8; ++e)
            dst[2 + i * 16 + half * 8 + e] = output[i][e];
}

template <bool rotate>
__global__ __launch_bounds__(256) void verify_reduce(PagedAttentionCommonArgs a, const float* partials,
                                                     unsigned splits) {
    __shared__ float scratch[256];
    const unsigned tid = threadIdx.x;
    const unsigned job = blockIdx.x;
    const unsigned row = job / a.q_heads;
    const unsigned qhead = job % a.q_heads;
    const float* src = partials + size_t(job) * splits * kPagedVerifyPartialFloats;
    float maximum = -FLT_MAX;
    for (unsigned s = 0; s < splits; ++s) {
        const float l = src[s * kPagedVerifyPartialFloats + 1];
        if (l > 0)
            maximum = fmaxf(maximum, src[s * kPagedVerifyPartialFloats]);
    }
    float total = 0;
    float value = 0;
    for (unsigned s = 0; s < splits; ++s) {
        const float* p = src + s * kPagedVerifyPartialFloats;
        const float m = p[0];
        const float l = p[1];
        if (l > 0) {
            const float w = __expf(m - maximum);
            total += l * w;
            value += p[2 + tid] * w;
        }
    }
    value = total > 0 ? (value / total) : 0.0f;
    if constexpr (rotate) {
        for (unsigned half = 1; half < 256; half <<= 1) {
            scratch[tid] = value;
            detail::lds_barrier();
            const float other = scratch[tid ^ half];
            detail::lds_barrier();
            value = (tid & half) != 0u ? (other - value) : (value + other);
        }
        value = (value * detail::rotg4::kInvSqrt256) *
                detail::rotg4::sign_of(tid, detail::rotg4::kSaltVO);
    }
    static_cast<float*>(a.output)[size_t(row) * a.output_row_stride + qhead * 256 + tid] = value;
}

__global__ void rotate_queries_d128(PagedAttentionCommonArgs a, short* rotated) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned job = blockIdx.x * 4u + (threadIdx.x >> 5u);
    if (job >= a.q_heads * a.rows)
        return;
    const unsigned head = job % a.q_heads;
    const unsigned row = job / a.q_heads;
    const bf16_t* src = a.q + size_t(row) * a.q_row_stride + head * 128u + lane * 4u;
    short* dst = rotated + size_t(job) * 128u + lane * 4u;
    float x[4];
#pragma unroll
    for (unsigned e = 0u; e < 4u; ++e)
        x[e] = __uint_as_float(unsigned(src[e].data) << 16) *
               detail::rotg4::sign_of(lane * 4u + e, detail::rotg4::kSaltKQ);
    detail::rotg4::wht128_warp(x, lane);
#pragma unroll
    for (unsigned e = 0u; e < 4u; ++e)
        dst[e] = half_bits(x[e]);
}

using Half2 = _Float16 __attribute__((ext_vector_type(2)));
inline constexpr float kVerifyLog2E = 1.4426950408889634f;

__device__ __forceinline__ float verify_fast_exp2(float x) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    float y;
    asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
    return y;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ uint16_t verify_shfl_lut(int lut_reg, uint32_t idx) {
    return static_cast<uint16_t>(__shfl(lut_reg, static_cast<int>(idx), 32));
}

template <KVCacheDType dtype, unsigned waves, unsigned kKBits, bool tiered, bool full_kv_group>
__global__ __launch_bounds__(waves * 32) void verify_pages_d128(PagedAttentionCommonArgs a, PagedVerifyCache cache,
                                                                float* partials, unsigned splits) {
    constexpr bool use_fp16 = (dtype == KVCacheDType::ROTG4);
    __shared__ short keys[16][136];
    __shared__ short values[128][20];
    __shared__ float key_scale[16], value_scale[16];
    const unsigned tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5u;
    const unsigned col = lane & 15u, half = lane >> 4u;
    const unsigned head = blockIdx.y;
    const unsigned kv_head = full_kv_group ? head : (head >> 1u);
    const unsigned rows = a.rows;
    const unsigned qid = wave * 16u + col;
    const unsigned row = full_kv_group ? min(wave, rows - 1u) : min(qid >> 3u, rows - 1u);
    const unsigned qhead = full_kv_group ? (kv_head * 16u + col) : (head * 8u + (qid & 7u));
    const unsigned slot = a.row_sequence_slots[0];
    const unsigned first_vis = a.row_positions[0] + 1u;
    const unsigned last = a.row_positions[rows - 1u];
    const unsigned visible = a.row_positions[row];
    const unsigned row_min_pos =
        (a.sliding_window != 0u && (visible + 1u) > a.sliding_window)
            ? ((visible + 1u) - a.sliding_window)
            : 0u;
    const unsigned pages = last / 16u + 1u;
    const unsigned block_min_pos =
        (a.sliding_window != 0u && first_vis > a.sliding_window)
            ? (first_vis - a.sliding_window)
            : 0u;
    const unsigned first_page = block_min_pos / 16u;
    const unsigned active_pages = pages > first_page ? (pages - first_page) : 0u;
    const bool valid = slot < a.max_sequences && pages <= a.block_table_stride;
    const unsigned* table = a.block_tables + size_t(valid ? slot : 0u) * a.block_table_stride;
    const unsigned step = (active_pages + splits - 1u) / splits;
    const unsigned begin = first_page + blockIdx.x * step;
    const unsigned end = valid ? min(pages, begin + step) : 0u;
    const short* query = reinterpret_cast<const short*>(a.q) + size_t(row) * a.q_row_stride + qhead * 128u;
    if constexpr (dtype == KVCacheDType::ROTG4)
        query = reinterpret_cast<const short*>(partials +
                                               size_t(rows) * a.q_heads * splits * kPagedVerifyPartialFloatsD128) +
                (size_t(row) * a.q_heads + qhead) * 128u;
    Fragment q[8];
    Acc output[8];
#pragma unroll
    for (unsigned i = 0u; i < 8u; ++i) {
        q[i] = fragment(query + i * 16u, half);
        output[i] = Acc{};
    }
    const int lut5_reg = (dtype == KVCacheDType::ROTG4 && kKBits == 5u)
        ? static_cast<int>(detail::rotg4::kG5F16[lane])
        : 0;
    const int lut4_reg = (dtype == KVCacheDType::ROTG4)
        ? static_cast<int>((lane < 16u) ? detail::rotg4::kG4F16[lane]
                                        : detail::rotg4::kM4OddF16[lane - 16u])
        : 0;
    float maximum = -FLT_MAX, sum = 0.0f;
    for (unsigned pg = begin; pg < end; ++pg) {
        const unsigned phys = table[pg];
        if (phys >= a.num_pages)
            continue;
        const bool host = tiered && phys >= cache.vram_pages;
        const unsigned stride = tiered ? (host ? cache.host_pages : cache.vram_pages) : a.num_pages;
        const unsigned local_page = host ? phys - cache.vram_pages : phys;
        const size_t page_index = size_t(a.layer) * stride + local_page;
        const bool maybe_sink =
            (dtype == KVCacheDType::ROTG4) && cache.format.sink_tokens > 0u &&
            (pg * 16u) < cache.format.sink_tokens && cache.page_sink_ids != nullptr &&
            cache.sink_slots > 0u && cache.k_sink != nullptr && cache.v_sink != nullptr &&
            cache.page_sink_ids[phys] < cache.sink_slots;
        detail::lds_barrier();
        for (unsigned item = tid; item < 16u * 16u; item += waves * 32u) {
            const unsigned token = item >> 4u, dim = (item & 15u) * 8u;
            const unsigned source_token = min(token, last - pg * 16u);
            const size_t vec = (page_index * 16u + source_token) * a.kv_heads + kv_head;
            if constexpr (dtype == KVCacheDType::ROTG4) {
                if (maybe_sink) {
                    const unsigned pos = pg * 16u + source_token;
                    const unsigned sid =
                        (pos < cache.format.sink_tokens && source_token < cache.sink_slot_tokens)
                            ? cache.page_sink_ids[phys]
                            : 0xFFFFFFFFu;
                    if (sid < cache.sink_slots) {
                        const size_t soff =
                            ((size_t(a.layer) * cache.sink_slots + sid) * cache.sink_slot_tokens + source_token) *
                                (size_t(a.kv_heads) * 128u) +
                            size_t(kv_head) * 128u + dim;
                        __builtin_memcpy(keys[token] + dim, cache.k_sink + soff, 16);
                        short v[8];
                        __builtin_memcpy(v, cache.v_sink + soff, 16);
#pragma unroll
                        for (unsigned e = 0u; e < 8u; ++e)
                            values[dim + e][token] = v[e];
                        if (dim == 0u) {
                            key_scale[token] = 1.0f;
                            value_scale[token] = 1.0f;
                        }
                    } else {
                        {
                            constexpr unsigned kKBytes = (kKBits == 5u) ? 88u : 72u;
                            const auto* ks = (host ? cache.k_host : static_cast<const uint8_t*>(cache.k)) + vec * kKBytes;
                            const unsigned g = dim >> 5u;
                            const uint64_t khdr = detail::rotg4::load_rotg4_hdr(ks, kKBytes);
                            const uint32_t kmode = detail::rotg4::unpack_rotg4_mode(khdr);
                            const __half krg = detail::rotg4::make_rg_scale_f16(
                                detail::rotg4::unpack_rotg4_rg(khdr, g), kmode);
                            const uint32_t kw4 = reinterpret_cast<const uint32_t*>(ks)[dim >> 3u];
                            short k[8];
                            if constexpr (kKBits == 5u) {
                                const uint32_t msb_w = reinterpret_cast<const uint32_t*>(ks + 64u)[g];
                                const uint32_t msb8 = (msb_w >> (dim & 31u)) & 0xFFu;
#pragma unroll
                                for (unsigned e = 0u; e < 8u; ++e) {
                                    const uint32_t c5 = ((kw4 >> (e * 4u)) & 0xFu) | (((msb8 >> e) & 1u) << 4u);
                                    k[e] = static_cast<short>(__half_as_ushort(__hmul(
                                        __ushort_as_half(detail::rotg4::kG5F16[c5]), krg)));
                                }
                            } else {
                                const uint16_t* lut_k =
                                    (kmode != 0u) ? detail::rotg4::kM4OddF16 : detail::rotg4::kG4F16;
#pragma unroll
                                for (unsigned e = 0u; e < 8u; ++e) {
                                    k[e] = static_cast<short>(__half_as_ushort(__hmul(
                                        __ushort_as_half(lut_k[(kw4 >> (e * 4u)) & 0xFu]), krg)));
                                }
                            }
                            __builtin_memcpy(keys[token] + dim, k, 16);
                            if (dim == 0u)
                                key_scale[token] = detail::rotg4::unpack_rotg4_eff_svec(khdr);
                        }
                        {
                            constexpr unsigned kVBytes = 72u;
                            const auto* vs = (host ? cache.v_host : static_cast<const uint8_t*>(cache.v)) + vec * kVBytes;
                            const unsigned g = dim >> 5u;
                            const uint64_t vhdr = detail::rotg4::load_rotg4_hdr(vs, kVBytes);
                            const uint32_t vmode = detail::rotg4::unpack_rotg4_mode(vhdr);
                            const __half vrg = detail::rotg4::make_rg_scale_f16(
                                detail::rotg4::unpack_rotg4_rg(vhdr, g), vmode);
                            const uint32_t vw4 = reinterpret_cast<const uint32_t*>(vs)[dim >> 3u];
                            const uint16_t* lut_v =
                                (vmode != 0u) ? detail::rotg4::kM4OddF16 : detail::rotg4::kG4F16;
#pragma unroll
                            for (unsigned e = 0u; e < 8u; ++e) {
                                values[dim + e][token] = static_cast<short>(__half_as_ushort(__hmul(
                                    __ushort_as_half(lut_v[(vw4 >> (e * 4u)) & 0xFu]), vrg)));
                            }
                            if (dim == 0u)
                                value_scale[token] = detail::rotg4::unpack_rotg4_eff_svec(vhdr);
                        }
                    }
                } else {
                    {
                        constexpr unsigned kKBytes = (kKBits == 5u) ? 88u : 72u;
                        const auto* ks = (host ? cache.k_host : static_cast<const uint8_t*>(cache.k)) + vec * kKBytes;
                        const unsigned g = dim >> 5u;
                        const uint64_t khdr = detail::rotg4::load_rotg4_hdr(ks, kKBytes);
                        const uint32_t kmode = detail::rotg4::unpack_rotg4_mode(khdr);
                        const _Float16 krg = __builtin_bit_cast(
                            _Float16,
                            __half_as_ushort(detail::rotg4::make_rg_scale_f16(
                                detail::rotg4::unpack_rotg4_rg(khdr, g), kmode)));
                        const Half2 krg2 = {krg, krg};
                        const uint32_t kw4 = reinterpret_cast<const uint32_t*>(ks)[dim >> 3u];
                        short k[8];
                        if constexpr (kKBits == 5u) {
                            const uint32_t msb_w = reinterpret_cast<const uint32_t*>(ks + 64u)[g];
                            const uint32_t msb8 = (msb_w >> (dim & 31u)) & 0xFFu;
#pragma unroll
                            for (unsigned p = 0u; p < 4u; ++p) {
                                const uint32_t c0 = ((kw4 >> (p * 8u)) & 0xFu) | (((msb8 >> (p * 2u)) & 1u) << 4u);
                                const uint32_t c1 = ((kw4 >> (p * 8u + 4u)) & 0xFu) | (((msb8 >> (p * 2u + 1u)) & 1u) << 4u);
                                const Half2 v01 =
                                    Half2{__builtin_bit_cast(_Float16, verify_shfl_lut(lut5_reg, c0)),
                                          __builtin_bit_cast(_Float16, verify_shfl_lut(lut5_reg, c1))} *
                                    krg2;
                                const _Float16 v0 = v01[0];
                                const _Float16 v1 = v01[1];
                                k[p * 2u] = __builtin_bit_cast(short, v0);
                                k[p * 2u + 1u] = __builtin_bit_cast(short, v1);
                            }
                        } else {
                            const uint32_t kmode_off = kmode << 4u;
#pragma unroll
                            for (unsigned p = 0u; p < 4u; ++p) {
                                const uint32_t c0 = ((kw4 >> (p * 8u)) & 0xFu) | kmode_off;
                                const uint32_t c1 = ((kw4 >> (p * 8u + 4u)) & 0xFu) | kmode_off;
                                const Half2 v01 =
                                    Half2{__builtin_bit_cast(_Float16, verify_shfl_lut(lut4_reg, c0)),
                                          __builtin_bit_cast(_Float16, verify_shfl_lut(lut4_reg, c1))} *
                                    krg2;
                                const _Float16 v0 = v01[0];
                                const _Float16 v1 = v01[1];
                                k[p * 2u] = __builtin_bit_cast(short, v0);
                                k[p * 2u + 1u] = __builtin_bit_cast(short, v1);
                            }
                        }
                        __builtin_memcpy(keys[token] + dim, k, 16);
                        if (dim == 0u)
                            key_scale[token] = detail::rotg4::unpack_rotg4_eff_svec(khdr);
                    }
                    {
                        constexpr unsigned kVBytes = 72u;
                        const auto* vs = (host ? cache.v_host : static_cast<const uint8_t*>(cache.v)) + vec * kVBytes;
                        const unsigned g = dim >> 5u;
                        const uint64_t vhdr = detail::rotg4::load_rotg4_hdr(vs, kVBytes);
                        const uint32_t vmode = detail::rotg4::unpack_rotg4_mode(vhdr);
                        const _Float16 vrg = __builtin_bit_cast(
                            _Float16,
                            __half_as_ushort(detail::rotg4::make_rg_scale_f16(
                                detail::rotg4::unpack_rotg4_rg(vhdr, g), vmode)));
                        const Half2 vrg2 = {vrg, vrg};
                        const uint32_t vw4 = reinterpret_cast<const uint32_t*>(vs)[dim >> 3u];
                        const uint32_t vmode_off = vmode << 4u;
#pragma unroll
                        for (unsigned p = 0u; p < 4u; ++p) {
                            const uint32_t c0 = ((vw4 >> (p * 8u)) & 0xFu) | vmode_off;
                            const uint32_t c1 = ((vw4 >> (p * 8u + 4u)) & 0xFu) | vmode_off;
                            const Half2 v01 =
                                Half2{__builtin_bit_cast(_Float16, verify_shfl_lut(lut4_reg, c0)),
                                      __builtin_bit_cast(_Float16, verify_shfl_lut(lut4_reg, c1))} *
                                vrg2;
                            const _Float16 v0 = v01[0];
                            const _Float16 v1 = v01[1];
                            values[dim + p * 2u][token] = __builtin_bit_cast(short, v0);
                            values[dim + p * 2u + 1u][token] = __builtin_bit_cast(short, v1);
                        }
                        if (dim == 0u)
                            value_scale[token] = detail::rotg4::unpack_rotg4_eff_svec(vhdr);
                    }
                }
            } else {
                short k[8], v[8];
                if constexpr (dtype == KVCacheDType::FP8_E4M3) {
                    uint2 raw_k =
                        *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(cache.k) + vec * 128u + dim);
                    uint2 raw_v =
                        *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(cache.v) + vec * 128u + dim);
#pragma unroll
                    for (unsigned i = 0u; i < 4u; ++i) {
                        const auto kp = __builtin_amdgcn_cvt_pk_f32_fp8(
                            int((i < 2u ? raw_k.x : raw_k.y) >> ((i % 2u) * 16u)), false);
                        const auto vp = __builtin_amdgcn_cvt_pk_f32_fp8(
                            int((i < 2u ? raw_v.x : raw_v.y) >> ((i % 2u) * 16u)), false);
                        k[i * 2u] = static_cast<short>(__float_as_uint(kp[0]) >> 16u);
                        k[i * 2u + 1u] = static_cast<short>(__float_as_uint(kp[1]) >> 16u);
                        v[i * 2u] = static_cast<short>(__float_as_uint(vp[0]) >> 16u);
                        v[i * 2u + 1u] = static_cast<short>(__float_as_uint(vp[1]) >> 16u);
                    }
                    if (dim == 0u) {
                        key_scale[token] = cache.k_scale[vec];
                        value_scale[token] = cache.v_scale[vec];
                    }
                } else {
                    __builtin_memcpy(k, static_cast<const short*>(cache.k) + vec * 128u + dim, 16);
                    __builtin_memcpy(v, static_cast<const short*>(cache.v) + vec * 128u + dim, 16);
                }
                __builtin_memcpy(keys[token] + dim, k, 16);
#pragma unroll
                for (unsigned e = 0u; e < 8u; ++e)
                    values[dim + e][token] = v[e];
            }
        }
        detail::lds_barrier();
        Acc scores{};
#pragma unroll
        for (unsigned i = 0u; i < 8u; ++i)
            scores = multiply<use_fp16>(fragment(keys[col] + i * 16u, half), q[i], scores);
        float next = maximum;
#pragma unroll
        for (unsigned e = 0u; e < 8u; ++e) {
            const unsigned t = half * 8u + e;
            scores[e] *= a.scale;
            if constexpr (use_fp16 || dtype == KVCacheDType::FP8_E4M3)
                scores[e] *= key_scale[t];
            const unsigned pos = pg * 16u + t;
            if (pos > visible || pos < row_min_pos)
                scores[e] = -FLT_MAX;
            next = fmaxf(next, scores[e]);
        }
        next = fmaxf(next, __shfl_xor(next, 16));
        const float alpha = (maximum == next) ? 1.0f : verify_fast_exp2((maximum - next) * kVerifyLog2E);
        maximum = next;
        float subtotal = 0.0f;
        short hi[8], lo[8];
#pragma unroll
        for (unsigned e = 0u; e < 8u; ++e) {
            float p = scores[e] == -FLT_MAX ? 0.0f : verify_fast_exp2((scores[e] - next) * kVerifyLog2E);
            subtotal += p;
            if constexpr (use_fp16 || dtype == KVCacheDType::FP8_E4M3)
                p *= value_scale[half * 8u + e];
            hi[e] = use_fp16 ? half_bits(p) : pack(p);
            lo[e] = pack(p - __bfloat162float(__short_as_bfloat16(hi[e])));
        }
        sum = sum * alpha + (subtotal + __shfl_xor(subtotal, 16));
        Fragment ph, pl;
#pragma unroll
        for (unsigned e = 0u; e < 4u; ++e) {
            const int other = __shfl_xor(int(half ? hi[e] : hi[e + 4u]), 16);
            const int residual = __shfl_xor(int(half ? lo[e] : lo[e + 4u]), 16);
            ph[e] = half ? other : hi[e];
            ph[e + 4u] = half ? hi[e + 4u] : other;
            pl[e] = half ? residual : lo[e];
            pl[e + 4u] = half ? lo[e + 4u] : residual;
        }
#pragma unroll
        for (unsigned i = 0u; i < 8u; ++i) {
            const Fragment vf = fragment(values[i * 16u + col], half);
            output[i] *= alpha;
            output[i] = multiply<use_fp16>(vf, ph, output[i]);
            if constexpr (!use_fp16)
                output[i] = multiply<false>(vf, pl, output[i]);
        }
    }
    if constexpr (full_kv_group) {
        if (wave >= rows)
            return;
    } else {
        if (qid >= rows * 8u)
            return;
    }
    float* dst = partials + ((size_t(row) * a.q_heads + qhead) * splits + blockIdx.x) * kPagedVerifyPartialFloatsD128;
    if (half == 0u) {
        dst[0] = maximum;
        dst[1] = sum;
    }
#pragma unroll
    for (unsigned i = 0u; i < 8u; ++i)
#pragma unroll
        for (unsigned e = 0u; e < 8u; ++e)
            dst[2u + i * 16u + half * 8u + e] = output[i][e];
}

template <bool rotate>
__global__ __launch_bounds__(128) void verify_reduce_d128(PagedAttentionCommonArgs a, const float* partials,
                                                          unsigned splits) {
    __shared__ float scratch[128];
    __shared__ float w_lds[kPagedVerifySplitsD128];
    __shared__ float w_max[4];
    __shared__ float w_sum[4];
    __shared__ float total_lds;
    const unsigned tid = threadIdx.x;
    const unsigned wave = tid >> 5u;
    const unsigned lane = tid & 31u;
    const unsigned job = blockIdx.x;
    const unsigned row = job / a.q_heads;
    const unsigned qhead = job % a.q_heads;
    const float* src = partials + size_t(job) * splits * kPagedVerifyPartialFloatsD128;

    float m_s = -FLT_MAX;
    float l_s = 0.0f;
    if (tid < splits) {
        const float* p = src + size_t(tid) * kPagedVerifyPartialFloatsD128;
        m_s = p[0];
        l_s = p[1];
    }
    float local_m = (l_s > 0.0f) ? m_s : -FLT_MAX;
    local_m = fmaxf(local_m, __shfl_xor(local_m, 16, 32));
    local_m = fmaxf(local_m, __shfl_xor(local_m, 8, 32));
    local_m = fmaxf(local_m, __shfl_xor(local_m, 4, 32));
    local_m = fmaxf(local_m, __shfl_xor(local_m, 2, 32));
    local_m = fmaxf(local_m, __shfl_xor(local_m, 1, 32));
    if (lane == 0u) w_max[wave] = local_m;
    detail::lds_barrier();

    const float maximum = fmaxf(fmaxf(w_max[0], w_max[1]), fmaxf(w_max[2], w_max[3]));
    const float w_val = (tid < splits && l_s > 0.0f)
        ? verify_fast_exp2((m_s - maximum) * kVerifyLog2E)
        : 0.0f;
    if (tid < splits) w_lds[tid] = w_val;
    float l_part = l_s * w_val;
    l_part += __shfl_xor(l_part, 16, 32);
    l_part += __shfl_xor(l_part, 8, 32);
    l_part += __shfl_xor(l_part, 4, 32);
    l_part += __shfl_xor(l_part, 2, 32);
    l_part += __shfl_xor(l_part, 1, 32);
    if (lane == 0u) w_sum[wave] = l_part;
    detail::lds_barrier();
    if (tid == 0u) total_lds = w_sum[0] + w_sum[1] + w_sum[2] + w_sum[3];
    detail::lds_barrier();

    const float total = total_lds;
    float value = 0.0f;
    if (total > 0.0f) {
        for (unsigned s = 0u; s < splits; ++s) {
            const float w = w_lds[s];
            if (w != 0.0f) {
                value = fmaf(src[size_t(s) * kPagedVerifyPartialFloatsD128 + 2u + tid], w, value);
            }
        }
        value /= total;
    }
    if constexpr (rotate) {
#pragma unroll
        for (unsigned half = 1u; half < 32u; half <<= 1u) {
            const float other = __shfl_xor(value, static_cast<int>(half), 32);
            value = (tid & half) != 0u ? (other - value) : (value + other);
        }
#pragma unroll
        for (unsigned half = 32u; half < 128u; half <<= 1u) {
            scratch[tid] = value;
            detail::lds_barrier();
            const float other = scratch[tid ^ half];
            detail::lds_barrier();
            value = (tid & half) != 0u ? (other - value) : (value + other);
        }
        value = (value * detail::rotg4::kInvSqrt128) *
                detail::rotg4::sign_of(tid, detail::rotg4::kSaltVO);
    }
    static_cast<float*>(a.output)[size_t(row) * a.output_row_stride + qhead * 128u + tid] = value;
}

}  // namespace

hipError_t launch_paged_verify_split(const PagedAttentionCommonArgs& a, KVCacheDType dtype,
                                     PagedVerifyCache cache, float* partials, unsigned splits,
                                     hipStream_t stream) {
    const unsigned max_splits = a.head_dim == 128u ? kPagedVerifySplitsD128 : kPagedVerifySplits;
    if (!paged_verify_geometry(a) || !a.q || !a.block_tables || !a.row_positions || !a.row_sequence_slots ||
        !partials || !cache.k || !cache.v || splits == 0 || splits > max_splits ||
        (dtype == KVCacheDType::FP8_E4M3 && (!cache.k_scale || !cache.v_scale)) ||
        (dtype == KVCacheDType::ROTG4 && !rotg4_format_valid(cache.format)))
        return hipErrorInvalidValue;
    if (cache.host_pages != 0u &&
        (dtype != KVCacheDType::ROTG4 || !cache.k_host || !cache.v_host || !cache.vram_pages ||
         uint64_t(cache.vram_pages) + cache.host_pages != a.num_pages))
        return hipErrorInvalidValue;
    auto launch = [&]<KVCacheDType type, unsigned kKBits = 4u, bool tiered = false>() {
        if (a.head_dim == 128u) {
            if constexpr (type == KVCacheDType::ROTG4) {
                short* rotated = reinterpret_cast<short*>(partials + size_t(a.rows) * a.q_heads * splits *
                                                                         kPagedVerifyPartialFloatsD128);
                rotate_queries_d128<<<(a.rows * a.q_heads + 3u) / 4u, 128u, 0, stream>>>(a, rotated);
                if (auto err = hipGetLastError(); err != hipSuccess)
                    return err;
            }
            if (a.rows <= 4u)
                verify_pages_d128<type, 4, kKBits, tiered, true><<<dim3(splits, a.kv_heads), 128u, 0, stream>>>(
                    a, cache, partials, splits);
            else if (a.rows <= 8u)
                verify_pages_d128<type, 8, kKBits, tiered, true><<<dim3(splits, a.kv_heads), 256u, 0, stream>>>(
                    a, cache, partials, splits);
            else
                verify_pages_d128<type, 8, kKBits, tiered, false><<<dim3(splits, a.q_heads / 8u), 256u, 0, stream>>>(
                    a, cache, partials, splits);
            return hipGetLastError();
        }
        if constexpr (type == KVCacheDType::ROTG4) {
            short* rotated = reinterpret_cast<short*>(partials + size_t(a.rows) * a.q_heads * splits *
                                                                     kPagedVerifyPartialFloats);
            rotate_queries<<<(a.rows * a.q_heads + 3) / 4, 128, 0, stream>>>(a, rotated);
            if (auto err = hipGetLastError(); err != hipSuccess)
                return err;
        }
        const unsigned q_groups = a.q_heads / 6u;
        if (a.rows > 8)
            verify_pages<type, 6, kKBits, tiered><<<dim3(splits, q_groups), 192, 0, stream>>>(a, cache, partials, splits);
        else
            verify_pages<type, 3, kKBits, tiered><<<dim3(splits, q_groups), 96, 0, stream>>>(a, cache, partials, splits);
        return hipGetLastError();
    };
    switch (dtype) {
    case KVCacheDType::ROTG4:
        if (cache.host_pages != 0u) {
            if (cache.format.k_bits == 5u)
                return launch.template operator()<KVCacheDType::ROTG4, 5u, true>();
            return launch.template operator()<KVCacheDType::ROTG4, 4u, true>();
        }
        if (cache.format.k_bits == 5u)
            return launch.template operator()<KVCacheDType::ROTG4, 5u>();
        return launch.template operator()<KVCacheDType::ROTG4, 4u>();
    case KVCacheDType::FP8_E4M3:
        return launch.template operator()<KVCacheDType::FP8_E4M3>();
    case KVCacheDType::BF16:
        return launch.template operator()<KVCacheDType::BF16>();
    case KVCacheDType::SR_KV:
        return hipErrorInvalidValue;
    }
    return hipErrorInvalidValue;
}

hipError_t launch_paged_verify_reduce(const PagedAttentionCommonArgs& a, KVCacheDType dtype,
                                      const float* partials, unsigned splits, hipStream_t stream) {
    const unsigned max_splits = a.head_dim == 128u ? kPagedVerifySplitsD128 : kPagedVerifySplits;
    if (!paged_verify_geometry(a) || !a.output || !partials || splits == 0 || splits > max_splits)
        return hipErrorInvalidValue;
    if (a.head_dim == 128u) {
        if (dtype == KVCacheDType::ROTG4)
            verify_reduce_d128<true><<<a.rows * a.q_heads, 128u, 0, stream>>>(a, partials, splits);
        else
            verify_reduce_d128<false><<<a.rows * a.q_heads, 128u, 0, stream>>>(a, partials, splits);
        return hipGetLastError();
    }
    if (dtype == KVCacheDType::ROTG4)
        verify_reduce<true><<<a.rows * a.q_heads, 256, 0, stream>>>(a, partials, splits);
    else
        verify_reduce<false><<<a.rows * a.q_heads, 256, 0, stream>>>(a, partials, splits);
    return hipGetLastError();
}

}  // namespace shelf::kernel
