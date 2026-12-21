#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/types.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/kernels/fused/attention/rotg4.h>
#include <shelf/kernels/fused/kv_append_rotg4.h>
#include <shelf/kernels/kv_types.h>
#include <shelf/kernels/optimized/attention/paged_attention.h>
#include <shelf/kernels/optimized/attention/paged_verify.h>
#include <shelf/kernels/optimized/attention/qsa_sparse.h>

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using shelf::bf16_t;
using shelf::kernel::KVCacheDType;
using shelf::kernel::PagedAttentionCommonArgs;
using shelf::kernel::PagedAttentionOutputDType;
using shelf::kernel::PagedVerifyCache;
using shelf::kernel::RotG4KVCacheFormat;
using shelf::kernel::kPagedVerifySplits;
using shelf::kernel::paged_verify_workspace_bytes;
using shelf::kernel::parse_rotg4_kv_cache_format;
using shelf::kernel::rotg4_format_valid;
using shelf::kernel::rotg4_k_slot_bytes;
using shelf::kernel::rotg4_prefill_splitkv_scratch_bytes;
using shelf::kernel::rotg4_v_slot_bytes;
using shelf::state::PagedKVPool;

using f16x8_t = _Float16 __attribute__((ext_vector_type(8)));
using f32x8_t = float __attribute__((ext_vector_type(8)));

int failures = 0;

void check(bool condition, const char* name) {
    if (!condition) {
        ++failures;
        std::printf("FAIL: %s\n", name);
    }
}

bool hip_ok(hipError_t error, const char* what) {
    if (error == hipSuccess) return true;
    ++failures;
    std::printf("FAIL: %s: %s\n", what, hipGetErrorString(error));
    return false;
}

bf16_t make_bf16(float value) {
    return bf16_t{__bfloat16_as_ushort(__float2bfloat16(value))};
}

float bf16_to_f32(bf16_t value) {
    return __bfloat162float(__ushort_as_bfloat16(value.data));
}

float deterministic_value(uint32_t seed) {
    uint32_t x = seed * 747796405u + 2891336453u;
    x ^= x >> 16;
    x *= 0x27d4eb2du;
    x ^= x >> 15;
    const float u = static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f;
    return u * 0.85f;
}

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

__global__ void rotg4_wmma_layout_test_kernel(const _Float16* a,
                                                const _Float16* b,
                                                float* c) {
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    const uint32_t lo = lane & 15u;
    const uint32_t hi = lane >> 4u;
    f16x8_t af;
    f16x8_t bf;
#pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) {
        af[e] = a[lo * 16u + hi * 4u + e];
        af[4u + e] = a[lo * 16u + hi * 4u + 8u + e];
        bf[e] = b[(hi * 4u + e) * 16u + lo];
        bf[4u + e] = b[(hi * 4u + 8u + e) * 16u + lo];
    }
    const f32x8_t out =
        __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, f32x8_t{});
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        c[(hi * 8u + e) * 16u + lo] = out[e];
    }
}

void run_cpu_contract_tests() {
    RotG4KVCacheFormat fmt{};
    check(parse_rotg4_kv_cache_format("rotg4", fmt) &&
              fmt.k_bits == 4 && fmt.v_bits == 4 && fmt.sink_tokens == 16,
          "parse rotg4 default");
    check(parse_rotg4_kv_cache_format("rotg4:k4v4", fmt) &&
              fmt.k_bits == 4 && fmt.v_bits == 4 && fmt.sink_tokens == 16,
          "parse rotg4:k4v4");
    check(parse_rotg4_kv_cache_format("rotg4:k5v4", fmt) &&
              fmt.k_bits == 5 && fmt.v_bits == 4 && fmt.sink_tokens == 16,
          "parse rotg4:k5v4");
    check(!parse_rotg4_kv_cache_format("rotg4:s0", fmt) &&
              !parse_rotg4_kv_cache_format("rotg4:k5v4:s0", fmt),
          "reject disabled sink suffix");
    check(parse_rotg4_kv_cache_format("rotg4:k5v4:s16", fmt) &&
              fmt.k_bits == 5 && fmt.v_bits == 4 && fmt.sink_tokens == 16,
          "parse rotg4:k5v4:s16");

    check(!parse_rotg4_kv_cache_format("octave:c4v4", fmt), "reject legacy octave");
    check(!parse_rotg4_kv_cache_format("rotg4:", fmt), "reject empty rotg4:");
    check(!parse_rotg4_kv_cache_format("rotg4:k3v4", fmt), "reject unsupported k3");
    check(!parse_rotg4_kv_cache_format("rotg4:k4v5", fmt), "reject unsupported v5");
    check(!parse_rotg4_kv_cache_format("rotg4:k4v4:s8", fmt), "reject unsupported s8");

    const RotG4KVCacheFormat f4{4, 4, 16};
    const RotG4KVCacheFormat f5{5, 4, 16};
    check(rotg4_format_valid(f4) && rotg4_format_valid(f5), "valid formats");
    check(rotg4_k_slot_bytes(f4) == 136u && rotg4_v_slot_bytes(f4) == 136u, "4b slot bytes=136");
    check(rotg4_k_slot_bytes(f5) == 168u && rotg4_v_slot_bytes(f5) == 136u, "5b slot bytes=168/136");

    for (uint32_t kvh : {1u, 2u, 4u}) {
        const std::size_t pb4 = PagedKVPool::page_bytes(16u, 16u, kvh, 256u, KVCacheDType::ROTG4, f4);
        const std::size_t pb5 = PagedKVPool::page_bytes(16u, 16u, kvh, 256u, KVCacheDType::ROTG4, f5);
        check(pb4 > 0 && (pb4 % 16u) == 0u, "k4v4 page 16B aligned");
        check(pb5 > 0 && (pb5 % 16u) == 0u, "k5v4 page 16B aligned");
    }
    check(PagedKVPool::max_sink_slots(64u, 16u, f4) == 64u, "sink slots small pool");
    check(PagedKVPool::max_sink_slots(10000u, 16u, f4) == 64u, "sink slots capped at 64");
    for (uint32_t pages : {1u, 15u, 63u, 64u, 65u, 258u}) {
        const auto budget = pages * PagedKVPool::page_bytes(16, 2, 1, 256, KVCacheDType::ROTG4, f4) +
            PagedKVPool::sink_overhead_bytes(pages, 16, 2, 1, 256, KVCacheDType::ROTG4, f4);
        check(PagedKVPool::pages_for_budget(budget, 16, 2, 1, 256, KVCacheDType::ROTG4, f4) == pages &&
              PagedKVPool::pages_for_budget(budget - 1, 16, 2, 1, 256, KVCacheDType::ROTG4, f4) == pages - 1,
              "exact sink budget boundary");
    }
    check(!rotg4_format_valid({4, 4, 0}), "reject disabled sink");
}

void run_wmma_layout_test() {
    std::vector<_Float16> a(256u), b(256u);
    std::vector<float> expected(256u, 0.0f), actual(256u, 0.0f);
    for (uint32_t i = 0u; i < 256u; ++i) {
        a[i] = static_cast<_Float16>(0.125f * static_cast<float>(static_cast<int>(i % 9u) - 4));
        b[i] = static_cast<_Float16>(0.25f * static_cast<float>(static_cast<int>(i % 7u) - 3));
    }
    for (uint32_t m = 0u; m < 16u; ++m)
        for (uint32_t n = 0u; n < 16u; ++n) {
            float acc = 0.0f;
            for (uint32_t k = 0u; k < 16u; ++k)
                acc += static_cast<float>(a[m * 16u + k]) * static_cast<float>(b[k * 16u + n]);
            expected[m * 16u + n] = acc;
        }
    _Float16* da = nullptr;
    _Float16* db = nullptr;
    float* dc = nullptr;
    if (!hip_ok(hipMalloc(&da, 256u * sizeof(_Float16)), "malloc wmma a") ||
        !hip_ok(hipMalloc(&db, 256u * sizeof(_Float16)), "malloc wmma b") ||
        !hip_ok(hipMalloc(&dc, 256u * sizeof(float)), "malloc wmma c")) {
        return;
    }
    if (hip_ok(hipMemcpy(da, a.data(), 256u * sizeof(_Float16), hipMemcpyHostToDevice), "copy a") &&
        hip_ok(hipMemcpy(db, b.data(), 256u * sizeof(_Float16), hipMemcpyHostToDevice), "copy b")) {
        rotg4_wmma_layout_test_kernel<<<1u, 32u>>>(da, db, dc);
        if (hip_ok(hipGetLastError(), "wmma kernel") &&
            hip_ok(hipDeviceSynchronize(), "wmma sync") &&
            hip_ok(hipMemcpy(actual.data(), dc, 256u * sizeof(float), hipMemcpyDeviceToHost), "copy c")) {
            float max_diff = 0.0f;
            for (uint32_t i = 0u; i < 256u; ++i)
                max_diff = std::max(max_diff, std::fabs(expected[i] - actual[i]));
            check(max_diff < 1e-3f, "gfx12 fp16 wmma layout parity");
        }
    }
    (void)hipFree(da);
    (void)hipFree(db);
    (void)hipFree(dc);
}

bool matches_rotg4_reference(const bf16_t* input, const uint8_t* packed,
                             uint32_t bits, uint32_t salt) {
    constexpr float g4[]{0.1283950f, 0.3880483f, 0.6567591f, 0.9423404f,
                         1.2562312f, 1.6180464f, 2.0690172f, 2.7325895f};
    constexpr float g5[]{0.0658897f, 0.1980518f, 0.3313783f, 0.4666995f,
                         0.6049336f, 0.7471357f, 0.8945651f, 1.0487833f,
                         1.2118044f, 1.3863404f, 1.5762280f, 1.7872332f,
                         2.0287285f, 2.3177395f, 2.6911197f, 3.2607324f};
    const unsigned levels = 1u << bits;
    const auto level = [&](bool mid, unsigned c) {
        if (mid) return (2 * static_cast<int>(c) - 15) / 5.5f;
        const unsigned half = levels / 2;
        const unsigned i = c >= half ? c - half : half - c - 1;
        return (c >= half ? 1.f : -1.f) * (bits == 5 ? g5[i] : g4[i]);
    };
    const auto closest = [&](float x, float scale, bool mid) {
        unsigned best = 0;
        for (unsigned c = 1; c < levels; ++c)
            if (std::abs(x - level(mid, c) * scale) < std::abs(x - level(mid, best) * scale))
                best = c;
        return best;
    };
    std::array<float, 256> rotated{};
    for (unsigned i = 0; i < rotated.size(); ++i) {
        uint32_t hash = i * 2654435761u + salt * 40503u + 12345u;
        hash = (hash ^ (hash >> 16)) * 0x7feb352du;
        hash = (hash ^ (hash >> 15)) * 0x846ca68bu;
        hash ^= hash >> 16;
        rotated[i] = bf16_to_f32(input[i]) * (hash & 1u ? -1.f : 1.f);
    }
    for (unsigned stride = 1; stride < rotated.size(); stride *= 2) {
        for (unsigned i = 0; i < rotated.size(); ++i) {
            if (i & stride) continue;
            const float a = rotated[i], b = rotated[i + stride];
            rotated[i] = a + b;
            rotated[i + stride] = a - b;
        }
    }
    for (auto& x : rotated) x *= 0.0625f;

    uint64_t header;
    std::memcpy(&header, packed + bits * 32, sizeof(header));
    const unsigned stored_mode = (header >> 15) & 1;
    if (bits == 5 && stored_mode != 0) return false;
    std::array<double, 2> error{};
    for (unsigned mode = 0; mode < (bits == 5 ? 1u : 2u); ++mode) {
        std::array<float, 8> scales{};
        for (unsigned g = 0; g < 8; ++g) {
            float sq = 0, peak = 0;
            for (unsigned j = 0; j < 32; ++j) {
                const float x = rotated[g * 32 + j];
                sq += x * x;
                peak = std::max(peak, std::abs(x));
            }
            if (peak == 0) continue;
            constexpr float gaussian[]{0.84f, 0.96f, 1.09f, 1.22f};
            constexpr float uniform[]{0.92f, 1.02f};
            double best = -1;
            for (unsigned k = 0; k < (mode ? 2u : 4u); ++k) {
                const float s = mode ? uniform[k] * peak * (5.5f / 15.f)
                                     : gaussian[k] * std::sqrt(sq / 32.f + 1e-12f);
                double xc = 0, cc = 0;
                for (unsigned j = 0; j < 32; ++j) {
                    const float x = rotated[g * 32 + j];
                    const double l = level(mode, closest(x, s, mode));
                    xc += x * l;
                    cc += l * l;
                }
                if (xc * xc / cc > best) {
                    best = xc * xc / cc;
                    scales[g] = xc / cc;
                }
            }
        }
        const _Float16 super = static_cast<_Float16>(*std::max_element(scales.begin(), scales.end()));
        if (mode == stored_mode && std::bit_cast<uint16_t>(super) != (header & 0x7fffu)) return false;
        for (unsigned i = 0; i < 256; ++i) {
            const unsigned group = i / 32;
            const unsigned rg = super == 0 ? 0 : std::clamp(std::lrint(63 * scales[group] / super), 0L, 63L);
            const float s = static_cast<float>(super) * (rg / 63.f);
            const float best = std::abs(rotated[i] - level(mode, closest(rotated[i], s, mode)) * s);
            error[mode] += best * best;
            if (mode != stored_mode) continue;
            if (rg != ((header >> (16 + 6 * group)) & 63)) return false;
            unsigned c = (packed[i / 2] >> (4 * (i % 2))) & 15;
            if (bits == 5) c |= ((packed[128 + i / 8] >> (i % 8)) & 1) << 4;
            if (std::abs(rotated[i] - level(mode, c) * s) > best + 2e-6f) return false;
        }
    }
    return bits == 5 || error[stored_mode] <= error[1 - stored_mode] + 1e-6;
}

void run_append_dequant_and_sink_test() {
    for (RotG4KVCacheFormat fmt : {RotG4KVCacheFormat{4, 4, 16}, RotG4KVCacheFormat{5, 4, 16}}) {
        constexpr uint32_t kRows = 20u;
        constexpr uint32_t kPages = 2u;
        constexpr uint32_t kPageTokens = 16u;
        constexpr uint32_t kKvHeads = 2u;
        const uint32_t vecs = kPages * kPageTokens * kKvHeads;

        std::vector<bf16_t> h_k(kRows * kKvHeads * 256u);
        std::vector<bf16_t> h_v(kRows * kKvHeads * 256u);
        for (uint32_t r = 0u; r < kRows; ++r) {
            for (uint32_t h = 0u; h < kKvHeads; ++h) {
                for (uint32_t d = 0u; d < 256u; ++d) {
                    float kv = deterministic_value((r * 7u + h) * 311u + d);
                    float vv = deterministic_value((r * 13u + h) * 353u + d);
                    // 異常外れ値を先頭グループへ入れて Sink-16 と MidRise16 の双方を刺激
                    if (r == 0u && d < 32u) {
                        kv *= 18.0f;
                        vv *= 14.0f;
                    }
                    if (r == 1 || r == 17) {
                        kv = d == 0 ? std::numeric_limits<float>::quiet_NaN() : 0.f;
                        vv = d == 1 ? std::numeric_limits<float>::infinity() : 0.f;
                    }
                    h_k[(r * kKvHeads + h) * 256u + d] = make_bf16(kv);
                    h_v[(r * kKvHeads + h) * 256u + d] = make_bf16(vv);
                }
            }
        }
        std::vector<uint32_t> h_slots(kRows, 0u);
        std::vector<uint32_t> h_pos(kRows);
        for (uint32_t r = 0u; r < kRows; ++r) h_pos[r] = r;
        std::vector<uint32_t> h_bt = {0u, 1u};
        std::vector<uint32_t> h_page_sink_ids = {0u, 0xFFFFFFFFu};

        bf16_t* d_kin = nullptr;
        bf16_t* d_vin = nullptr;
        bf16_t* d_kout = nullptr;
        bf16_t* d_vout = nullptr;
        uint32_t* d_slots = nullptr;
        uint32_t* d_pos = nullptr;
        uint32_t* d_bt = nullptr;
        uint8_t* d_kpool = nullptr;
        uint8_t* d_vpool = nullptr;
        uint16_t* d_ksink = nullptr;
        uint16_t* d_vsink = nullptr;
        uint32_t* d_psid = nullptr;

        const std::size_t k_bytes = vecs * rotg4_k_slot_bytes(fmt);
        const std::size_t v_bytes = vecs * rotg4_v_slot_bytes(fmt);
        const std::size_t sink_elems = 1u * 16u * kKvHeads * 256u;

        bool ok =
            hip_ok(hipMalloc(&d_kin, h_k.size() * sizeof(bf16_t)), "malloc kin") &&
            hip_ok(hipMalloc(&d_vin, h_v.size() * sizeof(bf16_t)), "malloc vin") &&
            hip_ok(hipMalloc(&d_kout, vecs * 256u * sizeof(bf16_t)), "malloc kout") &&
            hip_ok(hipMalloc(&d_vout, vecs * 256u * sizeof(bf16_t)), "malloc vout") &&
            hip_ok(hipMalloc(&d_slots, kRows * sizeof(uint32_t)), "malloc slots") &&
            hip_ok(hipMalloc(&d_pos, kRows * sizeof(uint32_t)), "malloc pos") &&
            hip_ok(hipMalloc(&d_bt, 2u * sizeof(uint32_t)), "malloc bt") &&
            hip_ok(hipMalloc(&d_kpool, k_bytes), "malloc kpool") &&
            hip_ok(hipMalloc(&d_vpool, v_bytes), "malloc vpool") &&
            hip_ok(hipMemset(d_kpool, 0, k_bytes), "memset kp") &&
            hip_ok(hipMemset(d_vpool, 0, v_bytes), "memset vp") &&
            hip_ok(hipMemcpy(d_kin, h_k.data(), h_k.size() * sizeof(bf16_t), hipMemcpyHostToDevice), "h2d kin") &&
            hip_ok(hipMemcpy(d_vin, h_v.data(), h_v.size() * sizeof(bf16_t), hipMemcpyHostToDevice), "h2d vin") &&
            hip_ok(hipMemcpy(d_slots, h_slots.data(), kRows * sizeof(uint32_t), hipMemcpyHostToDevice), "h2d slots") &&
            hip_ok(hipMemcpy(d_pos, h_pos.data(), kRows * sizeof(uint32_t), hipMemcpyHostToDevice), "h2d pos") &&
            hip_ok(hipMemcpy(d_bt, h_bt.data(), 2u * sizeof(uint32_t), hipMemcpyHostToDevice), "h2d bt");
        if (fmt.sink_tokens > 0u) {
            ok = ok &&
                hip_ok(hipMalloc(&d_ksink, sink_elems * sizeof(uint16_t)), "malloc ksink") &&
                hip_ok(hipMalloc(&d_vsink, sink_elems * sizeof(uint16_t)), "malloc vsink") &&
                hip_ok(hipMalloc(&d_psid, kPages * sizeof(uint32_t)), "malloc psid") &&
                hip_ok(hipMemcpy(d_psid, h_page_sink_ids.data(), kPages * sizeof(uint32_t), hipMemcpyHostToDevice), "h2d psid");
        }
        if (ok) {
            shelf::kernel::KvAppendCommonArgs ca{};
            ca.k_input = d_kin;
            ca.v_input = d_vin;
            ca.k_row_stride = kKvHeads * 256u;
            ca.v_row_stride = kKvHeads * 256u;
            ca.row_sequence_slots = d_slots;
            ca.row_positions = d_pos;
            ca.block_tables = d_bt;
            ca.block_table_stride = 2u;
            ca.max_sequences = 1u;
            ca.rows = kRows;
            ca.layer = 0u;
            ca.page_tokens = kPageTokens;
            ca.num_pages = kPages;
            ca.num_attention_layers = 1u;
            ca.kv_heads = kKvHeads;
            ca.head_dim = 256u;
            ca.elems_per_token = kKvHeads * 256u;
            ca.elems_per_page = kPageTokens * ca.elems_per_token;
            ca.elems_per_layer = kPages * ca.elems_per_page;

            ok = hip_ok(shelf::kernel::launch_kv_append_rotg4(
                            ca, d_kpool, d_vpool, d_ksink, d_vsink, d_psid,
                            fmt.sink_tokens > 0u ? 1u : 0u,
                            fmt.sink_tokens > 0u ? 16u : 0u, fmt, nullptr),
                        "launch_kv_append_rotg4") &&
                 hip_ok(shelf::kernel::launch_rotg4_kv_dequant(
                            d_kpool, d_vpool, d_ksink, d_vsink, d_psid,
                            fmt.sink_tokens > 0u ? 1u : 0u,
                            fmt.sink_tokens > 0u ? 16u : 0u,
                            d_kout, d_vout, fmt, 0u, kPages, kPageTokens, kKvHeads, nullptr),
                        "launch_rotg4_kv_dequant") &&
                 hip_ok(hipDeviceSynchronize(), "sync append+dequant");
            if (ok) {
                std::vector<uint8_t> packed_k(k_bytes), packed_v(v_bytes);
                check(hipMemcpy(packed_k.data(), d_kpool, k_bytes, hipMemcpyDeviceToHost) == hipSuccess &&
                      hipMemcpy(packed_v.data(), d_vpool, v_bytes, hipMemcpyDeviceToHost) == hipSuccess,
                      "download packed vectors");
                for (unsigned r = 0; r < kRows; ++r) {
                    if (r == 1 || r == 17) continue;
                    for (unsigned h = 0; h < kKvHeads; ++h) {
                        const unsigned i = r * kKvHeads + h;
                        check(matches_rotg4_reference(h_k.data() + i * 256,
                                  packed_k.data() + i * rotg4_k_slot_bytes(fmt), fmt.k_bits, 11),
                              "packed K matches scalar encoder");
                        check(matches_rotg4_reference(h_v.data() + i * 256,
                                  packed_v.data() + i * rotg4_v_slot_bytes(fmt), 4, 29),
                              "packed V matches scalar encoder");
                    }
                }
                std::vector<bf16_t> dec_k(vecs * 256u), dec_v(vecs * 256u);
                ok = hip_ok(hipMemcpy(dec_k.data(), d_kout, vecs * 256u * sizeof(bf16_t), hipMemcpyDeviceToHost), "d2h dec_k") &&
                     hip_ok(hipMemcpy(dec_v.data(), d_vout, vecs * 256u * sizeof(bf16_t), hipMemcpyDeviceToHost), "d2h dec_v");
                if (ok) {
                    for (uint32_t r = 0u; r < kRows; ++r) {
                        std::vector<float> ref_k(256u), out_k(256u), ref_v(256u), out_v(256u);
                        for (uint32_t d = 0u; d < 256u; ++d) {
                            ref_k[d] = bf16_to_f32(h_k[r * kKvHeads * 256u + d]);
                            out_k[d] = bf16_to_f32(dec_k[r * kKvHeads * 256u + d]);
                            ref_v[d] = bf16_to_f32(h_v[r * kKvHeads * 256u + d]);
                            out_v[d] = bf16_to_f32(dec_v[r * kKvHeads * 256u + d]);
                        }
                        if (r == 1 || r == 17) {
                            const auto zero = [](float x) { return x == 0.f; };
                            check(std::all_of(out_k.begin(), out_k.end(), zero) &&
                                  std::all_of(out_v.begin(), out_v.end(), zero), "nonfinite and zero KV roundtrip");
                            continue;
                        }
                        const double ck = cosine_similarity(ref_k, out_k);
                        const double cv = cosine_similarity(ref_v, out_v);
                        if (fmt.sink_tokens > 0u && r < 16u) {
                            check(ck > 0.9999 && cv > 0.9999, "sink16 dequant cosine > 0.9999");
                        } else {
                            check(ck > (fmt.k_bits == 5u ? 0.992 : 0.985), "rotg4 K cosine");
                            check(cv > 0.985, "rotg4 V cosine");
                        }
                    }
                }
            }
        }
        (void)hipFree(d_kin);
        (void)hipFree(d_vin);
        (void)hipFree(d_kout);
        (void)hipFree(d_vout);
        (void)hipFree(d_slots);
        (void)hipFree(d_pos);
        (void)hipFree(d_bt);
        (void)hipFree(d_kpool);
        (void)hipFree(d_vpool);
        (void)hipFree(d_ksink);
        (void)hipFree(d_vsink);
        (void)hipFree(d_psid);
    }
}

void run_attention_parity_tests() {
    struct CaseCfg {
        RotG4KVCacheFormat fmt;
        uint32_t q_heads;
        uint32_t kv_heads;
        uint32_t context_tokens;
        uint32_t query_rows;
        uint32_t splits;
        bool use_prefill;
        bool use_verify_tile;
        bool use_tree;
        bool use_qsa;
        bool test_hip_graph;
        const char* label;
        bool reference_qsa = false;
        uint32_t head_dim = 256u;
        uint32_t sliding_window = 0u;
    };

    const CaseCfg cases[] = {
        {{5, 4, 16}, 24u, 2u, 45u, 2u, 1u, false, false, false, true, false, "QSA reader direct", true},
        {{4, 4, 16}, 24u, 4u, 45u, 2u, 4u, false, false, false, true, false, "QSA reader split", true},
        {{5, 4, 16}, 24u, 2u, 48u, 6u, 1u, false, false, true, true, false, "masked tree k5v4"},
        {{4, 4, 16}, 24u, 4u, 48u, 1u, 4u, false, false, false, false, true,  "decode k4v4 s16 + graph"},
        {{5, 4, 16}, 24u, 4u, 48u, 1u, 8u, false, false, false, false, false, "decode k5v4 s16"},
        {{4, 4, 16}, 12u, 2u, 64u, 4u, 4u, false, false, false, false, false, "decode tp2 12/2 multi-row"},
        {{4, 4, 16}, 24u, 4u, 48u, 6u, 4u, false, false, true,  false, false, "tree verify multi-split"},
        {{4, 4, 16}, 24u, 4u, 48u, 2u, 4u, false, false, false, true,  false, "qsa sparse rotg4"},
        {{4, 4, 16}, 24u, 4u, 48u, 48u, 1u, true, false, false, false, false, "prefill splitkv + direct"},
        {{4, 4, 16}, 16u, 2u, 77u, 77u, 1u, true, false, false, false, false, "prefill splitkv hd256 nonaligned rows=77"},
        {{4, 4, 16}, 12u, 4u, 145u, 77u, 1u, true, false, false, false, false, "prefill splitkv hd256 prefix=68 rows=77 odd-gqa"},
        {{4, 4, 16}, 4u, 2u, 2047u, 65u, 1u, true, false, false, false, false, "prefill splitkv tail 2047"},
        {{4, 4, 16}, 4u, 2u, 2048u, 65u, 1u, true, false, false, false, false, "prefill splitkv full block"},
        {{4, 4, 16}, 4u, 2u, 2049u, 65u, 1u, true, false, false, true, false, "prefill splitkv masked tail 1"},
        {{4, 4, 16}, 4u, 2u, 2115u, 77u, 1u, true, false, false, false, false, "prefill splitkv hd256 multiblock cross-2048"},
        {{4, 4, 16}, 16u, 2u, 96u, 65u, 1u, true, false, false, true, false, "prefill splitkv hd256 qsa masked rows=65"},
        {{4, 4, 16}, 24u, 2u, 48u, 6u, 4u, false, true, false, false, false, "paged verify 24/2 k4v4 rows=6"},
        {{5, 4, 16}, 24u, 2u, 48u, 12u, 4u, false, true, false, false, false, "paged verify 24/2 k5v4 rows=12"},
        {{4, 4, 16}, 24u, 4u, 48u, 6u, 4u, false, true,  false, false, false, "paged verify k4v4 rows=6"},
        {{5, 4, 16}, 24u, 4u, 48u, 12u, 4u, false, true, false, false, false, "paged verify k5v4 rows=12"},
        {{5, 4, 16}, 32u, 2u, 2064u, 1u, 64u, false, false, false, false, true,  "decode d128 k5v4 s64 + graph", false, 128u, 0u},
        {{5, 4, 16}, 32u, 2u, 4113u, 1u, 128u, false, false, false, false, false, "decode d128 k5v4 s128 tail", false, 128u, 0u},
        {{4, 4, 16}, 32u, 2u, 4113u, 1u, 128u, false, false, false, false, false, "decode d128 k4v4 s128 tail", false, 128u, 0u},
        {{5, 4, 16}, 32u, 2u, 4113u, 1u, 32u, false, false, false, false, false, "decode d128 k5v4 swa2048", false, 128u, 2048u},
        {{5, 4, 16}, 32u, 2u, 520u, 4u, 32u, false, false, false, false, false, "decode d128 k5v4 rows=4", false, 128u, 0u},
        {{5, 4, 16}, 32u, 2u, 2064u, 4u, 64u, false, true,  false, false, false, "paged verify d128 k5v4 rows=4 s64", false, 128u, 0u},
        {{5, 4, 16}, 32u, 2u, 2064u, 5u, 128u, false, true,  false, false, false, "paged verify d128 k5v4 rows=5 s128", false, 128u, 0u},
        {{5, 4, 16}, 32u, 2u, 4113u, 8u, 128u, false, true,  false, false, false, "paged verify d128 k5v4 rows=8 swa2048", false, 128u, 2048u},
        {{4, 4, 16}, 32u, 2u, 520u, 12u, 16u, false, true,  false, false, false, "paged verify d128 k4v4 rows=12 s16", false, 128u, 0u},
        {{5, 4, 16}, 8u,  2u, 530u, 1u,  32u,  false, false, false, false, false, "decode d128 k5v4 q8/kv2", false, 128u, 0u},
        {{5, 4, 16}, 32u, 2u, 17u,  1u,  128u, false, false, false, false, false, "decode d128 k5v4 vis17 s128", false, 128u, 0u},
        {{5, 4, 16}, 32u, 2u, 1u,   1u,  16u,  false, false, false, false, false, "decode d128 k5v4 vis1 s16", false, 128u, 0u},
        {{4, 4, 16}, 32u, 2u, 520u, 2u,  64u,  false, true,  false, false, false, "paged verify d128 k4v4 rows=2 s64", false, 128u, 0u},
    };

    for (const auto& tc : cases) {
        constexpr uint32_t kPageTokens = 16u;
        constexpr uint32_t kLayers = 2u;
        constexpr uint32_t kTargetLayer = 1u;
        const uint32_t hd = tc.head_dim;
        const uint32_t num_pages = (tc.context_tokens + tc.query_rows + kPageTokens - 1u) / kPageTokens + 2u;
        const uint32_t kv_dim = tc.kv_heads * hd;
        const uint32_t q_dim = tc.q_heads * hd;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

        const uint32_t total_kv_tok = tc.context_tokens;
        std::vector<bf16_t> h_k(total_kv_tok * kv_dim);
        std::vector<bf16_t> h_v(total_kv_tok * kv_dim);
        for (uint32_t t = 0u; t < total_kv_tok; ++t) {
            for (uint32_t d = 0u; d < kv_dim; ++d) {
                float kv = deterministic_value(t * 977u + d * 13u + 1u);
                float vv = deterministic_value(t * 1009u + d * 17u + 3u);
                if (t == 0u && tc.fmt.sink_tokens > 0u) {
                    kv *= 8.0f;
                    vv *= 6.0f;
                }
                h_k[t * kv_dim + d] = make_bf16(kv);
                h_v[t * kv_dim + d] = make_bf16(vv);
            }
        }
        std::vector<bf16_t> h_q(tc.query_rows * q_dim);
        for (uint32_t r = 0u; r < tc.query_rows; ++r) {
            for (uint32_t d = 0u; d < q_dim; ++d) {
                h_q[r * q_dim + d] = make_bf16(deterministic_value((r + 100u) * 613u + d));
            }
        }

        std::vector<uint32_t> h_bt(num_pages);
        for (uint32_t i = 0u; i < num_pages; ++i) h_bt[i] = (i * 3u + 1u) % num_pages;
        // 全射にして一意物理ページを保証
        for (uint32_t i = 0u; i < num_pages; ++i) h_bt[i] = num_pages - 1u - i;

        std::vector<uint32_t> h_page_sink_ids(num_pages, 0xFFFFFFFFu);
        const uint32_t sink_slots = tc.fmt.sink_tokens > 0u ? 1u : 0u;
        const uint32_t sink_slot_tokens = tc.fmt.sink_tokens > 0u ? kPageTokens : 0u;
        if (sink_slots > 0u) h_page_sink_ids[h_bt[0]] = 0u;

        std::vector<uint32_t> h_slots(std::max(tc.query_rows, total_kv_tok), 0u);
        std::vector<uint32_t> h_kv_pos(total_kv_tok);
        for (uint32_t t = 0u; t < total_kv_tok; ++t) h_kv_pos[t] = t;

        std::vector<uint32_t> h_row_pos(tc.query_rows);
        if (tc.use_prefill) {
            const uint32_t base_pos = total_kv_tok - tc.query_rows;
            for (uint32_t r = 0u; r < tc.query_rows; ++r) h_row_pos[r] = base_pos + r;
        } else if (tc.use_verify_tile) {
            const uint32_t base_pos = total_kv_tok - tc.query_rows;
            for (uint32_t r = 0u; r < tc.query_rows; ++r) h_row_pos[r] = base_pos + r;
        } else {
            for (uint32_t r = 0u; r < tc.query_rows; ++r) h_row_pos[r] = total_kv_tok - 1u;
        }

        // Tree metadata
        const uint32_t committed_end = tc.use_tree ? (total_kv_tok - 6u) : 0u;
        std::vector<uint32_t> h_tree_off(tc.query_rows + 1u, 0u);
        std::vector<uint32_t> h_tree_anc;
        if (tc.use_tree) {
            for (uint32_t r = 0u; r < tc.query_rows; ++r) {
                h_tree_off[r] = static_cast<uint32_t>(h_tree_anc.size());
                for (uint32_t a = 0u; a <= r; ++a)
                    if (a == 0u || a == r || a % 2u == 0u) h_tree_anc.push_back(committed_end + a);
            }
            h_tree_off[tc.query_rows] = static_cast<uint32_t>(h_tree_anc.size());
        }

        // QSA mask (block size = 4, alternate blocks visible)
        const uint32_t mask_blocks = (total_kv_tok + 3u) / 4u;
        const uint32_t mask_stride = ((mask_blocks + 31u) / 32u) * 4u;
        std::vector<uint8_t> h_mask(tc.query_rows * mask_stride, 0u);
        if (tc.use_qsa) {
            for (uint32_t r = 0u; r < tc.query_rows; ++r) {
                for (uint32_t b = 0u; b < mask_blocks; ++b) {
                    if ((b % 2u) == 0u || b == 0u)
                        h_mask[r * mask_stride + (b >> 3u)] |= static_cast<uint8_t>(1u << (b & 7u));
                }
            }
        }

        // CPU FP64 Exact Reference
        const uint32_t q_per_kv = tc.q_heads / tc.kv_heads;
        std::vector<float> ref_out(tc.query_rows * q_dim, 0.0f);
        for (uint32_t r = 0u; r < tc.query_rows; ++r) {
            std::vector<uint32_t> vis_pos;
            if (tc.use_tree) {
                for (uint32_t k = 0u; k < committed_end; ++k) vis_pos.push_back(k);
                for (uint32_t idx = h_tree_off[r]; idx < h_tree_off[r + 1u]; ++idx)
                    vis_pos.push_back(h_tree_anc[idx]);
            } else {
                const uint32_t vis = h_row_pos[r] + 1u;
                const uint32_t start =
                    (tc.sliding_window != 0u && vis > tc.sliding_window) ? (vis - tc.sliding_window) : 0u;
                for (uint32_t k = start; k < vis; ++k) vis_pos.push_back(k);
            }
            if (tc.use_qsa) {
                std::erase_if(vis_pos, [&](uint32_t pos) {
                    const uint32_t b = pos >> 2u;
                    return ((h_mask[r * mask_stride + (b >> 3u)] >> (b & 7u)) & 1u) == 0u;
                });
            }
            for (uint32_t qh = 0u; qh < tc.q_heads; ++qh) {
                const uint32_t kvh = qh / q_per_kv;
                std::vector<double> sc(vis_pos.size(), 0.0);
                double mx = -1e300;
                for (std::size_t ti = 0; ti < vis_pos.size(); ++ti) {
                    const uint32_t p = vis_pos[ti];
                    double acc = 0.0;
                    for (uint32_t d = 0u; d < hd; ++d) {
                        acc += static_cast<double>(bf16_to_f32(h_q[r * q_dim + qh * hd + d])) *
                               static_cast<double>(bf16_to_f32(h_k[p * kv_dim + kvh * hd + d]));
                    }
                    acc *= scale;
                    sc[ti] = acc;
                    mx = std::max(mx, acc);
                }
                double sm = 0.0;
                std::vector<double> o(hd, 0.0);
                for (std::size_t ti = 0; ti < vis_pos.size(); ++ti) {
                    const double w = std::exp(sc[ti] - mx);
                    sm += w;
                    const uint32_t p = vis_pos[ti];
                    for (uint32_t d = 0u; d < hd; ++d)
                        o[d] += w * static_cast<double>(bf16_to_f32(h_v[p * kv_dim + kvh * hd + d]));
                }
                for (uint32_t d = 0u; d < hd; ++d)
                    ref_out[r * q_dim + qh * hd + d] = static_cast<float>(o[d] / sm);
            }
        }

        // Device buffers & run
        bf16_t *d_kin = nullptr, *d_vin = nullptr, *d_q = nullptr;
        uint8_t *d_kpool = nullptr, *d_vpool = nullptr, *d_mask = nullptr;
        uint16_t *d_ksink = nullptr, *d_vsink = nullptr;
        uint32_t *d_slots = nullptr, *d_kvpos = nullptr, *d_rowpos = nullptr, *d_bt = nullptr, *d_psid = nullptr;
        uint32_t *d_tree_off = nullptr, *d_tree_anc = nullptr;
        float *d_out = nullptr, *d_partials = nullptr;

        const std::size_t vecs = static_cast<std::size_t>(kLayers) * num_pages * kPageTokens * tc.kv_heads;
        const std::size_t k_bytes = vecs * rotg4_k_slot_bytes(tc.fmt, hd);
        const std::size_t v_bytes = vecs * rotg4_v_slot_bytes(tc.fmt, hd);
        const std::size_t sink_elems =
            static_cast<std::size_t>(kLayers) * std::max(1u, sink_slots) * kPageTokens * tc.kv_heads * hd;
        const std::size_t partials_bytes = tc.use_verify_tile
            ? paged_verify_workspace_bytes(tc.query_rows, tc.q_heads, tc.splits, KVCacheDType::ROTG4, hd)
            : (tc.use_prefill
                ? rotg4_prefill_splitkv_scratch_bytes(tc.query_rows, tc.q_heads, tc.kv_heads, hd)
                : static_cast<std::size_t>(tc.query_rows) * tc.q_heads * tc.splits * (hd + 2u) * sizeof(float));

        bool ok =
            hip_ok(hipMalloc(&d_kin, h_k.size() * sizeof(bf16_t)), "m kin") &&
            hip_ok(hipMalloc(&d_vin, h_v.size() * sizeof(bf16_t)), "m vin") &&
            hip_ok(hipMalloc(&d_q, h_q.size() * sizeof(bf16_t)), "m q") &&
            hip_ok(hipMalloc(&d_kpool, k_bytes), "m kpool") &&
            hip_ok(hipMalloc(&d_vpool, v_bytes), "m vpool") &&
            hip_ok(hipMalloc(&d_ksink, sink_elems * sizeof(uint16_t)), "m ksink") &&
            hip_ok(hipMalloc(&d_vsink, sink_elems * sizeof(uint16_t)), "m vsink") &&
            hip_ok(hipMalloc(&d_slots, h_slots.size() * sizeof(uint32_t)), "m slots") &&
            hip_ok(hipMalloc(&d_kvpos, h_kv_pos.size() * sizeof(uint32_t)), "m kvpos") &&
            hip_ok(hipMalloc(&d_rowpos, h_row_pos.size() * sizeof(uint32_t)), "m rowpos") &&
            hip_ok(hipMalloc(&d_bt, h_bt.size() * sizeof(uint32_t)), "m bt") &&
            hip_ok(hipMalloc(&d_psid, h_page_sink_ids.size() * sizeof(uint32_t)), "m psid") &&
            hip_ok(hipMalloc(&d_out, tc.query_rows * q_dim * sizeof(float)), "m out") &&
            hip_ok(hipMalloc(&d_partials, partials_bytes), "m partials") &&
            hip_ok(hipMemcpy(d_kin, h_k.data(), h_k.size() * sizeof(bf16_t), hipMemcpyHostToDevice), "cp kin") &&
            hip_ok(hipMemcpy(d_vin, h_v.data(), h_v.size() * sizeof(bf16_t), hipMemcpyHostToDevice), "cp vin") &&
            hip_ok(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(bf16_t), hipMemcpyHostToDevice), "cp q") &&
            hip_ok(hipMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(uint32_t), hipMemcpyHostToDevice), "cp slots") &&
            hip_ok(hipMemcpy(d_kvpos, h_kv_pos.data(), h_kv_pos.size() * sizeof(uint32_t), hipMemcpyHostToDevice), "cp kvpos") &&
            hip_ok(hipMemcpy(d_rowpos, h_row_pos.data(), h_row_pos.size() * sizeof(uint32_t), hipMemcpyHostToDevice), "cp rowpos") &&
            hip_ok(hipMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(uint32_t), hipMemcpyHostToDevice), "cp bt") &&
            hip_ok(hipMemcpy(d_psid, h_page_sink_ids.data(), h_page_sink_ids.size() * sizeof(uint32_t), hipMemcpyHostToDevice), "cp psid");

        if (ok && tc.use_tree) {
            ok = hip_ok(hipMalloc(&d_tree_off, h_tree_off.size() * sizeof(uint32_t)), "m toff") &&
                 hip_ok(hipMalloc(&d_tree_anc, h_tree_anc.size() * sizeof(uint32_t)), "m tanc") &&
                 hip_ok(hipMemcpy(d_tree_off, h_tree_off.data(), h_tree_off.size() * sizeof(uint32_t), hipMemcpyHostToDevice), "cp toff") &&
                 hip_ok(hipMemcpy(d_tree_anc, h_tree_anc.data(), h_tree_anc.size() * sizeof(uint32_t), hipMemcpyHostToDevice), "cp tanc");
        }
        if (ok && tc.use_qsa) {
            ok = hip_ok(hipMalloc(&d_mask, h_mask.size()), "m mask") &&
                 hip_ok(hipMemcpy(d_mask, h_mask.data(), h_mask.size(), hipMemcpyHostToDevice), "cp mask");
        }

        if (ok) {
            shelf::kernel::KvAppendCommonArgs ca{};
            ca.k_input = d_kin;
            ca.v_input = d_vin;
            ca.k_row_stride = kv_dim;
            ca.v_row_stride = kv_dim;
            ca.row_sequence_slots = d_slots;
            ca.row_positions = d_kvpos;
            ca.block_tables = d_bt;
            ca.block_table_stride = num_pages;
            ca.max_sequences = 1u;
            ca.rows = total_kv_tok;
            ca.layer = kTargetLayer;
            ca.page_tokens = kPageTokens;
            ca.num_pages = num_pages;
            ca.num_attention_layers = kLayers;
            ca.kv_heads = tc.kv_heads;
            ca.head_dim = hd;
            ca.elems_per_token = kv_dim;
            ca.elems_per_page = kPageTokens * kv_dim;
            ca.elems_per_layer = num_pages * ca.elems_per_page;

            PagedAttentionCommonArgs pa{};
            pa.q = d_q;
            pa.output = d_out;
            pa.output_dtype = PagedAttentionOutputDType::F32;
            pa.q_row_stride = q_dim;
            pa.output_row_stride = q_dim;
            pa.row_sequence_slots = d_slots;
            pa.row_positions = d_rowpos;
            pa.tree_anc_offsets = d_tree_off;
            pa.tree_anc_positions = d_tree_anc;
            pa.tree_committed_end = committed_end;
            pa.block_tables = d_bt;
            pa.block_table_stride = num_pages;
            pa.max_sequences = 1u;
            pa.rows = tc.query_rows;
            pa.layer = kTargetLayer;
            pa.page_tokens = kPageTokens;
            pa.num_pages = num_pages;
            pa.num_attention_layers = kLayers;
            pa.q_heads = tc.q_heads;
            pa.kv_heads = tc.kv_heads;
            pa.head_dim = hd;
            pa.sliding_window = tc.sliding_window;
            pa.elems_per_token = kv_dim;
            pa.elems_per_page = kPageTokens * kv_dim;
            pa.elems_per_layer = num_pages * pa.elems_per_page;
            pa.scale = scale;
            pa.block_mask = d_mask;
            pa.mask_stride = mask_stride;
            pa.mask_blocks = mask_blocks;
            pa.mask_block_shift = 2u;

            ok = hip_ok(shelf::kernel::launch_kv_append_rotg4(
                            ca, d_kpool, d_vpool, d_ksink, d_vsink, d_psid,
                            sink_slots, sink_slot_tokens, tc.fmt, nullptr),
                        tc.label);
            if (ok) {
                if (tc.use_verify_tile) {
                    PagedVerifyCache vc{};
                    vc.k = d_kpool;
                    vc.v = d_vpool;
                    vc.k_sink = d_ksink;
                    vc.v_sink = d_vsink;
                    vc.page_sink_ids = d_psid;
                    vc.sink_slots = sink_slots;
                    vc.sink_slot_tokens = sink_slot_tokens;
                    vc.format = tc.fmt;
                    ok = hip_ok(shelf::kernel::launch_paged_verify_split(
                                    pa, KVCacheDType::ROTG4, vc, d_partials, tc.splits, nullptr),
                                "verify split") &&
                         hip_ok(shelf::kernel::launch_paged_verify_reduce(
                                    pa, KVCacheDType::ROTG4, d_partials, tc.splits, nullptr),
                                "verify reduce");
                } else if (tc.use_prefill) {
                    const auto reject_invalid = [&](const auto& args, uint32_t visible, const char* label) {
                        check(shelf::kernel::launch_attention_paged_prefill_rotg4_splitkv(
                                  args, d_kpool, d_vpool, d_ksink, d_vsink, d_psid, sink_slots,
                                  sink_slot_tokens, tc.fmt, d_partials, 0u, visible,
                                  nullptr) == hipErrorInvalidValue, label);
                    };
                    reject_invalid(pa, 0u, "reject zero splitkv length");
                    reject_invalid(pa, pa.block_table_stride * pa.page_tokens + 1u,
                                   "reject splitkv length beyond block table");
                    auto oversized = pa;
                    oversized.block_table_stride = UINT32_MAX;
                    constexpr uint32_t block = shelf::kernel::kRotG4PrefillKvBlockTokens;
                    reject_invalid(oversized, UINT32_MAX - block + 2u, "reject splitkv block rounding overflow");
                    reject_invalid(oversized, UINT32_MAX, "reject maximum splitkv length");
                    oversized.q_heads = oversized.kv_heads = UINT32_MAX / block + 1u;
                    reject_invalid(oversized, 1u, "reject splitkv grid overflow");
                    ok = hip_ok(hipMemset(d_partials, 0xff, partials_bytes), "poison splitkv scratch") &&
                         hip_ok(shelf::kernel::launch_attention_paged_prefill_rotg4_splitkv(
                                    pa, d_kpool, d_vpool, d_ksink, d_vsink, d_psid,
                                    sink_slots, sink_slot_tokens, tc.fmt, d_partials,
                                    partials_bytes, total_kv_tok, nullptr),
                                "prefill splitkv") &&
                         hip_ok(hipDeviceSynchronize(), "sync splitkv");
                    if (ok) {
                        std::vector<float> got1(ref_out.size());
                        ok = hip_ok(hipMemcpy(got1.data(), d_out, got1.size() * sizeof(float), hipMemcpyDeviceToHost), "d2h prefill splitkv");
                        if (ok) check(cosine_similarity(ref_out, got1) > 0.996, "prefill splitkv cosine");
                    }
                    ok = ok && hip_ok(shelf::kernel::launch_attention_paged_prefill_rotg4(
                                          pa, d_kpool, d_vpool, d_ksink, d_vsink, d_psid,
                                          sink_slots, sink_slot_tokens, tc.fmt, nullptr),
                                      "prefill direct");
                } else if (tc.reference_qsa) {
                    ok = hip_ok(shelf::kernel::launch_qsa_sparse_attention_rotg4(
                        pa, d_kpool, d_vpool, d_ksink, d_vsink, d_psid,
                        sink_slots, sink_slot_tokens, tc.fmt, d_partials, tc.splits, nullptr, q_per_kv),
                        "QSA reference attention");
                    if (ok && tc.splits > 1u)
                        ok = hip_ok(shelf::kernel::launch_qsa_sparse_reduce(
                            pa, d_partials, tc.splits, nullptr, q_per_kv), "QSA reference reduce");
                } else if (tc.use_qsa) {
                    ok = hip_ok(shelf::kernel::launch_attention_paged_rotg4_qsa_split(
                                    pa, d_kpool, d_vpool, d_ksink, d_vsink, d_psid,
                                    sink_slots, sink_slot_tokens, tc.fmt, d_partials, tc.splits, nullptr),
                                "qsa split") &&
                         hip_ok(shelf::kernel::launch_attention_paged_rotg4_reduce(
                                    pa, d_partials, tc.splits, nullptr),
                                "qsa reduce");
                } else {
                    ok = hip_ok(shelf::kernel::launch_attention_paged_rotg4_split(
                                    pa, d_kpool, d_vpool, d_ksink, d_vsink, d_psid,
                                    sink_slots, sink_slot_tokens, tc.fmt, d_partials, tc.splits, nullptr),
                                "rotg4 split") &&
                         hip_ok(shelf::kernel::launch_attention_paged_rotg4_reduce(
                                    pa, d_partials, tc.splits, nullptr),
                                "rotg4 reduce");
                }
            }
            if (ok && hip_ok(hipDeviceSynchronize(), "attn sync")) {
                std::vector<float> got(ref_out.size());
                if (hip_ok(hipMemcpy(got.data(), d_out, got.size() * sizeof(float), hipMemcpyDeviceToHost), "d2h out")) {
                    const double cos_val = cosine_similarity(ref_out, got);
                    const double min_cos = tc.fmt.k_bits == 5u ? 0.996 : 0.995;
                    if (cos_val <= min_cos) {
                        std::printf("  [%s] cosine=%.6f (expected > %.3f)\n", tc.label, cos_val, min_cos);
                    }
                    check(cos_val > min_cos, tc.label);
                }
            }
            if (ok && tc.test_hip_graph) {
                hipStream_t cap_stream = nullptr;
                hipGraph_t graph = nullptr;
                hipGraphExec_t graph_exec = nullptr;
                if (hip_ok(hipStreamCreate(&cap_stream), "create cap stream") &&
                    hip_ok(hipStreamBeginCapture(cap_stream, hipStreamCaptureModeGlobal), "begin cap")) {
                    (void)shelf::kernel::launch_kv_append_rotg4(
                        ca, d_kpool, d_vpool, d_ksink, d_vsink, d_psid,
                        sink_slots, sink_slot_tokens, tc.fmt, cap_stream);
                    (void)shelf::kernel::launch_attention_paged_rotg4_split(
                        pa, d_kpool, d_vpool, d_ksink, d_vsink, d_psid,
                        sink_slots, sink_slot_tokens, tc.fmt, d_partials, tc.splits, cap_stream);
                    (void)shelf::kernel::launch_attention_paged_rotg4_reduce(
                        pa, d_partials, tc.splits, cap_stream);
                    if (hip_ok(hipStreamEndCapture(cap_stream, &graph), "end cap") &&
                        hip_ok(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), "inst graph")) {
                        std::vector<float> g1(ref_out.size()), g2(ref_out.size());
                        if (hip_ok(hipGraphLaunch(graph_exec, cap_stream), "graph launch 1") &&
                            hip_ok(hipStreamSynchronize(cap_stream), "graph sync 1") &&
                            hip_ok(hipMemcpy(g1.data(), d_out, g1.size() * sizeof(float), hipMemcpyDeviceToHost), "d2h g1") &&
                            hip_ok(hipGraphLaunch(graph_exec, cap_stream), "graph launch 2") &&
                            hip_ok(hipStreamSynchronize(cap_stream), "graph sync 2") &&
                            hip_ok(hipMemcpy(g2.data(), d_out, g2.size() * sizeof(float), hipMemcpyDeviceToHost), "d2h g2")) {
                            check(g1 == g2 && cosine_similarity(ref_out, g1) > 0.995, "hip graph capture+replay bit-exact");
                        }
                    }
                }
                if (graph_exec) (void)hipGraphExecDestroy(graph_exec);
                if (graph) (void)hipGraphDestroy(graph);
                if (cap_stream) (void)hipStreamDestroy(cap_stream);
            }
        }

        (void)hipFree(d_kin);
        (void)hipFree(d_vin);
        (void)hipFree(d_q);
        (void)hipFree(d_kpool);
        (void)hipFree(d_vpool);
        (void)hipFree(d_ksink);
        (void)hipFree(d_vsink);
        (void)hipFree(d_slots);
        (void)hipFree(d_kvpos);
        (void)hipFree(d_rowpos);
        (void)hipFree(d_bt);
        (void)hipFree(d_psid);
        (void)hipFree(d_tree_off);
        (void)hipFree(d_tree_anc);
        (void)hipFree(d_mask);
        (void)hipFree(d_out);
        (void)hipFree(d_partials);
    }
}

}  // namespace

int main() {
    run_cpu_contract_tests();
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count <= 0) {
        std::printf("SKIP: no HIP device\n");
        return failures == 0 ? 77 : 1;
    }
    run_wmma_layout_test();
    {
        auto arena_res = shelf::gpu::GpuArena::create(0, 64ull * 1024ull * 1024ull);
        check(arena_res.ok(), "sink recycle arena create");
        if (arena_res.ok()) {
            shelf::gpu::GpuArena arena = arena_res.release();
            const RotG4KVCacheFormat f4{4, 4, 16};
            auto pool_res = PagedKVPool::create(arena, 66u, 16u, 2u, 2u, 256u, KVCacheDType::ROTG4, f4);
            check(pool_res.ok(), "sink recycle pool create");
            if (pool_res.ok()) {
                PagedKVPool pool = pool_res.release();
                check(pool.bytes_per_page() ==
                          PagedKVPool::page_bytes(16u, 2u, 2u, 256u, KVCacheDType::ROTG4, f4),
                      "bytes_per_page matches page_bytes");
                check(pool.free_bytes() == 66u * pool.bytes_per_page() &&
                      pool.used_bytes() + pool.free_bytes() == pool.reserved_bytes(),
                      "fixed sink storage cannot fund packed pages");
                auto p0_res = pool.allocate();
                auto p1_res = pool.allocate();
                check(p0_res.ok() && p1_res.ok(), "sink recycle allocate");
                if (p0_res.ok() && p1_res.ok()) {
                    const shelf::state::PageId p0 = p0_res.value();
                    const shelf::state::PageId p1 = p1_res.value();
                    check(pool.ensure_sink_page(p0, nullptr).ok(), "ensure_sink_page p0");
                    check(pool.page_sink_slot(p0) != shelf::state::kInvalidSinkSlot, "p0 has sink slot");
                    std::vector<shelf::state::PageId> held;
                    for (uint32_t i = 1u; i < 64u; ++i) {
                        auto page = pool.allocate();
                        if (!page.ok()) break;
                        held.push_back(page.value());
                        check(pool.ensure_sink_page(page.value(), nullptr).ok() &&
                              pool.page_sink_slot(page.value()) == i, "unique sink slot");
                    }
                    check(held.size() == 63u &&
                          pool.ensure_sink_page(p1, nullptr).code() == shelf::Status::Code::insufficient_memory &&
                          pool.page_sink_slot(p1) == shelf::state::kInvalidSinkSlot, "sink exhaustion");
                    check(pool.attach(p0).ok() && pool.retain_cache(p0).ok(), "attach shared sink");
                    check(!pool.copy_page_from(p0, pool, p1, nullptr).ok(), "reject shared overwrite");
                    check(pool.release(p0).ok() && pool.release(p0).ok() && pool.page_sink_slot(p0) == 0u,
                          "cache retains shared sink");
                    check(pool.release_cache(p0).ok() && pool.release_many(held).ok(), "release cached sinks");
                    auto pinned = pool.adopt(p0);
                    check(pinned.ok() && pool.ensure_sink_page(p0, nullptr).ok(), "reuse sink after eviction");
                    check(pool.copy_page_from(p0, pool, p1, nullptr).ok() &&
                          pool.page_sink_slot(p0) == shelf::state::kInvalidSinkSlot, "replace active sink from packed page");
                    check(pool.ensure_sink_page(p0, nullptr).ok() && pool.release(p0).ok(), "release p0");
                    auto p0_reused_res = pool.allocate();
                    check(p0_reused_res.ok() && p0_reused_res.value() == p0, "reallocate LIFO p0");
                    if (p0_reused_res.ok()) {
                        const shelf::state::PageId p0r = p0_reused_res.value();
                        check(pool.copy_page_from(p0r, pool, p1, nullptr).ok(),
                              "copy_page_from non-sink p1 clears dirty device sink id");
                        uint32_t dev_sid = 0u;
                        const bool d2h_ok =
                            hip_ok(hipDeviceSynchronize(), "sink recycle sync") &&
                            hip_ok(hipMemcpy(&dev_sid, pool.d_page_sink_id().data<uint32_t>() + p0r,
                                             sizeof(uint32_t), hipMemcpyDeviceToHost),
                                   "d2h page_sink_id");
                        check(d2h_ok && dev_sid == shelf::state::kInvalidSinkSlot,
                              "recycled device page_sink_id cleared to invalid");
                        (void)pool.release(p0r);
                    }
                    (void)pool.release(p1);
                }
            }
            (void)arena.shutdown();
        }
    }
    run_append_dequant_and_sink_test();
    run_attention_parity_tests();
    if (failures != 0) {
        std::printf("test_kv_rotg4: FAILED (%d)\n", failures);
        return 1;
    }
    std::printf("test_kv_rotg4: ALL PASSED\n");
    return 0;
}
