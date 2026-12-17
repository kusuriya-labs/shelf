#include <shelf/quantization/codec/e4m3.h>
#include <shelf/quantization/mxfp8/mxfp8.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace shelf::quantization::mxfp8;
using namespace shelf::quantization::codec;

int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL: %s\n", msg.c_str());
    }
}

uint16_t f32_to_bf16_bits(float x) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((bits >> 16u) | 0x0040u);
    }
    const uint32_t lsb = (bits >> 16u) & 1u;
    return static_cast<uint16_t>((bits + 0x7fffu + lsb) >> 16u);
}

float bf16_bits_to_f32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

void test_e8m0_scales_and_rounding() {
    check(e8m0_decode_f32(127u) == 1.0f, "e8m0(127) == 1.0");
    check(e8m0_decode_f32(128u) == 2.0f, "e8m0(128) == 2.0");
    check(e8m0_decode_f32(126u) == 0.5f, "e8m0(126) == 0.5");
    check(e8m0_decode_f32(114u) == std::ldexp(1.0f, -13), "e8m0(114) == 2^-13");
    check(std::isnan(e8m0_decode_f32(kMxfp8E8m0NanByte)), "e8m0(255) is NaN");
    check(e8m0_decode_f32(0u) > 0.0f && e8m0_decode_f32(0u) < 1e-38f, "e8m0(0) == 2^-127");

    // Exact checkpoint scale check: amax=0.03931 -> ceil_pow2(0.03931 / 448) = 2^-13 (byte 114).
    const uint8_t b_ckpt = e8m0_scale_byte_from_amax(0.03931f);
    check(b_ckpt == 114u, "amax=0.03931 maps to UE8M0 114 (2^-13)");
    check(e8m0_decode_f32(b_ckpt) == std::ldexp(1.0f, -13), "decoded scale == 2^-13");

    // Exact power-of-2 boundary: amax = 448.0 * 2^k -> exact byte 127 + k.
    check(e8m0_scale_byte_from_amax(448.0f) == 127u, "amax=448 -> scale=1.0 (127)");
    check(e8m0_scale_byte_from_amax(224.0f) == 126u, "amax=224 -> scale=0.5 (126)");
    check(e8m0_scale_byte_from_amax(896.0f) == 128u, "amax=896 -> scale=2.0 (128)");
    check(e8m0_scale_byte_from_amax(0.0f) == 0u, "amax=0 -> scale byte 0");
    check(e8m0_scale_byte_from_amax(std::numeric_limits<float>::quiet_NaN()) == kMxfp8E8m0NanByte,
          "amax=NaN -> NaN byte");

    check(e8m0_from_f32_scale(std::ldexp(1.0f, -13)) == 114u, "from_f32(2^-13) == 114");
    check(e8m0_from_f32_scale(1.0f) == 127u, "from_f32(1.0) == 127");
    check(e8m0_from_f32_scale(1.1f) == 128u, "from_f32(1.1) ceils to 2.0 (128)");
    check(e8m0_from_f32_scale(0.0f) == 0u, "from_f32(0) == 0");
    check(e8m0_from_f32_scale(-1.0f) == 0u, "from_f32(-1) == 0");
}

void test_native_offset_bijection() {
    std::array<uint32_t, kMxfp8NativeBlockBytes> seen{};
    for (uint32_t r = 0u; r < kMxfp8NativeOutputTile; ++r) {
        for (uint32_t k = 0u; k < kMxfp8GroupElements; ++k) {
            const uint32_t off = mxfp8_native_offset(r, k);
            check(off < kMxfp8NativeBlockBytes, "mxfp8_native_offset within 512B");
            ++seen[off];
        }
    }
    for (uint32_t i = 0u; i < kMxfp8NativeBlockBytes; ++i) {
        check(seen[i] == 1u, "mxfp8_native_offset is a bijection at byte " + std::to_string(i));
    }
}

void test_bf16_roundtrip_and_row_ref_folding() {
    // 1. Uniform exponent blocks -> row_ref_exact must be true, and native dequant == canonical dequant.
    {
        const uint64_t n = 19u;
        const uint64_t k = 64u;
        const uint64_t kp = 64u;
        std::mt19937 rng(42u);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        std::vector<uint16_t> bf16(n * k);
        std::vector<float> orig(n * k);
        for (uint64_t r = 0u; r < n; ++r) {
            for (uint64_t c = 0u; c < k; ++c) {
                float v = dist(rng);
                // Keep same scale across blocks in each row to guarantee exact row_ref folding.
                if ((c % 32u) == 0u) v = 2.0f;
                bf16[r * k + c] = f32_to_bf16_bits(v);
                orig[r * k + c] = bf16_bits_to_f32(bf16[r * k + c]);
            }
        }
        std::vector<uint8_t> codes(n * kp), scales(n * (kp / 32u));
        bf16_to_mxfp8_g32(bf16.data(), k, n, k, kp, nullptr, 0u, codes.data(), scales.data());

        Mxfp8CanonicalView cv{1u, n, kp, codes.data(), codes.size(), scales.data(), scales.size()};
        check(cv.validate(), "canonical view valid");
        Mxfp8NativeHost nh;
        check(preshuffle_mxfp8_native(cv, nh), "preshuffle_mxfp8_native succeeded");
        check(nh.row_ref_exact, "uniform-scale rows achieve exact row_ref folding");

        std::vector<float> deq_can(n * kp), deq_nat(n * kp);
        dequantize_mxfp8_g32(codes.data(), scales.data(), n, kp, deq_can.data());
        dequantize_mxfp8_native(nh.view(), deq_nat.data());
        for (size_t i = 0u; i < deq_can.size(); ++i) {
            check(deq_can[i] == deq_nat[i], "exact folded native dequant matches canonical");
            const float rel = std::fabs(deq_can[i] - orig[i]) / std::max(1e-3f, std::fabs(orig[i]));
            check(rel <= 0.12f, "E4M3 quantization relative error bounded");
        }
    }

    // 2. Wide exponent spread across K blocks (1e-4 vs 100.0) -> row_ref_exact must be false,
    //    and native dequant still matches canonical bit-for-bit!
    {
        const uint64_t n = 17u;
        const uint64_t k = 96u;
        const uint64_t kp = 96u;
        std::vector<float> src(n * k, 0.0f);
        for (uint64_t r = 0u; r < n; ++r) {
            for (uint64_t c = 0u; c < 32u; ++c) src[r * k + c] = 1e-4f * (1.0f + 0.1f * static_cast<float>(c));
            for (uint64_t c = 32u; c < 64u; ++c) src[r * k + c] = 0.0f;
            for (uint64_t c = 64u; c < 96u; ++c) src[r * k + c] = 128.0f * (1.0f + 0.05f * static_cast<float>(c - 64u));
        }
        std::vector<uint8_t> codes(n * kp), scales(n * (kp / 32u));
        quantize_f32_to_mxfp8_g32(src.data(), k, n, k, kp, nullptr, 0u, codes.data(), scales.data());

        Mxfp8CanonicalView cv{1u, n, kp, codes.data(), codes.size(), scales.data(), scales.size()};
        Mxfp8NativeHost nh;
        check(preshuffle_mxfp8_native(cv, nh), "wide-spread preshuffle succeeded");
        check(!nh.row_ref_exact, "wide exponent spread disables row_ref_exact to protect accuracy");

        std::vector<float> deq_can(n * kp), deq_nat(n * kp);
        dequantize_mxfp8_g32(codes.data(), scales.data(), n, kp, deq_can.data());
        dequantize_mxfp8_native(nh.view(), deq_nat.data());
        for (size_t i = 0u; i < deq_can.size(); ++i) {
            check(deq_can[i] == deq_nat[i], "unfolded native dequant matches canonical bit-for-bit");
        }
    }

    // 3. Exact non-zero shift folding (shift=1 with normal E4M3 values): row_ref_exact == true & exact!
    {
        const uint64_t n = 16u;
        const uint64_t kp = 64u;
        std::vector<uint8_t> codes(n * kp, e4m3_encode_u8(16.0f));
        std::vector<uint8_t> scales(n * 2u, 127u);
        for (uint64_t r = 0u; r < n; ++r) {
            scales[r * 2u + 0u] = 126u;
            scales[r * 2u + 1u] = 127u;
        }
        Mxfp8CanonicalView cv{1u, n, kp, codes.data(), codes.size(), scales.data(), scales.size()};
        Mxfp8NativeHost nh;
        check(preshuffle_mxfp8_native(cv, nh), "shift-1 preshuffle succeeded");
        check(nh.row_ref_exact, "shift=1 on normal E4M3 codes folds losslessly");
        std::vector<float> deq_can(n * kp), deq_nat(n * kp);
        dequantize_mxfp8_g32(codes.data(), scales.data(), n, kp, deq_can.data());
        dequantize_mxfp8_native(nh.view(), deq_nat.data());
        for (size_t i = 0u; i < deq_can.size(); ++i) {
            check(deq_can[i] == deq_nat[i], "shift-1 folded dequant matches canonical exactly");
        }
    }
}

void test_edge_cases_and_precomputed_qscales() {
    // Non-aligned K=45 -> k_padded=64, N=13 -> native rows=16, zeros, subnormals, max E4M3.
    const uint64_t n = 13u;
    const uint64_t k = 45u;
    const uint64_t kp = 64u;
    std::vector<float> src(n * k, 0.0f);
    // Row 0: all zeros
    // Row 1: tiny subnormal values
    for (uint64_t c = 0u; c < k; ++c) src[1u * k + c] = 1e-20f * ((c & 1u) ? -1.0f : 1.0f);
    // Row 2: exact max E4M3 * 1.0 = +/-448.0
    for (uint64_t c = 0u; c < k; ++c) src[2u * k + c] = (c & 1u) ? -448.0f : 448.0f;
    // Rows 3..12: mixed values with negative zero
    for (uint64_t r = 3u; r < n; ++r) {
        for (uint64_t c = 0u; c < k; ++c) {
            src[r * k + c] = (c == 0u) ? -0.0f : static_cast<float>(static_cast<int>(c) - 22) * 0.05f;
        }
    }

    // Precomputed qscales: intentionally tiny on row 2 to verify safety max(qscale, amax_scale) prevents clipping.
    std::vector<float> qscales(n * 2u, std::ldexp(1.0f, -12));
    std::vector<uint8_t> codes(n * kp), scales(n * 2u);
    quantize_f32_to_mxfp8_g32(
        src.data(), k, n, k, kp, qscales.data(), 2u, codes.data(), scales.data());

    check(scales[2u * 2u + 0u] == 127u, "safety scale prevents clipping on max E4M3 row");
    Mxfp8CanonicalView cv{1u, n, kp, codes.data(), codes.size(), scales.data(), scales.size()};
    Mxfp8NativeHost nh;
    check(preshuffle_mxfp8_native(cv, nh), "non-aligned N=13 K=45 preshuffle valid");
    check(nh.rows == 16u && nh.n == 13u && nh.padded_k == 64u, "native padding N->16 K->64");

    std::vector<float> deq(n * kp, -1.0f);
    dequantize_mxfp8_native(nh.view(), deq.data());
    for (uint64_t c = 0u; c < kp; ++c) {
        check(deq[0u * kp + c] == 0.0f, "all-zero row stays zero");
    }
    for (uint64_t c = 0u; c < k; ++c) {
        const float expected = (c & 1u) ? -448.0f : 448.0f;
        check(deq[2u * kp + c] == expected, "max E4M3 +/-448.0 preserved exactly");
    }
    for (uint64_t r = 0u; r < n; ++r) {
        for (uint64_t c = k; c < kp; ++c) {
            check(deq[r * kp + c] == 0.0f, "K padding tail stays zero");
        }
    }

    // Invalid view rejection.
    Mxfp8CanonicalView bad = cv;
    bad.padded_k = 48u;
    check(!bad.validate(), "rejects non-multiple-of-32 padded_k");
    bad = cv;
    bad.codes = nullptr;
    check(!bad.validate(), "rejects null codes");
}

void test_matmul_parity_vs_fp32() {
    std::mt19937 rng(20261218u);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    struct Shape { uint64_t m, n, k; };
    const Shape shapes[] = {
        {1u, 64u, 128u},
        {3u, 37u, 96u},
        {17u, 48u, 160u},
        {33u, 32u, 77u},
    };
    for (const auto& s : shapes) {
        const uint64_t kp = (s.k + 31u) / 32u * 32u;
        std::vector<float> x(s.m * s.k);
        std::vector<uint16_t> w_bf16(s.n * s.k);
        std::vector<float> w_f32(s.n * s.k);
        for (auto& v : x) v = nd(rng);
        for (size_t i = 0u; i < w_bf16.size(); ++i) {
            w_bf16[i] = f32_to_bf16_bits(nd(rng));
            w_f32[i] = bf16_bits_to_f32(w_bf16[i]);
        }

        std::vector<uint8_t> codes(s.n * kp), scales(s.n * (kp / 32u));
        bf16_to_mxfp8_g32(w_bf16.data(), s.k, s.n, s.k, kp, nullptr, 0u, codes.data(), scales.data());
        Mxfp8CanonicalView cv{1u, s.n, kp, codes.data(), codes.size(), scales.data(), scales.size()};
        Mxfp8NativeHost nh;
        check(preshuffle_mxfp8_native(cv, nh), "matmul preshuffle succeeded");

        std::vector<float> y_mxfp8(s.m * s.n, 0.0f);
        reference_matmul_mxfp8_f32(x.data(), s.m, s.k, nh.view(), y_mxfp8.data());

        std::vector<float> y_fp32(s.m * s.n, 0.0f);
        for (uint64_t r = 0u; r < s.m; ++r) {
            for (uint64_t o = 0u; o < s.n; ++o) {
                float acc = 0.0f;
                for (uint64_t c = 0u; c < s.k; ++c) {
                    acc += x[r * s.k + c] * w_f32[o * s.k + c];
                }
                y_fp32[r * s.n + o] = acc;
            }
        }

        double dot = 0.0, n1 = 0.0, n2 = 0.0;
        for (size_t i = 0u; i < y_fp32.size(); ++i) {
            dot += static_cast<double>(y_fp32[i]) * static_cast<double>(y_mxfp8[i]);
            n1 += static_cast<double>(y_fp32[i]) * static_cast<double>(y_fp32[i]);
            n2 += static_cast<double>(y_mxfp8[i]) * static_cast<double>(y_mxfp8[i]);
        }
        const double cos_sim = dot / (std::sqrt(n1) * std::sqrt(n2) + 1e-12);
        check(cos_sim > 0.999,
              "matmul cosine similarity > 0.999 for M=" + std::to_string(s.m) +
                  " N=" + std::to_string(s.n) + " K=" + std::to_string(s.k) +
                  " (got " + std::to_string(cos_sim) + ")");
    }
}

}  // namespace

int main() {
    test_e8m0_scales_and_rounding();
    {
        std::array<uint8_t, 32> codes{};
        std::array<uint8_t, 1> scales{};
        Mxfp8CanonicalView v{1u, 1u, 32u, codes.data(), 32u, scales.data(), 1u};
        Mxfp8NativeHost packed{};
        check(preshuffle_mxfp8_native(v, packed), "one-row zero block");
        auto native = packed.view();
        native.rows += uint64_t{1} << 32u;
        check(!native.validate(), "reject truncated native rows");
        v.batch = (uint64_t{1} << 63u) + 1u;
        v.n = 2u;
        v.codes_bytes = 64u;
        v.scales_bytes = 2u;
        check(!v.validate(), "reject overflowing canonical row count");
        std::array<float, 33> input{};
        codes.fill(7u);
        quantize_f32_to_mxfp8_g32(input.data(), 33u, 1u, 33u, 32u, nullptr, 0u, codes.data(), scales.data());
        check(codes.front() == 7u, "reject undersized padded K");
    }
    test_native_offset_bijection();
    test_bf16_roundtrip_and_row_ref_folding();
    test_edge_cases_and_precomputed_qscales();
    test_matmul_parity_vs_fp32();
    if (g_fail != 0) {
        std::printf("test_mxfp8_cpu: %d failures\n", g_fail);
        return 1;
    }
    std::printf("test_mxfp8_cpu: PASS\n");
    return 0;
}
