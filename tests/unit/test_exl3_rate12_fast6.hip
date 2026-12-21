#include "shelf/models/qwen4/kernels/qwen4_35b/detail/common_device.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace shelf::kernel;

void check_hip(hipError_t err, const char* msg) {
    if (err != hipSuccess) {
        std::fprintf(stderr, "HIP error at %s: %s\n", msg, hipGetErrorString(err));
        std::exit(1);
    }
}

__global__ void test_signed_pack(uint32_t* mismatch_count) {
    const uint32_t state = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t states[4]{state, state ^ 0x5555u, state ^ 0xAAAAu, state ^ 0xFFFFu};
    uint32_t expected = 0u;
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t product = states[i] * 0xDCD12Du;
        const uint32_t sum = (product & 255u) + ((product >> 8u) & 255u) +
                             ((product >> 16u) & 255u) + (product >> 24u);
        expected |= (((sum + 3u) / 4u) ^ 128u) << (8u * i);
    }
    const uint32_t packed = pack4_exl3_b3_signed(states[0], states[1], states[2], states[3], 0x80C0u);
    if (packed != expected) atomicAdd(mismatch_count, 1u);
}

__global__ void test_decode_rate10_kernel(
    const uint32_t* __restrict__ tiles160,
    uint32_t num_quads,
    uint32_t* __restrict__ mismatch_count) {
    const uint32_t quad_idx = blockIdx.x;
    if (quad_idx >= num_quads) return;
    const uint32_t lane = threadIdx.x & 31u;
    ConstGlobalPtr<uint32_t> base = as_global(tiles160 + static_cast<size_t>(quad_idx) * 160u);

    uint32_t r[5];
    load4_rate10(base + lane, 40u, lane, true, r);

    const int32x2_t fast0 = decode_exl3_tile_a_rate10<0u>(r[0], r[1], lane);
    const int32x2_t ref0 = decode_exl3_tile_a(base, 10u, lane);
    if (fast0[0] != ref0[0] || fast0[1] != ref0[1]) atomicAdd(mismatch_count, 1u);

    const int32x2_t fast1 = decode_exl3_tile_a_rate10<1u>(r[1], r[2], lane);
    const int32x2_t ref1 = decode_exl3_tile_a(base + 40u, 10u, lane);
    if (fast1[0] != ref1[0] || fast1[1] != ref1[1]) atomicAdd(mismatch_count, 1u);

    const int32x2_t fast2 = decode_exl3_tile_a_rate10<2u>(r[2], r[3], lane);
    const int32x2_t ref2 = decode_exl3_tile_a(base + 80u, 10u, lane);
    if (fast2[0] != ref2[0] || fast2[1] != ref2[1]) atomicAdd(mismatch_count, 1u);

    const int32x2_t fast3 = decode_exl3_tile_a_rate10<3u>(r[3], r[4], lane);
    const int32x2_t ref3 = decode_exl3_tile_a(base + 120u, 10u, lane);
    if (fast3[0] != ref3[0] || fast3[1] != ref3[1]) atomicAdd(mismatch_count, 1u);
}

__global__ void test_decode_rate12_kernel(
    const uint32_t* __restrict__ tiles96,
    uint32_t num_pairs,
    uint32_t* __restrict__ mismatch_count) {
    const uint32_t pair_idx = blockIdx.x;
    if (pair_idx >= num_pairs) return;
    const uint32_t lane = threadIdx.x & 31u;
    ConstGlobalPtr<uint32_t> base = as_global(tiles96 + static_cast<size_t>(pair_idx) * 96u);

    const uint32_t r0 = load_nt_u32(base + lane);
    const uint32_t r1 = load_nt_u32(base + 32u + lane);
    const uint32_t r2 = load_nt_u32(base + 64u + lane);

    const int32x2_t fast0 = decode_exl3_tile_a_rate12<false>(r0, r1, lane);
    const int32x2_t ref0 = decode_exl3_tile_a(base, 12u, lane);
    if (fast0[0] != ref0[0] || fast0[1] != ref0[1]) {
        atomicAdd(mismatch_count, 1u);
    }

    const int32x2_t fast1 = decode_exl3_tile_a_rate12<true>(r1, r2, lane);
    const int32x2_t ref1 = decode_exl3_tile_a(base + 48u, 12u, lane);
    if (fast1[0] != ref1[0] || fast1[1] != ref1[1]) {
        atomicAdd(mismatch_count, 1u);
    }
}

__global__ void ref_gemm_exl3_kernel(
    bool nmajor,
    const uint32_t* __restrict__ trellis_base,
    uint32_t rate_x2,
    uint32_t local_nt_base,
    const uint32_t* __restrict__ q_codes_u32,
    const float* __restrict__ q_scales,
    uint32_t n,
    uint32_t k,
    uint32_t kc0,
    uint32_t kc1,
    float* __restrict__ partial_out128) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t lane_high = lane >> 4u;
    const uint32_t k_tiles_total = k >> 4u;
    const uint32_t n_tiles_total = n >> 4u;
    const uint32_t local_nt = local_nt_base + warp;
    const uint32_t kWords = 4u * rate_x2;
    f32x8_t acc{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint32_t kc = kc0; kc < kc1; ++kc) {
        const uint32_t qw = q_codes_u32[kc * 32u + lane];
        const float row_scale = q_scales[kc];
        int32x8_t acci{0, 0, 0, 0, 0, 0, 0, 0};
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t kt = kc * 8u + ks;
            const uint64_t tile = nmajor
                ? static_cast<uint64_t>(local_nt) * k_tiles_total + kt
                : static_cast<uint64_t>(kt) * n_tiles_total + local_nt;
            const int32x2_t a = decode_exl3_tile_a(as_global(trellis_base) + tile * kWords, rate_x2, lane);
            const uint32_t bw0 = __shfl(qw, ks * 4u + lane_high * 2u);
            const uint32_t bw1 = __shfl(qw, ks * 4u + lane_high * 2u + 1u);
            int32x2_t b;
            b[0] = (lane16 == 0u) ? static_cast<int32_t>(bw0) : 0;
            b[1] = (lane16 == 0u) ? static_cast<int32_t>(bw1) : 0;
            acci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, acci, false);
        }
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j)
            acc[j] += static_cast<float>(acci[j]) * row_scale;
    }
    if (lane16 == 0u) {
        const float grid_step = ::shelf::quantization::exl3::kExl3Int8GridStep;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j)
            partial_out128[warp * 16u + lane_high * 8u + j] = acc[j] * grid_step;
    }
}

__global__ void fast_gemm_exl3_kernel(
    bool nmajor,
    const uint32_t* __restrict__ trellis_base,
    uint32_t rate_x2,
    uint32_t local_nt_base,
    const uint32_t* __restrict__ q_codes_u32,
    const float* __restrict__ q_scales,
    uint32_t n,
    uint32_t k,
    uint32_t kc0,
    uint32_t kc1,
    uint32_t q_kc_base,
    float* __restrict__ partial_out128) {
    gemm_exl3_prequant_f32(
        nmajor, trellis_base, rate_x2, local_nt_base,
        q_codes_u32, q_scales, n, k, kc0, kc1,
        partial_out128, threadIdx.x, q_kc_base);
}

__global__ void fast_gemm_exl3_dot2_kernel(
    bool nmajor,
    const uint32_t* __restrict__ trellis_base,
    uint32_t rate_x2,
    uint32_t local_nt_base,
    const uint32_t* __restrict__ q_codes_all,
    const float* __restrict__ q_scales_all,
    uint32_t qb0,
    uint32_t qb1,
    uint32_t n,
    uint32_t k,
    uint32_t kc0,
    uint32_t kc1,
    uint32_t partial_m_stride,
    float* __restrict__ partial_out_m) {
    __shared__ uint32_t qb_pair[2];
    if (threadIdx.x == 0u) {
        qb_pair[0] = qb0;
        qb_pair[1] = qb1;
    }
    __syncthreads();
    gemm_exl3_prequant_f32_dot2<true>(
        nmajor, trellis_base, rate_x2, local_nt_base,
        q_codes_all, q_scales_all, qb_pair,
        n, k, kc0, kc1, partial_out_m, partial_m_stride, threadIdx.x);
}

}

int main() {
    int devices = 0;
    const hipError_t status = hipGetDeviceCount(&devices);
    if (status == hipErrorNoDevice || (status == hipSuccess && devices == 0)) {
        std::printf("SKIP: no HIP device\n");
        return 77;
    }
    check_hip(status, "hipGetDeviceCount");
    check_hip(hipSetDevice(0), "hipSetDevice");

    std::mt19937 rng(1536u);

    constexpr uint32_t kNumPairs = 256u;
    std::vector<uint32_t> h_tiles96(kNumPairs * 96u);
    for (uint32_t& w : h_tiles96) w = rng();

    uint32_t* d_tiles96 = nullptr;
    uint32_t* d_mismatch = nullptr;
    check_hip(hipMalloc(&d_tiles96, h_tiles96.size() * sizeof(uint32_t)), "hipMalloc tiles");
    check_hip(hipMalloc(&d_mismatch, sizeof(uint32_t)), "hipMalloc mismatch");
    check_hip(hipMemcpy(d_tiles96, h_tiles96.data(), h_tiles96.size() * sizeof(uint32_t), hipMemcpyHostToDevice),
              "hipMemcpy tiles");
    check_hip(hipMemset(d_mismatch, 0, sizeof(uint32_t)), "hipMemset mismatch");

    test_signed_pack<<<256u, 256u>>>(d_mismatch);
    uint32_t pack_mismatches = 0u;
    check_hip(hipMemcpy(&pack_mismatches, d_mismatch, sizeof(uint32_t), hipMemcpyDeviceToHost), "copy pack");
    if (pack_mismatches != 0u) {
        std::fprintf(stderr, "FAIL: signed pack mismatches=%u\n", pack_mismatches);
        return 1;
    }

    test_decode_rate12_kernel<<<kNumPairs, 32u>>>(d_tiles96, kNumPairs, d_mismatch);
    check_hip(hipDeviceSynchronize(), "sync decode test");

    uint32_t h_mismatch = 0u;
    check_hip(hipMemcpy(&h_mismatch, d_mismatch, sizeof(uint32_t), hipMemcpyDeviceToHost), "copy mismatch");
    if (h_mismatch != 0u) {
        std::fprintf(stderr, "FAIL: decode_exl3_tile_a_rate12 mismatches=%u\n", h_mismatch);
        return 1;
    }
    std::printf("PASS: decode_exl3_tile_a_rate12 bit-exact (%u tile pairs x 32 lanes)\n", kNumPairs);

    constexpr uint32_t kNumQuads = 128u;
    std::vector<uint32_t> h_tiles160(kNumQuads * 160u);
    for (uint32_t& w : h_tiles160) w = rng();
    uint32_t* d_tiles160 = nullptr;
    check_hip(hipMalloc(&d_tiles160, h_tiles160.size() * sizeof(uint32_t)), "hipMalloc tiles160");
    check_hip(hipMemcpy(d_tiles160, h_tiles160.data(), h_tiles160.size() * sizeof(uint32_t), hipMemcpyHostToDevice),
              "hipMemcpy tiles160");
    check_hip(hipMemset(d_mismatch, 0, sizeof(uint32_t)), "hipMemset mismatch10");
    test_decode_rate10_kernel<<<kNumQuads, 32u>>>(d_tiles160, kNumQuads, d_mismatch);
    check_hip(hipDeviceSynchronize(), "sync decode10 test");
    check_hip(hipMemcpy(&h_mismatch, d_mismatch, sizeof(uint32_t), hipMemcpyDeviceToHost), "copy mismatch10");
    check_hip(hipFree(d_tiles160), "hipFree tiles160");
    if (h_mismatch != 0u) {
        std::fprintf(stderr, "FAIL: decode_exl3_tile_a_rate10 mismatches=%u\n", h_mismatch);
        return 1;
    }
    std::printf("PASS: decode_exl3_tile_a_rate10 bit-exact (%u tile quads x 32 lanes)\n", kNumQuads);

    constexpr uint32_t kN = 256u;
    constexpr uint32_t kK = 1024u;
    constexpr uint32_t kNTiles = kN >> 4u;
    constexpr uint32_t kKTiles = kK >> 4u;
    constexpr uint32_t kKChunks = kK >> 7u;
    const size_t trellis_words = static_cast<size_t>(kNTiles) * kKTiles * 48u;
    std::vector<uint32_t> h_trellis(trellis_words);
    for (uint32_t& w : h_trellis) w = rng();

    std::vector<uint32_t> h_qcodes(kKChunks * 32u);
    for (uint32_t& w : h_qcodes) w = rng();
    std::vector<float> h_qscales(kKChunks);
    for (float& s : h_qscales) {
        s = static_cast<float>(static_cast<int32_t>(rng() % 200u) - 100) * 1e-3f;
    }

    uint32_t* d_trellis = nullptr;
    uint32_t* d_qcodes = nullptr;
    float* d_qscales = nullptr;
    float* d_out_ref = nullptr;
    float* d_out_fast = nullptr;
    check_hip(hipMalloc(&d_trellis, h_trellis.size() * sizeof(uint32_t)), "hipMalloc trellis");
    check_hip(hipMalloc(&d_qcodes, h_qcodes.size() * sizeof(uint32_t)), "hipMalloc qcodes");
    check_hip(hipMalloc(&d_qscales, h_qscales.size() * sizeof(float)), "hipMalloc qscales");
    check_hip(hipMalloc(&d_out_ref, 128u * sizeof(float)), "hipMalloc out_ref");
    check_hip(hipMalloc(&d_out_fast, 128u * sizeof(float)), "hipMalloc out_fast");
    check_hip(hipMemcpy(d_trellis, h_trellis.data(), h_trellis.size() * sizeof(uint32_t), hipMemcpyHostToDevice),
              "copy trellis");
    check_hip(hipMemcpy(d_qcodes, h_qcodes.data(), h_qcodes.size() * sizeof(uint32_t), hipMemcpyHostToDevice),
              "copy qcodes");
    check_hip(hipMemcpy(d_qscales, h_qscales.data(), h_qscales.size() * sizeof(float), hipMemcpyHostToDevice),
              "copy qscales");

    std::vector<float> h_ref(128u), h_fast(128u);
    for (uint32_t rate_x2 : {7u, 8u, 10u, 12u}) {
        for (bool nmajor : {true, false}) {
            for (uint32_t nt_base : {0u, 8u}) {
                for (uint32_t kc0 = 0; kc0 <= kKChunks; ++kc0) {
                    for (uint32_t kc1 = kc0; kc1 <= kKChunks; ++kc1) {
                        ref_gemm_exl3_kernel<<<1u, 256u>>>(
                            nmajor, d_trellis, rate_x2, nt_base, d_qcodes, d_qscales, kN, kK, kc0, kc1, d_out_ref);
                        check_hip(hipMemcpy(h_ref.data(), d_out_ref, sizeof(float) * 128u, hipMemcpyDeviceToHost),
                                  "copy ref");
                        for (uint32_t q_base : {0u, kc0}) {
                            check_hip(hipMemset(d_out_fast, 0xff, sizeof(float) * 128u), "clear output");
                            fast_gemm_exl3_kernel<<<1u, 256u>>>(
                                nmajor, d_trellis, rate_x2, nt_base, d_qcodes + q_base * 32u, d_qscales + q_base,
                                kN, kK, kc0, kc1, q_base, d_out_fast);
                            check_hip(hipMemcpy(h_fast.data(), d_out_fast, sizeof(float) * 128u, hipMemcpyDeviceToHost),
                                      "copy fast");
                            if (std::memcmp(h_ref.data(), h_fast.data(), sizeof(float) * 128u) != 0) {
                                std::fprintf(stderr, "FAIL: rate_x2=%u nmajor=%d nt=%u kc=[%u,%u) q_base=%u\n",
                                             rate_x2, nmajor, nt_base, kc0, kc1, q_base);
                                return 1;
                            }
                        }
                    }
                }
            }
        }
    }
    std::printf("PASS: gemm_exl3_prequant_f32 bit-exact (rates 7/8/10/12, both layouts, all kc ranges)\n");

    std::vector<uint32_t> h_qcodes2(kKChunks * 3u * 32u);
    for (uint32_t& w : h_qcodes2) w = rng();
    std::vector<float> h_qscales2(kKChunks * 3u);
    for (float& s : h_qscales2) {
        s = static_cast<float>(static_cast<int32_t>(rng() % 200u) - 100) * 1e-3f;
    }
    uint32_t* d_qcodes2 = nullptr;
    float* d_qscales2 = nullptr;
    float* d_out_ref1 = nullptr;
    float* d_out_dot2 = nullptr;
    constexpr uint32_t kDot2Stride = 256u;
    check_hip(hipMalloc(&d_qcodes2, h_qcodes2.size() * sizeof(uint32_t)), "hipMalloc qcodes2");
    check_hip(hipMalloc(&d_qscales2, h_qscales2.size() * sizeof(float)), "hipMalloc qscales2");
    check_hip(hipMalloc(&d_out_ref1, 128u * sizeof(float)), "hipMalloc out_ref1");
    check_hip(hipMalloc(&d_out_dot2, kDot2Stride * 2u * sizeof(float)), "hipMalloc out_dot2");
    check_hip(hipMemcpy(d_qcodes2, h_qcodes2.data(), h_qcodes2.size() * sizeof(uint32_t), hipMemcpyHostToDevice),
              "copy qcodes2");
    check_hip(hipMemcpy(d_qscales2, h_qscales2.data(), h_qscales2.size() * sizeof(float), hipMemcpyHostToDevice),
              "copy qscales2");

    std::vector<float> h_ref1(128u), h_dot2(kDot2Stride * 2u);
    const uint32_t qb0 = kKChunks;
    const uint32_t qb1 = kKChunks * 2u;
    for (uint32_t rate_x2 : {7u, 8u, 10u, 12u}) {
        for (bool nmajor : {true, false}) {
            for (uint32_t nt_base : {0u, 8u}) {
                for (uint32_t kc0 = 0; kc0 <= kKChunks; ++kc0) {
                    for (uint32_t kc1 = kc0; kc1 <= kKChunks; ++kc1) {
                        ref_gemm_exl3_kernel<<<1u, 256u>>>(
                            nmajor, d_trellis, rate_x2, nt_base,
                            d_qcodes2 + qb0 * 32u, d_qscales2 + qb0,
                            kN, kK, kc0, kc1, d_out_ref);
                        ref_gemm_exl3_kernel<<<1u, 256u>>>(
                            nmajor, d_trellis, rate_x2, nt_base,
                            d_qcodes2 + qb1 * 32u, d_qscales2 + qb1,
                            kN, kK, kc0, kc1, d_out_ref1);
                        check_hip(hipMemset(d_out_dot2, 0xff, sizeof(float) * kDot2Stride * 2u), "clear dot2");
                        fast_gemm_exl3_dot2_kernel<<<1u, 256u>>>(
                            nmajor, d_trellis, rate_x2, nt_base,
                            d_qcodes2, d_qscales2, qb0, qb1,
                            kN, kK, kc0, kc1, kDot2Stride, d_out_dot2);
                        check_hip(hipMemcpy(h_ref.data(), d_out_ref, sizeof(float) * 128u, hipMemcpyDeviceToHost),
                                  "copy ref0");
                        check_hip(hipMemcpy(h_ref1.data(), d_out_ref1, sizeof(float) * 128u, hipMemcpyDeviceToHost),
                                  "copy ref1");
                        check_hip(hipMemcpy(h_dot2.data(), d_out_dot2, sizeof(float) * kDot2Stride * 2u, hipMemcpyDeviceToHost),
                                  "copy dot2");
                        for (uint32_t i = 128u; i < kDot2Stride; ++i) {
                            uint32_t pad0, pad1;
                            std::memcpy(&pad0, &h_dot2[i], sizeof(pad0));
                            std::memcpy(&pad1, &h_dot2[kDot2Stride + i], sizeof(pad1));
                            if (pad0 != UINT32_MAX || pad1 != UINT32_MAX) {
                                std::fprintf(stderr, "FAIL: dot2 padding at %u\n", i);
                                return 1;
                            }
                        }
                        if (std::memcmp(h_ref.data(), h_dot2.data(), sizeof(float) * 128u) != 0 ||
                            std::memcmp(h_ref1.data(), h_dot2.data() + kDot2Stride, sizeof(float) * 128u) != 0) {
                            std::fprintf(stderr, "FAIL: dot2 rate_x2=%u nmajor=%d nt=%u kc=[%u,%u)\n",
                                         rate_x2, nmajor, nt_base, kc0, kc1);
                            return 1;
                        }
                    }
                }
            }
        }
    }
    std::printf("PASS: gemm_exl3_prequant_f32_dot2 bit-exact (rates 7/8/10/12, both layouts, all kc ranges)\n");
    check_hip(hipFree(d_qcodes2), "hipFree qcodes2");
    check_hip(hipFree(d_qscales2), "hipFree qscales2");
    check_hip(hipFree(d_out_ref1), "hipFree out_ref1");
    check_hip(hipFree(d_out_dot2), "hipFree out_dot2");

    check_hip(hipFree(d_tiles96), "hipFree tiles96");
    check_hip(hipFree(d_mismatch), "hipFree mismatch");
    check_hip(hipFree(d_trellis), "hipFree trellis");
    check_hip(hipFree(d_qcodes), "hipFree qcodes");
    check_hip(hipFree(d_qscales), "hipFree qscales");
    check_hip(hipFree(d_out_ref), "hipFree out_ref");
    check_hip(hipFree(d_out_fast), "hipFree out_fast");
    return 0;
}
