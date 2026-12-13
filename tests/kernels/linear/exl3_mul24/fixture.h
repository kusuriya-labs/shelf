#pragma once

#include "support/test_harness.h"

#include <shelf/kernels/fused/exl3/rotate_out.h>
#include <shelf/kernels/fused/exl3/rotate_quantize.h>
#include <shelf/kernels/fused/exl3/row_prepare.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/kernels/optimized/rmsnorm.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/core/memory/types.h>
#include <shelf/weights/matrix_weight.h>
#include <shelf/weights/weight_loader.h>
#include <shelf/quantization/bundle/hf_manifest.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define HIP_OK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::printf("HIP error %d at %s:%d\n", static_cast<int>(e_), __FILE__, __LINE__); return false; } } while (0)

namespace exl3_mul24_test {

using shelf_test::bf16_to_f32;

constexpr float kInvSqrt128 = 0.08838834764831845f;

template <typename T>
struct Dev {
    T* p = nullptr;
    explicit Dev(size_t n) { (void)hipMalloc(&p, n * sizeof(T)); }
    ~Dev() { (void)hipFree(p); }
    Dev(const Dev&) = delete;
};

bool test_8a8_rb32_and_super64_gemmd(uint32_t rows, uint32_t n, uint32_t k, uint32_t out_stride, uint32_t seed, uint32_t rate_x2 = 8u, bool mixed = false);
bool test_prefill_producers_exact();
bool super64_tail_parity();
bool row_parity(uint32_t bits, uint32_t n = 1024u, uint32_t k = 5120u, uint32_t capacity = 1024u);
bool three_bit_mt2_bf16_parity(uint32_t n, uint32_t k, uint32_t seed);
bool mid_row_splits_constant(uint32_t bits, uint32_t n, uint32_t k);
bool head_row_parity();
bool rowprepare_deterministic(uint32_t rows, uint32_t k, uint32_t flag_stride);
bool test_fused_rotate_quantize_rowscale(uint32_t rows, uint32_t k, uint32_t seed);
bool test_fused_attn_gdn_rotate_quantize_rowscale(uint32_t rows, uint32_t k, uint32_t seed);
bool make_trellis(uint32_t k, uint32_t n, uint32_t rate_x2, bool mixed, std::mt19937& rng,
                  std::vector<uint16_t>& resident, std::vector<int8_t>& q,
                  std::vector<shelf::quantization::exl3::RateBlock>& table);
bool run_case(uint32_t rows, uint32_t n, uint32_t k, uint32_t bits, uint32_t seed, uint32_t splits = 1u, bool half = false, bool mixed = false);
bool bench_case(uint32_t rows, uint32_t n, uint32_t k, uint32_t bits);
bool checkpoint_gemm(const char* directory, const char* name);

}
