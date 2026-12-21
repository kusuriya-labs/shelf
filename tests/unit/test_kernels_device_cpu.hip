#include <shelf/kernels/device/quant_dequant.h>
#include <shelf/kernels/device/rmsnorm.h>
#include <shelf/kernels/device/rope.h>
#include <shelf/kernels/device/softmax.h>
#include <shelf/kernels/device/wave32_reduce.h>
#include <shelf/kernels/device/wmma_rdna4.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <type_traits>

namespace {

using namespace shelf;
using namespace shelf::kernel::device;

static_assert(sizeof(WmmaBf16Frag) == 16u);
static_assert(sizeof(WmmaFp16Frag) == 16u);
static_assert(sizeof(WmmaFp8Frag) == 8u);
static_assert(sizeof(WmmaInt8Frag) == 8u);
static_assert(sizeof(WmmaF32Accum) == 32u);
static_assert(sizeof(WmmaI32Accum) == 32u);
static_assert(std::is_trivially_copyable_v<TopKEntry>);
static_assert(std::is_trivially_copyable_v<OnlineSoftmaxState>);
static_assert(std::is_trivially_copyable_v<OnlineSoftmaxStep>);

__global__ __launch_bounds__(256) void test_device_reduce_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    std::uint32_t* __restrict__ topk_idx) {
    __shared__ float smem[8];
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t lane = tid & 31u;
    const float v = in[tid];
    const float ws = wave32_sum(v) + wave32_sum_down(v) + wave32_group_sum<8u>(v);
    const float wm = wave32_max(v) + wave32_max_down(v) + wave32_group_max<8u>(v);
    const float bs = block_reduce_sum<8u>(v, smem);
    const float bm = block_reduce_max<8u>(v, smem);
    const float bd = block_reduce_sum_down(v, smem);
    TopKEntry top[4];
    wave32_topk<4u>(v, lane, top);
    if (tid == 0u) {
        out[0] = ws + wm + bs + bm + bd + top[0].val;
        topk_idx[0] = top[0].idx;
    }
}

__global__ __launch_bounds__(32) void test_device_rmsnorm_rope_kernel(
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ res,
    const bf16_t* __restrict__ w,
    bf16_t* __restrict__ res_out,
    bf16_t* __restrict__ norm_out,
    const float* __restrict__ cos_t,
    const float* __restrict__ sin_t,
    const double* __restrict__ inv_freq,
    std::uint32_t dim) {
    const std::uint32_t lane = threadIdx.x & 31u;
    rmsnorm_wave32(x, w, norm_out, dim, 1e-6f, lane, 0.0f);
    rmsnorm_residual_add(x, res, w, res_out, norm_out, dim, 1e-6f, lane, 0.0f);
    qk_rmsnorm_head(norm_out, w, dim, 1e-6f, lane, 0.0f);
    apply_rope_neox(norm_out, dim, cos_t, sin_t, lane);
    apply_rope_interleaved(norm_out, dim, cos_t, sin_t, lane);
    apply_mrope_3d(norm_out, dim, 1u, 2u, 3u, dim / 6u, dim / 6u, inv_freq, 1.0f, lane);
}

__global__ __launch_bounds__(32) void test_device_softmax_quant_wmma_kernel(
    const std::uint32_t* __restrict__ fp8_in,
    const std::uint16_t* __restrict__ mxfp4_in,
    const std::uint32_t* __restrict__ exl3_states,
    float* __restrict__ out,
    std::uint32_t* __restrict__ packed_out) {
    const std::uint32_t lane = threadIdx.x & 31u;
    OnlineSoftmaxState s1{};
    OnlineSoftmaxState s2{};
    const auto st1 = online_softmax_update(s1, static_cast<float>(lane) * 0.125f);
    const auto st2 = online_softmax_update_base2(s2, static_cast<float>(lane) * 0.25f);
    float d_r = 0.0f;
    float s_r = 0.0f;
    online_softmax_merge(s1, s2, d_r, s_r);
    const float inv_l = online_softmax_finalize(s1);

    const float4 f8 = dequant_fp8x4_scaled(fp8_in[lane], 0.5f);
    const std::uint32_t re_fp8 = quant_f32x4_to_fp8_e4m3(f8.x, f8.y, f8.z, f8.w);
    const std::uint32_t bf2 = pack_bf16x2_from_f32(f8.x, f8.y);
    const float4 f4 = dequant_mxfp4x4_scaled(mxfp4_in[lane], 127u);
    const std::int32_t ex = decode_exl3_pack4_b3_signed(
        exl3_states[lane], exl3_states[lane] + 1u, exl3_states[lane] + 2u, exl3_states[lane] + 3u);

    const WmmaBf16Frag bf_a = pack_wmma_bf16_frag(bf2, bf2, bf2, bf2);
    const WmmaFp8Frag fp8_a = pack_wmma_fp8_frag(re_fp8, re_fp8);
    const WmmaInt8Frag i8_a = WmmaInt8Frag{ex, ex};
    const WmmaFp16Frag fp16_a = __builtin_bit_cast(WmmaFp16Frag, bf_a);

    WmmaF32Accum acc_f = wmma_zero_f32();
    acc_f = wmma_f32_16x16x16_bf16(bf_a, bf_a, acc_f);
    acc_f = wmma_f32_16x16x16_fp16(fp16_a, fp16_a, acc_f);
    acc_f = wmma_f32_16x16x16_fp8(fp8_a, fp8_a, acc_f);
    WmmaI32Accum acc_i = wmma_i32_16x16x16_i8(i8_a, i8_a, wmma_zero_i32());

    out[lane] = acc_f[0] + static_cast<float>(acc_i[0]) + f4.x + inv_l + st1.weight + st2.weight + d_r + s_r;
    packed_out[lane] = re_fp8 ^ bf2;
}

void require(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

void test_host_contracts() {
    const bf16_t one = f32_to_bf16_rne_dev(1.0f);
    require(bf16_to_f32_dev(one) == 1.0f, "bf16 roundtrip 1.0");
    const std::uint32_t packed_bf2 = pack_bf16x2_from_f32(1.5f, -2.0f);
    require(bf16_bits_to_f32(static_cast<std::uint16_t>(packed_bf2 & 0xFFFFu)) == 1.5f &&
                bf16_bits_to_f32(static_cast<std::uint16_t>(packed_bf2 >> 16u)) == -2.0f,
            "pack_bf16x2_from_f32");

    float y0 = 0.0f;
    float y1 = 0.0f;
    apply_rope_neox_pair(1.0f, 0.0f, 0.0f, 1.0f, y0, y1);
    require(std::fabs(y0 - 0.0f) < 1e-6f && std::fabs(y1 - 1.0f) < 1e-6f, "rope 90deg");

    OnlineSoftmaxState s{};
    (void)online_softmax_update(s, 1.0f);
    (void)online_softmax_update(s, 3.0f);
    const float expected_sum = std::exp(-2.0f) + 1.0f;
    require(std::fabs(s.max_val - 3.0f) < 1e-6f &&
                std::fabs(s.sum_exp - expected_sum) < 1e-5f,
            "online softmax update");
    require(std::fabs(online_softmax_finalize(s) - 1.0f / expected_sum) < 1e-5f,
            "online softmax finalize");

    OnlineSoftmaxState a{};
    OnlineSoftmaxState b{};
    (void)online_softmax_update(a, 1.0f);
    (void)online_softmax_update(b, 3.0f);
    float ra = 0.0f;
    float rb = 0.0f;
    online_softmax_merge(a, b, ra, rb);
    require(std::fabs(a.max_val - 3.0f) < 1e-6f &&
                std::fabs(a.sum_exp - expected_sum) < 1e-5f,
            "online softmax merge");

    require(std::fabs(dequant_fp8_e4m3_scalar(0x38u) - 1.0f) < 1e-6f, "fp8 e4m3 1.0");
    require(std::fabs(dequant_fp8_e4m3_scalar(0xC0u) + 2.0f) < 1e-6f, "fp8 e4m3 -2.0");
    require(std::fabs(dequant_mxfp4_e8m0_scale(127u) - 1.0f) < 1e-6f, "mxfp4 e8m0 1.0");
    const float4 q4 = dequant_mxfp4x4_scaled(0xA321u, 128u);
    require(std::fabs(q4.x - 1.0f) < 1e-6f &&
                std::fabs(q4.y - 2.0f) < 1e-6f &&
                std::fabs(q4.z - 3.0f) < 1e-6f &&
                std::fabs(q4.w + 2.0f) < 1e-6f,
            "mxfp4x4 scaled dequant");

    require(&test_device_reduce_kernel != nullptr &&
                &test_device_rmsnorm_rope_kernel != nullptr &&
                &test_device_softmax_quant_wmma_kernel != nullptr,
            "device kernels instantiated");
}

}

int main() try {
    test_host_contracts();
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "test_kernels_device_cpu failed: %s\n", error.what());
    return 1;
}
