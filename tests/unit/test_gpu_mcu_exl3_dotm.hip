#define SHELF_GPU_MCU_HSACO 1
#include "shelf/models/qwen4/kernels/qwen4_35b/detail/common_device.h"
#include "shelf/models/qwen4/kernels/qwen4_35b/detail/mcu_exl3_dotm.h"
#include "support/test_harness.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using namespace shelf::kernel;

uint32_t next_u32(uint32_t& state) {
    state ^= state << 13u;
    state ^= state >> 17u;
    state ^= state << 5u;
    return state;
}

template <uint32_t kM, bool kUseLds>
__global__ __launch_bounds__(256) void run_dotm_kernel(
    bool nmajor,
    const uint32_t* trellis,
    const uint32_t* q_codes,
    const float* q_scales,
    const uint32_t* q_base_rows,
    uint32_t n,
    uint32_t k,
    uint32_t kc0,
    uint32_t kc1,
    float* out) {
    alignas(16) __shared__ uint32_t qc_lds[2048];
    const uint32_t nb = blockIdx.x;
    uint32_t* lds_ptr = kUseLds ? qc_lds : nullptr;
    gemm_exl3_prequant_f32_dotM<kM, false, false>(
        nmajor,
        trellis,
        8u,
        nb * 8u,
        q_codes,
        q_scales,
        q_base_rows,
        n,
        k,
        kc0,
        kc1,
        out + nb * 128u,
        n,
        threadIdx.x,
        lds_ptr);
}

bool check_case(shelf_test::TestContext& ctx,
                uint32_t n,
                uint32_t kc0,
                uint32_t nkc,
                bool nmajor,
                uint32_t m_rows,
                bool use_lds,
                uint32_t seed) {
    const uint32_t kc1 = kc0 + nkc;
    const uint32_t k_chunks = kc1 == 0u ? 1u : kc1;
    const uint32_t k = k_chunks * 128u;
    const uint32_t n_tiles = n / 16u;
    const uint32_t k_tiles = k / 16u;
    const size_t trellis_words = static_cast<size_t>(n_tiles) * k_tiles * 32u;
    const size_t q_chunks_total = static_cast<size_t>(m_rows) * k_chunks;

    std::vector<uint32_t> h_trellis(trellis_words);
    std::vector<uint32_t> h_qc(q_chunks_total * 32u);
    std::vector<float> h_qs(q_chunks_total);
    std::vector<uint32_t> h_qb(m_rows);

    uint32_t rng = seed;
    for (auto& w : h_trellis) w = next_u32(rng);
    for (auto& c : h_qc) c = next_u32(rng);
    for (size_t i = 0; i < q_chunks_total; ++i) {
        const float mag = 0.05f + 0.01f * static_cast<float>(next_u32(rng) & 15u);
        h_qs[i] = (next_u32(rng) & 1u) ? mag : -mag;
    }
    for (uint32_t m = 0; m < m_rows; ++m) h_qb[m] = m * k_chunks;

    uint32_t* d_trellis = nullptr;
    uint32_t* d_qc = nullptr;
    float* d_qs = nullptr;
    uint32_t* d_qb = nullptr;
    float* d_out_ref = nullptr;
    float* d_out_test = nullptr;

    auto release = [&]() {
        if (d_trellis) (void)hipFree(d_trellis);
        if (d_qc) (void)hipFree(d_qc);
        if (d_qs) (void)hipFree(d_qs);
        if (d_qb) (void)hipFree(d_qb);
        if (d_out_ref) (void)hipFree(d_out_ref);
        if (d_out_test) (void)hipFree(d_out_test);
    };

    const size_t out_elems = static_cast<size_t>(m_rows) * n;
    const bool alloc_ok =
        hipMalloc(reinterpret_cast<void**>(&d_trellis), trellis_words * sizeof(uint32_t)) == hipSuccess &&
        hipMalloc(reinterpret_cast<void**>(&d_qc), h_qc.size() * sizeof(uint32_t)) == hipSuccess &&
        hipMalloc(reinterpret_cast<void**>(&d_qs), h_qs.size() * sizeof(float)) == hipSuccess &&
        hipMalloc(reinterpret_cast<void**>(&d_qb), m_rows * sizeof(uint32_t)) == hipSuccess &&
        hipMalloc(reinterpret_cast<void**>(&d_out_ref), out_elems * sizeof(float)) == hipSuccess &&
        hipMalloc(reinterpret_cast<void**>(&d_out_test), out_elems * sizeof(float)) == hipSuccess;
    if (!ctx.check(alloc_ok, "dotm buffers allocated")) {
        release();
        return false;
    }

    const bool copy_ok =
        hipMemcpy(d_trellis, h_trellis.data(), trellis_words * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_qc, h_qc.data(), h_qc.size() * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_qs, h_qs.data(), h_qs.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_qb, h_qb.data(), m_rows * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemset(d_out_ref, 0, out_elems * sizeof(float)) == hipSuccess &&
        hipMemset(d_out_test, 0xff, out_elems * sizeof(float)) == hipSuccess;
    if (!ctx.check(copy_ok, "dotm inputs copied")) {
        release();
        return false;
    }

    const uint32_t grid = n / 128u;
    for (uint32_t m = 0; m < m_rows; ++m) {
        run_dotm_kernel<1u, false><<<grid, 256u>>>(
            nmajor, d_trellis, d_qc, d_qs, d_qb + m, n, k, kc0, kc1, d_out_ref + static_cast<size_t>(m) * n);
    }

    auto launch = [&]<uint32_t M, bool Lds>() {
        run_dotm_kernel<M, Lds><<<grid, 256u>>>(
            nmajor, d_trellis, d_qc, d_qs, d_qb, n, k, kc0, kc1, d_out_test);
    };
    auto dispatch = [&]<bool Lds>() {
        switch (m_rows) {
        case 1u: launch.template operator()<1u, Lds>(); break;
        case 2u: launch.template operator()<2u, Lds>(); break;
        case 3u: launch.template operator()<3u, Lds>(); break;
        case 4u: launch.template operator()<4u, Lds>(); break;
        case 5u: launch.template operator()<5u, Lds>(); break;
        }
    };
    if (use_lds) dispatch.template operator()<true>();
    else dispatch.template operator()<false>();

    if (!ctx.check(hipDeviceSynchronize() == hipSuccess, "dotm kernels synchronized")) {
        release();
        return false;
    }

    std::vector<float> h_ref(out_elems);
    std::vector<float> h_test(out_elems);
    if (!ctx.check(
            hipMemcpy(h_ref.data(), d_out_ref, out_elems * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
            hipMemcpy(h_test.data(), d_out_test, out_elems * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
            "dotm outputs copied")) {
        release();
        return false;
    }

    double max_abs_diff = 0.0;
    double min_row_l2 = 1e30;
    bool all_finite = true;
    for (uint32_t m = 0; m < m_rows; ++m) {
        double row_sq = 0.0;
        for (uint32_t j = 0; j < n; ++j) {
            const size_t idx = static_cast<size_t>(m) * n + j;
            const float r = h_ref[idx];
            const float t = h_test[idx];
            if (!std::isfinite(r) || !std::isfinite(t)) all_finite = false;
            row_sq += static_cast<double>(t) * static_cast<double>(t);
            const double diff = std::fabs(static_cast<double>(r) - static_cast<double>(t));
            if (diff > max_abs_diff) max_abs_diff = diff;
        }
        const double l2 = std::sqrt(row_sq);
        if (l2 < min_row_l2) min_row_l2 = l2;
    }

    std::printf("dotM<%u> n=%u k=%u kc0=%u nkc=%u nmajor=%d lds=%d min_row_l2=%.6f max_abs_diff=%.6e\n",
                m_rows, n, k, kc0, nkc, nmajor ? 1 : 0, use_lds ? 1 : 0, min_row_l2, max_abs_diff);

    const bool ok =
        ctx.check(all_finite, "dotm outputs finite") &&
        ctx.check(nkc == 0u ? min_row_l2 == 0.0 : min_row_l2 > 1e-2, "dotm row norm") &&
        ctx.check(max_abs_diff == 0.0, "dotm matches dotM<1u> reference");
    release();
    return ok;
}

}

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        std::printf("SKIP: no HIP device\n");
        return 77;
    }
    if (hipSetDevice(0) != hipSuccess) {
        std::printf("FAIL: hipSetDevice\n");
        return 1;
    }

    shelf_test::TestContext ctx;
    uint32_t seed = 0x51A7u;
    for (uint32_t nkc : {0u, 1u, 11u, 12u, 13u, 15u, 16u, 17u, 20u, 23u, 24u, 25u, 31u, 32u, 33u, 63u, 64u}) {
        for (uint32_t kc0 : {0u, 3u}) {
            for (uint32_t m = 1u; m <= 5u; ++m) {
                for (bool nmajor : {true, false}) {
                    for (bool use_lds : {true, false}) {
                        (void)check_case(ctx, 256u, kc0, nkc, nmajor, m, use_lds, seed++);
                    }
                }
            }
        }
    }
    return ctx.finish("test_gpu_mcu_exl3_dotm");
}
