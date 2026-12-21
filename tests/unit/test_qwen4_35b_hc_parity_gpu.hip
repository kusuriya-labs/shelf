#include "shelf/models/qwen4/kernels/qwen4_35b/detail/hc_wmma_device.h"
#include "support/test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace shelf::kernel;
using shelf::bf16_t;

inline uint16_t f32_to_f16_bits(float v) {
    const _Float16 h = static_cast<_Float16>(v);
    uint16_t bits = 0u;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

inline float f16_bits_to_f32_host(uint16_t bits) {
    _Float16 h{};
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
}

inline bf16_t host_f32_to_bf16(float x) {
    return bf16_t{shelf::f32_to_bf16_rne(x)};
}

inline float host_bf16_to_f32(bf16_t x) {
    const uint32_t bits = static_cast<uint32_t>(x.data) << 16u;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

__device__ __forceinline__ void hc_inject_partials_scalar_only_m(
    const shelf::runtime::WeightSlot& inject_w,
    const bf16_t* normed_m,
    float* q_scales,
    uint32_t m_count,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (cta >= 64u) {
        const uint32_t total = m_count * 64u;
        for (uint32_t idx = cta - 64u; idx < total; idx += (kGrid - 64u)) {
            const uint32_t m = idx >> 6u;
            const uint32_t u = idx & 63u;
            const uint32_t row = u >> 4u;
            const uint32_t kblk = u & 15u;
            const uint32_t c = kblk * 512u + tid * 2u;
            const bf16_t* wrow = static_cast<const bf16_t*>(inject_w.payload.bf16.data) +
                                 static_cast<uint64_t>(row) * kW;
            const bf16_t* nm = normed_m + m * kW;
            float acc = bf16_ptr(wrow + c) * bf16_ptr(nm + c) +
                        bf16_ptr(wrow + c + 1u) * bf16_ptr(nm + c + 1u);
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
            if (lane == 0u) s.red[warp] = acc;
            lds_barrier();
            if (warp == 0u) {
                float bsum = (lane < 8u) ? s.red[lane] : 0.0f;
#pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
                if (lane == 0u) q_scales[kQwen4_35bVerifyInjectScaleOff + m * 64u + u] = bsum;
            }
            lds_barrier();
        }
    }
}

struct HcTestArgs {
    shelf::runtime::WeightSlot down_w;
    shelf::runtime::WeightSlot up_w;
    shelf::runtime::WeightSlot inject_w;
    const bf16_t* normed;
    bf16_t* hc_low;
    float* yprime_split;
    float* q_scales;
    bf16_t* inject_out;
    bf16_t* mixed_out;
    Qwen4_35bCtrl* ctrl;
    uint32_t m_count;
    uint32_t mode;
};

__global__ __launch_bounds__(256) void kernel_hc_parity(HcTestArgs a) {
    __shared__ Qwen4VerifySharedMem s;
    const uint32_t cta = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    uint64_t next_epoch = 0ull;

    if (a.mode == 0u) {
        hc_inject_partials_vec_m(
            a.inject_w, a.normed, a.q_scales, kQwen4_35bVerifyInjectScaleOff, a.m_count, cta, tid);
        hc_down_fast_m(a.down_w, a.normed, a.hc_low, a.yprime_split, a.m_count, s, cta, tid);
        grid_barrier(a.ctrl, next_epoch, tid);
        hc_up_mix_fast_m(
            a.up_w, a.hc_low, a.yprime_split, a.normed, a.q_scales, a.inject_out,
            a.mixed_out, true, a.m_count, s, cta, tid);
    } else if (a.mode == 1u) {
        hc_inject_partials_scalar_only_m(
            a.inject_w, a.normed, a.q_scales, a.m_count, s, cta, tid);
        hc_down_wmma_m(a.down_w, a.normed, a.hc_low, a.yprime_split, a.m_count, false,
                       a.ctrl, next_epoch, s, cta, tid);
        grid_barrier(a.ctrl, next_epoch, tid);
        hc_up_mix_wmma_m(
            a.up_w, a.hc_low, a.yprime_split, a.normed, a.q_scales, a.inject_out,
            a.mixed_out, true, a.m_count, false, s, cta, tid);
    } else {
        hc_inject_partials_scalar_only_m(
            a.inject_w, a.normed, a.q_scales, a.m_count, s, cta, tid);
        hc_down_wmma_m(a.down_w, a.normed, a.hc_low, a.yprime_split, a.m_count, true,
                       a.ctrl, next_epoch, s, cta, tid);
        grid_barrier(a.ctrl, next_epoch, tid);
        hc_up_mix_wmma_m(
            a.up_w, a.hc_low, a.yprime_split, a.normed, a.q_scales, a.inject_out,
            a.mixed_out, true, a.m_count, true, s, cta, tid);
    }
    grid_barrier(a.ctrl, next_epoch, tid);
}

struct CpuHcRef {
    std::vector<float> inject;
    std::vector<float> hc_low;
    std::vector<float> mixed;
};

CpuHcRef compute_cpu_ref(
    uint32_t m_count,
    bool is_i8,
    const std::vector<bf16_t>& normed,
    const std::vector<bf16_t>& inject_w,
    const std::vector<bf16_t>& down_bf16,
    const std::vector<int8_t>& down_i8,
    const std::vector<uint16_t>& down_sc,
    const std::vector<bf16_t>& up_bf16,
    const std::vector<int8_t>& up_i8,
    const std::vector<uint16_t>& up_sc) {
    CpuHcRef ref;
    ref.inject.assign(m_count * 4u, 0.0f);
    ref.hc_low.assign(m_count * 256u, 0.0f);
    ref.mixed.assign(m_count * kH, 0.0f);

    std::vector<float> nf(m_count * kW);
    for (size_t i = 0; i < nf.size(); ++i) nf[i] = host_bf16_to_f32(normed[i]);

    for (uint32_t m = 0u; m < m_count; ++m) {
        const float* x = nf.data() + static_cast<size_t>(m) * kW;
        for (uint32_t r = 0u; r < 4u; ++r) {
            double acc = 0.0;
            const bf16_t* w = inject_w.data() + static_cast<size_t>(r) * kW;
            for (uint32_t c = 0u; c < kW; ++c) acc += double(host_bf16_to_f32(w[c])) * double(x[c]);
            const float v = host_bf16_to_f32(host_f32_to_bf16(static_cast<float>(acc))) * 0.25f;
            ref.inject[m * 4u + r] = host_bf16_to_f32(host_f32_to_bf16(2.0f / (1.0f + std::exp(-v))));
        }

        for (uint32_t r = 0u; r < 256u; ++r) {
            double acc = 0.0;
            if (is_i8) {
                for (uint32_t g = 0u; g < 256u; ++g) {
                    const float sc = f16_bits_to_f32_host(down_sc[r * 256u + g]);
                    double gsum = 0.0;
                    for (uint32_t j = 0u; j < 32u; ++j) {
                        const uint32_t c = g * 32u + j;
                        gsum += double(down_i8[static_cast<size_t>(r) * kW + c]) * double(x[c]);
                    }
                    acc += gsum * double(sc);
                }
            } else {
                const bf16_t* w = down_bf16.data() + static_cast<size_t>(r) * kW;
                for (uint32_t c = 0u; c < kW; ++c) acc += double(host_bf16_to_f32(w[c])) * double(x[c]);
            }
            const float raw = host_bf16_to_f32(host_f32_to_bf16(static_cast<float>(acc)));
            const float v = raw * 0.25f;
            ref.hc_low[m * 256u + r] = host_bf16_to_f32(host_f32_to_bf16(v / (1.0f + std::exp(-v))));
        }

        const float* hcl = ref.hc_low.data() + static_cast<size_t>(m) * 256u;
        for (uint32_t i = 0u; i < kH; ++i) {
            double mix = 0.0;
            for (uint32_t h = 0u; h < kHc; ++h) {
                const uint32_t row = h * kH + i;
                double d = 0.0;
                if (is_i8) {
                    for (uint32_t g = 0u; g < 8u; ++g) {
                        const float sc = f16_bits_to_f32_host(up_sc[row * 8u + g]);
                        double gsum = 0.0;
                        for (uint32_t j = 0u; j < 32u; ++j) {
                            const uint32_t c = g * 32u + j;
                            gsum += double(up_i8[static_cast<size_t>(row) * 256u + c]) * double(hcl[c]);
                        }
                        d += gsum * double(sc);
                    }
                } else {
                    const bf16_t* w = up_bf16.data() + static_cast<size_t>(row) * 256u;
                    for (uint32_t c = 0u; c < 256u; ++c) d += double(host_bf16_to_f32(w[c])) * double(hcl[c]);
                }
                const float up_bf = host_bf16_to_f32(host_f32_to_bf16(static_cast<float>(d)));
                const float gate = 1.0f / (1.0f + std::exp(-up_bf));
                mix += double(gate) * double(x[row]);
            }
            ref.mixed[m * kH + i] = host_bf16_to_f32(host_f32_to_bf16(static_cast<float>(mix * 0.25)));
        }
    }
    return ref;
}

}

int main() {
    shelf_test::TestContext ctx;
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) return 77;
    if (!qwen4_35b_verify_megakernel_supported()) return 77;

    int coop = 0;
    ctx.check(hipDeviceGetAttribute(&coop, hipDeviceAttributeCooperativeLaunch, 0) == hipSuccess && coop != 0,
              "cooperative launch supported");

    constexpr uint32_t kMaxM = 16u;
    std::mt19937 rng(20261216u);
    std::normal_distribution<float> dist_x(0.0f, 1.0f);
    std::normal_distribution<float> dist_w_down(0.0f, 0.04f);
    std::normal_distribution<float> dist_w_up(0.0f, 0.12f);
    std::normal_distribution<float> dist_w_inj(0.0f, 0.03f);
    std::uniform_int_distribution<int> dist_i8(-120, 120);
    std::uniform_real_distribution<float> dist_sc_down(0.0002f, 0.0012f);
    std::uniform_real_distribution<float> dist_sc_up(0.001f, 0.006f);

    std::vector<bf16_t> h_normed(kMaxM * kW);
    for (auto& v : h_normed) v = host_f32_to_bf16(dist_x(rng));
    std::vector<bf16_t> h_inject_w(4u * kW);
    for (auto& v : h_inject_w) v = host_f32_to_bf16(dist_w_inj(rng));
    std::vector<bf16_t> h_down_bf16(256u * kW);
    for (auto& v : h_down_bf16) v = host_f32_to_bf16(dist_w_down(rng));
    std::vector<bf16_t> h_up_bf16(kW * 256u);
    for (auto& v : h_up_bf16) v = host_f32_to_bf16(dist_w_up(rng));

    std::vector<int8_t> h_down_i8(256u * kW);
    for (auto& v : h_down_i8) v = static_cast<int8_t>(dist_i8(rng));
    std::vector<uint16_t> h_down_sc(256u * 256u);
    for (auto& v : h_down_sc) v = f32_to_f16_bits(dist_sc_down(rng));

    std::vector<int8_t> h_up_i8(kW * 256u);
    for (auto& v : h_up_i8) v = static_cast<int8_t>(dist_i8(rng));
    std::vector<uint16_t> h_up_sc(kW * 8u);
    for (auto& v : h_up_sc) v = f32_to_f16_bits(dist_sc_up(rng));

    bf16_t* d_normed = nullptr;
    bf16_t* d_inject_w = nullptr;
    bf16_t* d_down_bf16 = nullptr;
    bf16_t* d_up_bf16 = nullptr;
    uint8_t* d_down_i8 = nullptr;
    uint16_t* d_down_sc = nullptr;
    uint8_t* d_up_i8 = nullptr;
    uint16_t* d_up_sc = nullptr;
    bf16_t* d_hc_low = nullptr;
    float* d_yprime = nullptr;
    float* d_qscales = nullptr;
    bf16_t* d_inject_out = nullptr;
    bf16_t* d_mixed_out = nullptr;
    Qwen4_35bCtrl* d_ctrl = nullptr;

    auto alloc_copy = [&](auto** ptr, const auto& vec) {
        const size_t bytes = vec.size() * sizeof(vec[0]);
        ctx.check(hipMalloc(reinterpret_cast<void**>(ptr), bytes) == hipSuccess, "hipMalloc");
        ctx.check(hipMemcpy(*ptr, vec.data(), bytes, hipMemcpyHostToDevice) == hipSuccess, "hipMemcpy H2D");
    };
    alloc_copy(&d_normed, h_normed);
    alloc_copy(&d_inject_w, h_inject_w);
    alloc_copy(&d_down_bf16, h_down_bf16);
    alloc_copy(&d_up_bf16, h_up_bf16);
    alloc_copy(&d_down_i8, h_down_i8);
    alloc_copy(&d_down_sc, h_down_sc);
    alloc_copy(&d_up_i8, h_up_i8);
    alloc_copy(&d_up_sc, h_up_sc);

    const size_t qscales_floats = static_cast<size_t>(kQwen4_35bVerifyInjectScaleOff) + kMaxM * 64u;
    const size_t yprime_floats = static_cast<size_t>(kMaxM) * 16384u;
    ctx.check(hipMalloc(&d_hc_low, kMaxM * 256u * sizeof(bf16_t)) == hipSuccess, "malloc hc_low");
    ctx.check(hipMalloc(&d_yprime, yprime_floats * sizeof(float)) == hipSuccess, "malloc yprime");
    ctx.check(hipMalloc(&d_qscales, qscales_floats * sizeof(float)) == hipSuccess, "malloc qscales");
    ctx.check(hipMalloc(&d_inject_out, kMaxM * 256u * sizeof(bf16_t)) == hipSuccess, "malloc inject_out");
    ctx.check(hipMalloc(&d_mixed_out, kMaxM * kH * sizeof(bf16_t)) == hipSuccess, "malloc mixed_out");
    ctx.check(hipMalloc(&d_ctrl, sizeof(Qwen4_35bCtrl)) == hipSuccess, "malloc ctrl");

    shelf::runtime::WeightSlot w_inj{};
    w_inj.format = shelf::quantization::WeightFormat::Bf16;
    w_inj.rows = 4u;
    w_inj.cols = kW;
    w_inj.payload.bf16.data = d_inject_w;

    shelf::runtime::WeightSlot w_down_bf{};
    w_down_bf.format = shelf::quantization::WeightFormat::Bf16;
    w_down_bf.rows = 256u;
    w_down_bf.cols = kW;
    w_down_bf.payload.bf16.data = d_down_bf16;

    shelf::runtime::WeightSlot w_up_bf{};
    w_up_bf.format = shelf::quantization::WeightFormat::Bf16;
    w_up_bf.rows = kW;
    w_up_bf.cols = 256u;
    w_up_bf.payload.bf16.data = d_up_bf16;

    shelf::runtime::WeightSlot w_down_i8{};
    w_down_i8.format = shelf::quantization::WeightFormat::Int8W32;
    w_down_i8.rows = 256u;
    w_down_i8.cols = kW;
    w_down_i8.payload.block.codes = d_down_i8;
    w_down_i8.payload.block.scales = d_down_sc;

    shelf::runtime::WeightSlot w_up_i8{};
    w_up_i8.format = shelf::quantization::WeightFormat::Int8W32;
    w_up_i8.rows = kW;
    w_up_i8.cols = 256u;
    w_up_i8.payload.block.codes = d_up_i8;
    w_up_i8.payload.block.scales = d_up_sc;

    const uint32_t test_ms[] = {1u, 2u, 3u, 4u, 5u, 6u, 8u, 16u};
    for (uint32_t m_count : test_ms) {
        for (int i8_flag = 0; i8_flag <= 1; ++i8_flag) {
            const bool is_i8 = (i8_flag != 0);
            const CpuHcRef ref = compute_cpu_ref(
                m_count, is_i8, h_normed, h_inject_w,
                h_down_bf16, h_down_i8, h_down_sc,
                h_up_bf16, h_up_i8, h_up_sc);

            std::vector<uint32_t> modes;
            if (m_count <= kQwen4_35bHcFastMaxM) modes.push_back(0u);
            modes.push_back(1u);
            if (is_i8) modes.push_back(2u);

            for (uint32_t mode : modes) {
                ctx.check(hipMemset(d_hc_low, 0x5A, kMaxM * 256u * sizeof(bf16_t)) == hipSuccess, "memset hc_low");
                ctx.check(hipMemset(d_yprime, 0x5A, yprime_floats * sizeof(float)) == hipSuccess, "memset yprime");
                ctx.check(hipMemset(d_qscales, 0x5A, qscales_floats * sizeof(float)) == hipSuccess, "memset qscales");
                ctx.check(hipMemset(d_inject_out, 0x5A, kMaxM * 256u * sizeof(bf16_t)) == hipSuccess, "memset inject");
                ctx.check(hipMemset(d_mixed_out, 0x5A, kMaxM * kH * sizeof(bf16_t)) == hipSuccess, "memset mixed");

                HcTestArgs ka{};
                ka.down_w = is_i8 ? w_down_i8 : w_down_bf;
                ka.up_w = is_i8 ? w_up_i8 : w_up_bf;
                ka.inject_w = w_inj;
                ka.normed = d_normed;
                ka.hc_low = d_hc_low;
                ka.yprime_split = d_yprime;
                ka.q_scales = d_qscales;
                ka.inject_out = d_inject_out;
                ka.mixed_out = d_mixed_out;
                ka.ctrl = d_ctrl;
                ka.m_count = m_count;
                ka.mode = mode;

                // 他の CTA が先に到着しても加算を失わないよう、起動前に初期化する。
                if (!ctx.check(hipMemset(d_ctrl, 0, sizeof(*d_ctrl)) == hipSuccess, "reset grid barrier")) {
                    break;
                }
                void* kargs[] = {&ka};
                const hipError_t lerr = hipLaunchCooperativeKernel(
                    reinterpret_cast<const void*>(&kernel_hc_parity),
                    dim3(kGrid), dim3(kThreads), kargs, 0, nullptr);
                ctx.check(lerr == hipSuccess, "hipLaunchCooperativeKernel hc parity");
                ctx.check(hipDeviceSynchronize() == hipSuccess, "hipDeviceSynchronize hc parity");

                std::vector<bf16_t> got_inj(m_count * 256u);
                std::vector<bf16_t> got_mix(m_count * kH);
                ctx.check(hipMemcpy(got_inj.data(), d_inject_out, got_inj.size() * sizeof(bf16_t),
                                    hipMemcpyDeviceToHost) == hipSuccess, "D2H inject");
                ctx.check(hipMemcpy(got_mix.data(), d_mixed_out, got_mix.size() * sizeof(bf16_t),
                                    hipMemcpyDeviceToHost) == hipSuccess, "D2H mixed");

                bool finite = true;
                double inj_max_abs = 0.0;
                for (uint32_t m = 0u; m < m_count; ++m) {
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        const double g = host_bf16_to_f32(got_inj[m * 256u + r]);
                        const double e = ref.inject[m * 4u + r];
                        finite = finite && std::isfinite(g) && std::isfinite(e);
                        inj_max_abs = std::max(inj_max_abs, std::abs(g - e));
                    }
                }
                double mix_max_abs = 0.0;
                double diff_sq = 0.0;
                double ref_sq = 0.0;
                uint32_t worst_m = 0u, worst_i = 0u;
                float worst_got = 0.0f, worst_ref = 0.0f;
                for (uint32_t m = 0u; m < m_count; ++m) {
                    for (uint32_t i = 0u; i < kH; ++i) {
                        const float g = host_bf16_to_f32(got_mix[m * kH + i]);
                        const float e = ref.mixed[m * kH + i];
                        finite = finite && std::isfinite(g) && std::isfinite(e);
                        const double d = std::abs(double(g) - double(e));
                        if (d > mix_max_abs) {
                            mix_max_abs = d;
                            worst_m = m;
                            worst_i = i;
                            worst_got = g;
                            worst_ref = e;
                        }
                        diff_sq += (double(g) - double(e)) * (double(g) - double(e));
                        ref_sq += double(e) * double(e);
                    }
                }
                const double rel_l2 = ref_sq > 0.0 ? std::sqrt(diff_sq / ref_sq) : 0.0;
                const char* mname = (mode == 0u) ? "fast" : (mode == 1u ? "wmma_unfused" : "wmma_fused");
                std::printf("[HC m=%u fmt=%s mode=%s] inj_max=%.6f mix_max=%.6f rel_l2=%.6f worst=(m=%u,i=%u got=%.5f ref=%.5f)\n",
                            m_count, is_i8 ? "Int8W32" : "BF16", mname,
                            inj_max_abs, mix_max_abs, rel_l2, worst_m, worst_i, worst_got, worst_ref);
                ctx.check(finite, "HC outputs and reference are finite");
                ctx.check(inj_max_abs <= 0.005, "HC inject parity vs F32 ref");
                ctx.check(mix_max_abs <= 0.01 && rel_l2 <= 0.001, "HC mixed parity vs F32 ref");
            }
        }
    }

    (void)hipFree(d_normed);
    (void)hipFree(d_inject_w);
    (void)hipFree(d_down_bf16);
    (void)hipFree(d_up_bf16);
    (void)hipFree(d_down_i8);
    (void)hipFree(d_down_sc);
    (void)hipFree(d_up_i8);
    (void)hipFree(d_up_sc);
    (void)hipFree(d_hc_low);
    (void)hipFree(d_yprime);
    (void)hipFree(d_qscales);
    (void)hipFree(d_inject_out);
    (void)hipFree(d_mixed_out);
    (void)hipFree(d_ctrl);
    return ctx.finish("test_qwen4_35b_hc_parity_gpu");
}
