#include <shelf/kernels/optimized/rmsnorm.h>
#include <shelf/core/memory/types.h>
#include <shelf/kernels/fused/tp_combine.h>

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", what);
    }
}

shelf::bf16_t to_bf16(float value) {
    return shelf::bf16_t{
        static_cast<std::uint16_t>(__bfloat16_as_ushort(__float2bfloat16(value)))};
}

float from_bf16(shelf::bf16_t value) {
    const std::uint32_t bits = static_cast<std::uint32_t>(value.data) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

template <typename T>
T* alloc(std::size_t count) {
    T* p = nullptr;
    if (hipMalloc(reinterpret_cast<void**>(&p), count * sizeof(T)) != hipSuccess) {
        std::printf("FAIL hipMalloc %zu\n", count * sizeof(T));
        std::exit(1);
    }
    return p;
}

template <typename T>
void upload(T* dst, const std::vector<T>& src) {
    if (hipMemcpy(dst, src.data(), src.size() * sizeof(T), hipMemcpyHostToDevice) !=
        hipSuccess) {
        std::printf("FAIL upload %zu\n", src.size());
        std::exit(1);
    }
}

template <typename T>
void download(T* dst, const T* src, std::size_t count) {
    if (hipMemcpy(dst, src, count * sizeof(T), hipMemcpyDeviceToHost) != hipSuccess) {
        std::printf("FAIL download %zu\n", count);
        std::exit(1);
    }
}

void test_residual() {
    constexpr std::uint32_t kRows = 4;
    constexpr std::uint32_t kFeatures = 16;
    std::vector<shelf::bf16_t> own(kRows * kFeatures);
    std::vector<shelf::bf16_t> peer(kRows * kFeatures);
    std::vector<shelf::bf16_t> residual(kRows * kFeatures);
    for (std::uint32_t i = 0; i < kRows * kFeatures; ++i) {
        own[i] = to_bf16(static_cast<float>(i) * 0.25f);
        peer[i] = to_bf16(static_cast<float>(i) * 0.5f);
        residual[i] = to_bf16(static_cast<float>(i) * 0.125f);
    }

    shelf::bf16_t* d_own = alloc<shelf::bf16_t>(own.size());
    shelf::bf16_t* d_peer = alloc<shelf::bf16_t>(peer.size());
    shelf::bf16_t* d_residual = alloc<shelf::bf16_t>(residual.size());
    shelf::bf16_t* d_out = alloc<shelf::bf16_t>(own.size());
    void** d_peers = alloc<void*>(1);
    upload(d_own, own);
    upload(d_peer, peer);
    upload(d_residual, residual);
    std::vector<void*> peers{static_cast<void*>(d_peer)};
    upload(d_peers, peers);

    shelf::kernel::TpSumResidualArgs args;
    args.out = d_out;
    args.own = d_own;
    args.peers = d_peers;
    args.peer_count = 1;
    args.residual = d_residual;
    args.rows = kRows;
    args.features = kFeatures;
    args.combine_stride = kFeatures;
    args.residual_stride = kFeatures;
    args.output_stride = kFeatures;
    check(shelf::kernel::launch_tp_sum_residual_bf16(args, nullptr) == hipSuccess,
          "residual launch");
    check(hipDeviceSynchronize() == hipSuccess, "residual sync");

    std::vector<shelf::bf16_t> out(own.size());
    download(out.data(), d_out, out.size());
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    for (std::uint32_t i = 0; i < kRows * kFeatures; ++i) {
        const float want = from_bf16(own[i]) + from_bf16(peer[i]) + from_bf16(residual[i]);
        const float error = std::fabs(from_bf16(out[i]) - want);
        max_abs = std::fmax(max_abs, error);
        max_rel = std::fmax(max_rel, error / std::fmax(1.0f, std::fabs(want)));
    }
    check(max_abs <= 0.02f || max_rel <= 0.02f, "residual matches the CPU reference");
    std::printf("residual max_abs=%g max_rel=%g\n", max_abs, max_rel);

    (void)hipFree(d_own);
    (void)hipFree(d_peer);
    (void)hipFree(d_residual);
    (void)hipFree(d_out);
    (void)hipFree(d_peers);
}

void test_hyper_apply() {
    constexpr std::uint32_t kRows = 4;
    constexpr std::uint32_t kHidden = 16;
    constexpr std::uint32_t kHc = 2;
    constexpr std::uint32_t kWidth = kHc * kHidden;
    std::vector<shelf::bf16_t> own(kRows * kHidden);
    std::vector<shelf::bf16_t> peer(kRows * kHidden);
    std::vector<shelf::bf16_t> raw(kRows * kWidth);
    std::vector<shelf::bf16_t> injection(kRows * kHc);
    for (std::uint32_t i = 0; i < kRows * kHidden; ++i) {
        own[i] = to_bf16(static_cast<float>(i) * 0.25f);
        peer[i] = to_bf16(static_cast<float>(i) * 0.5f);
    }
    for (std::uint32_t i = 0; i < kRows * kWidth; ++i) {
        raw[i] = to_bf16(static_cast<float>(i) * 0.125f);
    }
    for (std::uint32_t i = 0; i < kRows * kHc; ++i) {
        injection[i] = to_bf16(0.5f + 0.25f * static_cast<float>(i % kHc));
    }

    shelf::bf16_t* d_own = alloc<shelf::bf16_t>(own.size());
    shelf::bf16_t* d_peer = alloc<shelf::bf16_t>(peer.size());
    shelf::bf16_t* d_raw = alloc<shelf::bf16_t>(raw.size());
    shelf::bf16_t* d_injection = alloc<shelf::bf16_t>(injection.size());
    shelf::bf16_t* d_out = alloc<shelf::bf16_t>(raw.size());
    void** d_peers = alloc<void*>(1);
    upload(d_own, own);
    upload(d_peer, peer);
    upload(d_raw, raw);
    upload(d_injection, injection);
    std::vector<void*> peers{static_cast<void*>(d_peer)};
    upload(d_peers, peers);

    shelf::kernel::TpSumHyperApplyArgs args;
    args.out = d_out;
    args.own = d_own;
    args.peers = d_peers;
    args.peer_count = 1;
    args.raw = d_raw;
    args.injection = d_injection;
    args.rows = kRows;
    args.hidden = kHidden;
    args.hc = kHc;
    args.combine_stride = kHidden;
    args.raw_stride = kWidth;
    args.injection_stride = kHc;
    args.output_stride = kWidth;
    check(shelf::kernel::launch_tp_sum_hyper_apply_bf16(args, nullptr) == hipSuccess,
          "hyper apply launch");
    check(hipDeviceSynchronize() == hipSuccess, "hyper apply sync");

    std::vector<shelf::bf16_t> out(raw.size());
    download(out.data(), d_out, out.size());
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    for (std::uint32_t r = 0; r < kRows; ++r) {
        for (std::uint32_t h = 0; h < kHc; ++h) {
            for (std::uint32_t i = 0; i < kHidden; ++i) {
                const float y = from_bf16(own[r * kHidden + i]) +
                                from_bf16(peer[r * kHidden + i]);
                const float want = from_bf16(raw[r * kWidth + h * kHidden + i]) +
                                   y * from_bf16(injection[r * kHc + h]);
                const float error =
                    std::fabs(from_bf16(out[r * kWidth + h * kHidden + i]) - want);
                max_abs = std::fmax(max_abs, error);
                max_rel = std::fmax(max_rel, error / std::fmax(1.0f, std::fabs(want)));
            }
        }
    }
    check(max_abs <= 0.02f || max_rel <= 0.02f, "hyper apply matches the CPU reference");
    std::printf("hyper apply max_abs=%g max_rel=%g\n", max_abs, max_rel);

    (void)hipFree(d_own);
    (void)hipFree(d_peer);
    (void)hipFree(d_raw);
    (void)hipFree(d_injection);
    (void)hipFree(d_out);
    (void)hipFree(d_peers);
}

void test_hyper_apply_rmsnorm(std::uint32_t peer_count, std::uint32_t kHidden) {
    constexpr std::uint32_t kRows = 4;
    constexpr std::uint32_t kHc = 4;
    const std::uint32_t kWidth = kHc * kHidden;
    constexpr float kEps = 1e-6f;

    std::vector<shelf::bf16_t> own(kRows * kHidden);
    std::vector<std::vector<shelf::bf16_t>> peers_h(peer_count, std::vector<shelf::bf16_t>(kRows * kHidden));
    std::vector<shelf::bf16_t> raw(kRows * kWidth);
    std::vector<shelf::bf16_t> injection(kRows * kHc);
    std::vector<shelf::bf16_t> weight(kWidth);

    for (std::uint32_t i = 0; i < kRows * kHidden; ++i) {
        own[i] = to_bf16(std::sin(static_cast<float>(i) * 0.013f) * 0.5f);
        for (std::uint32_t p = 0; p < peer_count; ++p) {
            peers_h[p][i] = to_bf16(std::cos(static_cast<float>(i + p * 31u) * 0.017f) * 0.35f);
        }
    }
    for (std::uint32_t i = 0; i < kRows * kWidth; ++i) {
        raw[i] = to_bf16(std::sin(static_cast<float>(i) * 0.007f) * 1.25f);
    }
    for (std::uint32_t i = 0; i < kRows * kHc; ++i) {
        injection[i] = to_bf16(0.4f + 0.15f * static_cast<float>(i % kHc));
    }
    for (std::uint32_t i = 0; i < kWidth; ++i) {
        weight[i] = to_bf16(0.05f * std::sin(static_cast<float>(i) * 0.011f));
    }

    shelf::bf16_t* d_own = alloc<shelf::bf16_t>(own.size());
    std::vector<shelf::bf16_t*> d_peer_bufs(peer_count, nullptr);
    std::vector<void*> peer_ptrs(peer_count, nullptr);
    for (std::uint32_t p = 0; p < peer_count; ++p) {
        d_peer_bufs[p] = alloc<shelf::bf16_t>(peers_h[p].size());
        upload(d_peer_bufs[p], peers_h[p]);
        peer_ptrs[p] = d_peer_bufs[p];
    }
    void** d_peers = alloc<void*>(peer_count);
    shelf::bf16_t* d_raw = alloc<shelf::bf16_t>(raw.size());
    shelf::bf16_t* d_injection = alloc<shelf::bf16_t>(injection.size());
    shelf::bf16_t* d_weight = alloc<shelf::bf16_t>(weight.size());
    shelf::bf16_t* d_out = alloc<shelf::bf16_t>(raw.size());
    shelf::bf16_t* d_norm_out = alloc<shelf::bf16_t>(raw.size());

    upload(d_own, own);
    upload(d_peers, peer_ptrs);
    upload(d_raw, raw);
    upload(d_injection, injection);
    upload(d_weight, weight);

    shelf::kernel::TpSumHyperApplyRmsNormArgs args{};
    args.out = d_out;
    args.norm_out = d_norm_out;
    args.own = d_own;
    args.peers = d_peers;
    args.peer_count = peer_count;
    args.raw = d_raw;
    args.injection = d_injection;
    args.norm_weight = d_weight;
    args.rows = kRows;
    args.hidden = kHidden;
    args.hc = kHc;
    args.combine_stride = kHidden;
    args.raw_stride = kWidth;
    args.injection_stride = kHc;
    args.output_stride = kWidth;
    args.norm_output_stride = kWidth;
    args.eps = kEps;

    check(shelf::kernel::launch_tp_sum_hyper_apply_rmsnorm_bf16(args, nullptr) == hipSuccess,
          "hyper apply rmsnorm launch");
    check(hipDeviceSynchronize() == hipSuccess, "hyper apply rmsnorm sync");

    std::vector<shelf::bf16_t> out(raw.size());
    std::vector<shelf::bf16_t> norm_out(raw.size());
    download(out.data(), d_out, out.size());
    download(norm_out.data(), d_norm_out, norm_out.size());

    float max_apply = 0.0f;
    float max_norm = 0.0f;
    for (std::uint32_t r = 0; r < kRows; ++r) {
        for (std::uint32_t h = 0; h < kHc; ++h) {
            std::vector<float> applied(kHidden);
            double ss = 0.0;
            for (std::uint32_t i = 0; i < kHidden; ++i) {
                float y = from_bf16(own[r * kHidden + i]);
                for (std::uint32_t p = 0; p < peer_count; ++p) y += from_bf16(peers_h[p][r * kHidden + i]);
                const float app = from_bf16(raw[r * kWidth + h * kHidden + i]) +
                                  y * from_bf16(injection[r * kHc + h]);
                const float app_bf = from_bf16(to_bf16(app));
                applied[i] = app_bf;
                ss += static_cast<double>(app_bf) * static_cast<double>(app_bf);
                max_apply = std::fmax(max_apply, std::fabs(from_bf16(out[r * kWidth + h * kHidden + i]) - app_bf));
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(kHidden) + static_cast<double>(kEps)));
            for (std::uint32_t i = 0; i < kHidden; ++i) {
                const float want = applied[i] * inv * (1.0f + from_bf16(weight[h * kHidden + i]));
                max_norm = std::fmax(max_norm, std::fabs(from_bf16(norm_out[r * kWidth + h * kHidden + i]) - want));
            }
        }
    }
    check(max_apply <= 0.02f, "hyper apply rmsnorm apply output matches CPU reference");
    check(max_norm <= 0.03f, "hyper apply rmsnorm norm output matches CPU reference");
    std::printf("hyper apply rmsnorm (peers=%u) max_apply=%g max_norm=%g\n",
                peer_count, max_apply, max_norm);

    shelf::bf16_t* d_ref_out = alloc<shelf::bf16_t>(raw.size());
    shelf::kernel::TpSumHyperApplyArgs ref_args{};
    ref_args.out = d_ref_out;
    ref_args.own = d_own;
    ref_args.peers = d_peers;
    ref_args.peer_count = peer_count;
    ref_args.self_rank = args.self_rank;
    ref_args.raw = d_raw;
    ref_args.injection = d_injection;
    ref_args.rows = kRows;
    ref_args.hidden = kHidden;
    ref_args.hc = kHc;
    ref_args.combine_stride = kHidden;
    ref_args.raw_stride = kWidth;
    ref_args.injection_stride = kHc;
    ref_args.output_stride = kWidth;
    check(shelf::kernel::launch_tp_sum_hyper_apply_bf16(ref_args, nullptr) == hipSuccess,
          "ref hyper apply launch");
    check(hipDeviceSynchronize() == hipSuccess, "ref sync");
    std::vector<shelf::bf16_t> ref_out(raw.size());
    download(ref_out.data(), d_ref_out, ref_out.size());
    std::size_t bit_diff_apply = 0u;
    for (std::size_t i = 0u; i < raw.size(); ++i) {
        if (out[i].data != ref_out[i].data) ++bit_diff_apply;
    }
    check(bit_diff_apply == 0u,
          "hyper apply rmsnorm apply output is bit-exact with unfused hyper apply");
    std::printf("hyper apply rmsnorm bit_diff apply=%zu\n", bit_diff_apply);

    using namespace shelf::kernel;
    check(launch_rmsnorm(d_ref_out, RmsNormDataType::BF16, d_weight, RmsNormDataType::BF16,
                         RmsNormWeightLayout::PER_FEATURE, RmsNormWeightMode::ONE_PLUS,
                         d_norm_out, RmsNormDataType::BF16, kRows, kWidth, kHidden,
                         kWidth, kWidth, kEps, nullptr) == hipSuccess, "reference RMSNorm");
    download(ref_out.data(), d_norm_out, ref_out.size());
    for (std::size_t i = 0; i < ref_out.size(); ++i) {
        if (ref_out[i].data != norm_out[i].data) {
            check(false, "norm output matches standalone RMSNorm bit for bit");
            break;
        }
    }

    constexpr std::uint32_t kSplitRow = kRows / 2u;
    std::vector<float> part_lo_f32(kSplitRow * kHidden);
    std::vector<float> part_hi_f32((kRows - kSplitRow) * kHidden);
    for (std::uint32_t r = 0; r < kRows; ++r) {
        for (std::uint32_t i = 0; i < kHidden; ++i) {
            float y = from_bf16(own[r * kHidden + i]);
            for (std::uint32_t p = 0; p < peer_count; ++p) y += from_bf16(peers_h[p][r * kHidden + i]);
            if (r < kSplitRow) part_lo_f32[r * kHidden + i] = y;
            else part_hi_f32[(r - kSplitRow) * kHidden + i] = y;
        }
    }
    float* d_part0 = alloc<float>(part_lo_f32.size());
    float* d_part1 = alloc<float>(part_hi_f32.size());
    upload(d_part0, part_lo_f32);
    upload(d_part1, part_hi_f32);

    shelf::kernel::TpSplitHyperApplyArgs sargs{};
    sargs.out = d_out;
    sargs.norm_out = d_norm_out;
    sargs.src_lo = d_part0;
    sargs.src_hi = d_part1;
    sargs.split_row = kSplitRow;
    sargs.raw = d_raw;
    sargs.injection = d_injection;
    sargs.norm_weight = d_weight;
    sargs.rows = kRows;
    sargs.hidden = kHidden;
    sargs.hc = kHc;
    sargs.lo_stride = kHidden;
    sargs.hi_stride = kHidden;
    sargs.raw_stride = kWidth;
    sargs.injection_stride = kHc;
    sargs.output_stride = kWidth;
    sargs.norm_output_stride = kWidth;
    sargs.eps = kEps;
    sargs.with_rmsnorm = true;
    sargs.src_is_f32 = true;

    check(shelf::kernel::launch_tp_split_hyper_apply_bf16(sargs, nullptr) == hipSuccess,
          "split hyper apply rmsnorm f32 launch");
    check(hipDeviceSynchronize() == hipSuccess, "split hyper apply rmsnorm f32 sync");
    std::vector<shelf::bf16_t> sout(raw.size());
    std::vector<shelf::bf16_t> snorm(raw.size());
    download(sout.data(), d_out, sout.size());
    download(snorm.data(), d_norm_out, snorm.size());
    std::size_t sbit_apply = 0u;
    std::size_t sbit_norm = 0u;
    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (sout[i].data != out[i].data) ++sbit_apply;
        if (snorm[i].data != norm_out[i].data) ++sbit_norm;
    }
    check(sbit_apply == 0u && sbit_norm == 0u,
          "split hyper apply rmsnorm f32 is bit-exact with direct fused combine");
    std::printf("split hyper apply rmsnorm f32 bit_diff apply=%zu norm=%zu\n",
                sbit_apply, sbit_norm);

    (void)hipFree(d_ref_out);
    (void)hipFree(d_part0);
    (void)hipFree(d_part1);
    (void)hipFree(d_own);
    for (auto* p : d_peer_bufs) (void)hipFree(p);
    (void)hipFree(d_peers);
    (void)hipFree(d_raw);
    (void)hipFree(d_injection);
    (void)hipFree(d_weight);
    (void)hipFree(d_out);
    (void)hipFree(d_norm_out);
}

}  // namespace

int main() {
    test_residual();
    test_hyper_apply();
    test_hyper_apply_rmsnorm(1u, 2560u);
    for (auto width : {255u, 2560u, 4096u, 5120u}) test_hyper_apply_rmsnorm(3u, width);
    std::printf(g_fail == 0 ? "PASS\n" : "FAIL (%d)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
