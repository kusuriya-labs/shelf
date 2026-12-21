#include "support/test_harness.h"

#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/memory/types.h>
#include <shelf/kernels/arch/hyper_connection/hyper_connection.h>
#include <shelf/kernels/optimized/linear/lm_head_int8.h>
#include <shelf/kernels/optimized/rmsnorm.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

shelf_test::TestContext context;
using shelf_test::bf16_to_f32;

std::vector<shelf::bf16_t> random_bf16(std::size_t count, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<shelf::bf16_t> out(count);
    for (auto& value : out) value.data = shelf::f32_to_bf16_rne(dist(rng));
    return out;
}

}  // namespace

int main() {
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count <= 0) return 77;
    constexpr std::uint32_t kRows = 3;
    constexpr std::uint32_t kHc = 4;
    constexpr std::uint32_t kHidden = 128;
    constexpr std::uint32_t kWidth = kHc * kHidden;

    std::mt19937 rng(1234);
    const auto gate = random_bf16(kRows * kWidth, rng);
    const auto normed = random_bf16(kRows * kWidth, rng);
    const auto raw = random_bf16(kRows * kWidth, rng);
    const auto y = random_bf16(kRows * kHidden, rng);
    const auto injection = random_bf16(kRows * kHc, rng);

    std::vector<float> want_mix(kRows * kHidden);
    for (std::uint32_t row = 0; row < kRows; ++row) {
        for (std::uint32_t i = 0; i < kHidden; ++i) {
            float acc = 0.0f;
            for (std::uint32_t h = 0; h < kHc; ++h) {
                const std::uint32_t offset = row * kWidth + h * kHidden + i;
                const float g = bf16_to_f32(gate[offset].data);
                const float sigmoid = 1.0f / (1.0f + std::exp(-g));
                acc += sigmoid * bf16_to_f32(normed[offset].data);
            }
            want_mix[row * kHidden + i] = acc / static_cast<float>(kHc);
        }
    }
    std::vector<float> want_apply(kRows * kWidth);
    for (std::uint32_t row = 0; row < kRows; ++row) {
        for (std::uint32_t h = 0; h < kHc; ++h) {
            const float scale = bf16_to_f32(injection[row * kHc + h].data);
            for (std::uint32_t i = 0; i < kHidden; ++i) {
                const std::uint32_t offset = row * kWidth + h * kHidden + i;
                want_apply[offset] = bf16_to_f32(raw[offset].data) +
                                     bf16_to_f32(y[row * kHidden + i].data) * scale;
            }
        }
    }

    void* d_gate = nullptr;
    void* d_normed = nullptr;
    void* d_mix = nullptr;
    void* d_raw = nullptr;
    void* d_y = nullptr;
    void* d_injection = nullptr;
    void* d_apply = nullptr;
    context.check(hipMalloc(&d_gate, gate.size() * sizeof(shelf::bf16_t)) == hipSuccess,
          "hipMalloc gate");
    context.check(hipMalloc(&d_normed, normed.size() * sizeof(shelf::bf16_t)) == hipSuccess,
          "hipMalloc normed");
    context.check(hipMalloc(&d_mix, kRows * kHidden * sizeof(shelf::bf16_t)) == hipSuccess,
          "hipMalloc mix");
    context.check(hipMalloc(&d_raw, raw.size() * sizeof(shelf::bf16_t)) == hipSuccess,
          "hipMalloc raw");
    context.check(hipMalloc(&d_y, y.size() * sizeof(shelf::bf16_t)) == hipSuccess, "hipMalloc y");
    context.check(hipMalloc(&d_injection, injection.size() * sizeof(shelf::bf16_t)) == hipSuccess,
          "hipMalloc injection");
    context.check(hipMalloc(&d_apply, kRows * kWidth * sizeof(shelf::bf16_t)) == hipSuccess,
          "hipMalloc apply");

    context.check(hipMemcpy(d_gate, gate.data(), gate.size() * sizeof(shelf::bf16_t),
                    hipMemcpyHostToDevice) == hipSuccess, "h2d d_gate");
    context.check(hipMemcpy(d_normed, normed.data(), normed.size() * sizeof(shelf::bf16_t),
          hipMemcpyHostToDevice) == hipSuccess, "h2d d_normed");
    context.check(hipMemcpy(d_raw, raw.data(), raw.size() * sizeof(shelf::bf16_t),
                    hipMemcpyHostToDevice) == hipSuccess, "h2d d_raw");
    context.check(hipMemcpy(d_y, y.data(), y.size() * sizeof(shelf::bf16_t),
                    hipMemcpyHostToDevice) == hipSuccess, "h2d d_y");
    context.check(hipMemcpy(d_injection, injection.data(), injection.size() * sizeof(shelf::bf16_t),
          hipMemcpyHostToDevice) == hipSuccess, "h2d d_injection");

    shelf::kernel::HyperMixArgs mix_args;
    mix_args.gate = d_gate;
    mix_args.normed = d_normed;
    mix_args.output = d_mix;
    mix_args.rows = kRows;
    mix_args.hc = kHc;
    mix_args.hidden = kHidden;
    mix_args.gate_stride = kWidth;
    mix_args.normed_stride = kWidth;
    mix_args.output_stride = kHidden;
    mix_args.sigmoid_gate = 1;
    context.check(shelf::kernel::launch_hyper_mix(mix_args, nullptr) == hipSuccess,
          "hyper mix launch");
    context.check(hipDeviceSynchronize() == hipSuccess, "hyper mix sync");

    shelf::kernel::HyperApplyArgs apply_args;
    apply_args.raw = d_raw;
    apply_args.y = d_y;
    apply_args.injection = d_injection;
    apply_args.output = d_apply;
    apply_args.rows = kRows;
    apply_args.hc = kHc;
    apply_args.hidden = kHidden;
    apply_args.raw_stride = kWidth;
    apply_args.y_stride = kHidden;
    apply_args.injection_stride = kHc;
    apply_args.output_stride = kWidth;
    context.check(shelf::kernel::launch_hyper_apply(apply_args, nullptr) == hipSuccess,
          "hyper apply launch");
    context.check(hipDeviceSynchronize() == hipSuccess, "hyper apply sync");

    std::vector<shelf::bf16_t> got_mix(kRows * kHidden);
    std::vector<shelf::bf16_t> got_apply(kRows * kWidth);
    context.check(hipMemcpy(got_mix.data(), d_mix, got_mix.size() * sizeof(shelf::bf16_t),
          hipMemcpyDeviceToHost) == hipSuccess, "d2h got_mix.data()");
    context.check(hipMemcpy(got_apply.data(), d_apply, got_apply.size() * sizeof(shelf::bf16_t),
          hipMemcpyDeviceToHost) == hipSuccess, "d2h got_apply.data()");

    double max_mix = 0.0;
    double max_apply = 0.0;
    for (std::size_t i = 0; i < got_mix.size(); ++i) {
        max_mix = std::max(max_mix,
                           std::fabs(static_cast<double>(bf16_to_f32(got_mix[i].data)) -
                                     want_mix[i]));
    }
    for (std::size_t i = 0; i < got_apply.size(); ++i) {
        max_apply = std::max(max_apply,
                             std::fabs(static_cast<double>(bf16_to_f32(got_apply[i].data)) -
                                       want_apply[i]));
    }
    void* d_inject_in = nullptr;
    void* d_inject_out = nullptr;
    context.check(hipMalloc(&d_inject_in, kRows * kHc * sizeof(shelf::bf16_t)) == hipSuccess,
          "hipMalloc inject in");
    context.check(hipMalloc(&d_inject_out, kRows * kHc * sizeof(shelf::bf16_t)) == hipSuccess,
          "hipMalloc inject out");
    const auto inject_logits = random_bf16(kRows * kHc, rng);
    context.check(hipMemcpy(d_inject_in, inject_logits.data(),
                    inject_logits.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) ==
              hipSuccess,
          "h2d d_inject_in");
    shelf::kernel::HyperInjectArgs inject_args;
    inject_args.input = d_inject_in;
    inject_args.output = d_inject_out;
    inject_args.rows = kRows;
    inject_args.hc = kHc;
    inject_args.input_stride = kHc;
    inject_args.output_stride = kHc;
    inject_args.scale = 2.0f;
    inject_args.inverse_hc = 1.0f / static_cast<float>(kHc);
    context.check(shelf::kernel::launch_hyper_inject(inject_args, nullptr) == hipSuccess,
          "hyper inject launch");
    context.check(hipDeviceSynchronize() == hipSuccess, "hyper inject sync");
    std::vector<shelf::bf16_t> got_inject(kRows * kHc);
    context.check(hipMemcpy(got_inject.data(), d_inject_out, got_inject.size() * sizeof(shelf::bf16_t),
          hipMemcpyDeviceToHost) == hipSuccess, "d2h got_inject.data()");
    double max_inject = 0.0;
    for (std::size_t i = 0; i < got_inject.size(); ++i) {
        const float x = bf16_to_f32(inject_logits[i].data) /
                        static_cast<float>(kHc);
        const float want = 2.0f / (1.0f + std::exp(-x));
        max_inject = std::max<double>(
            max_inject, std::fabs(static_cast<double>(bf16_to_f32(got_inject[i].data)) -
                                  want));
    }
    std::fprintf(stderr, "hyper inject max_abs=%g\n", max_inject);
    context.check(max_inject <= 2.0e-2, "hyper inject matches the CPU reference");
    (void)hipFree(d_inject_in);
    (void)hipFree(d_inject_out);

    std::fprintf(stderr, "hyper mix max_abs=%g apply max_abs=%g\n", max_mix, max_apply);
    context.check(max_mix <= 2.0e-2, "hyper mix matches the CPU reference");
    context.check(max_apply <= 2.0e-2, "hyper apply matches the CPU reference");

    (void)hipFree(d_gate);
    (void)hipFree(d_normed);
    (void)hipFree(d_mix);
    (void)hipFree(d_raw);
    (void)hipFree(d_y);
    (void)hipFree(d_injection);
    (void)hipFree(d_apply);

    {
        constexpr std::uint32_t rows = 33u;
        const auto big_gate = random_bf16(rows * kWidth, rng);
        const auto big_normed = random_bf16(rows * kWidth, rng);
        const auto big_raw = random_bf16(rows * kWidth, rng);
        const auto big_y = random_bf16(rows * kHidden, rng);
        const auto big_injection = random_bf16(rows * kHc, rng);
        std::vector<float> want_big_mix(rows * kHidden);
        std::vector<float> want_big_apply(rows * kWidth);
        for (std::uint32_t row = 0u; row < rows; ++row) {
            for (std::uint32_t i = 0u; i < kHidden; ++i) {
                float acc = 0.0f;
                for (std::uint32_t h = 0u; h < kHc; ++h) {
                    const std::uint32_t offset = row * kWidth + h * kHidden + i;
                    const float g = bf16_to_f32(big_gate[offset].data);
                    acc += (1.0f / (1.0f + std::exp(-g))) *
                           bf16_to_f32(big_normed[offset].data);
                }
                want_big_mix[row * kHidden + i] = acc / static_cast<float>(kHc);
            }
            for (std::uint32_t h = 0u; h < kHc; ++h) {
                const float scale = bf16_to_f32(big_injection[row * kHc + h].data);
                for (std::uint32_t i = 0u; i < kHidden; ++i) {
                    const std::uint32_t offset = row * kWidth + h * kHidden + i;
                    want_big_apply[offset] =
                        bf16_to_f32(big_raw[offset].data) +
                        bf16_to_f32(big_y[row * kHidden + i].data) * scale;
                }
            }
        }
        void* d_bg = nullptr;
        void* d_bn = nullptr;
        void* d_bm = nullptr;
        void* d_br = nullptr;
        void* d_by = nullptr;
        void* d_bi = nullptr;
        void* d_ba = nullptr;
        bool ok = hipMalloc(&d_bg, big_gate.size() * sizeof(shelf::bf16_t)) == hipSuccess;
        ok = ok && hipMalloc(&d_bn, big_normed.size() * sizeof(shelf::bf16_t)) == hipSuccess;
        ok = ok && hipMalloc(&d_bm, rows * kHidden * sizeof(shelf::bf16_t)) == hipSuccess;
        ok = ok && hipMalloc(&d_br, big_raw.size() * sizeof(shelf::bf16_t)) == hipSuccess;
        ok = ok && hipMalloc(&d_by, big_y.size() * sizeof(shelf::bf16_t)) == hipSuccess;
        ok = ok && hipMalloc(&d_bi, big_injection.size() * sizeof(shelf::bf16_t)) == hipSuccess;
        ok = ok && hipMalloc(&d_ba, rows * kWidth * sizeof(shelf::bf16_t)) == hipSuccess;
        if (ok) {
            ok = hipMemcpy(d_bg, big_gate.data(), big_gate.size() * sizeof(shelf::bf16_t),
                           hipMemcpyHostToDevice) == hipSuccess;
            ok = ok && hipMemcpy(d_bn, big_normed.data(),
                                 big_normed.size() * sizeof(shelf::bf16_t),
                                 hipMemcpyHostToDevice) == hipSuccess;
            ok = ok && hipMemcpy(d_br, big_raw.data(), big_raw.size() * sizeof(shelf::bf16_t),
                                 hipMemcpyHostToDevice) == hipSuccess;
            ok = ok && hipMemcpy(d_by, big_y.data(), big_y.size() * sizeof(shelf::bf16_t),
                                 hipMemcpyHostToDevice) == hipSuccess;
            ok = ok && hipMemcpy(d_bi, big_injection.data(),
                                 big_injection.size() * sizeof(shelf::bf16_t),
                                 hipMemcpyHostToDevice) == hipSuccess;
            shelf::kernel::HyperMixArgs bm{};
            bm.gate = static_cast<const shelf::bf16_t*>(d_bg);
            bm.normed = static_cast<const shelf::bf16_t*>(d_bn);
            bm.output = static_cast<shelf::bf16_t*>(d_bm);
            bm.rows = rows;
            bm.hc = kHc;
            bm.hidden = kHidden;
            bm.gate_stride = kWidth;
            bm.normed_stride = kWidth;
            bm.output_stride = kHidden;
            bm.sigmoid_gate = 1u;
            shelf::kernel::HyperApplyArgs ba{};
            ba.raw = static_cast<const shelf::bf16_t*>(d_br);
            ba.y = static_cast<const shelf::bf16_t*>(d_by);
            ba.injection = static_cast<const shelf::bf16_t*>(d_bi);
            ba.output = static_cast<shelf::bf16_t*>(d_ba);
            ba.rows = rows;
            ba.hc = kHc;
            ba.hidden = kHidden;
            ba.raw_stride = kWidth;
            ba.y_stride = kHidden;
            ba.injection_stride = kHc;
            ba.output_stride = kWidth;
            ok = ok && shelf::kernel::launch_hyper_mix(bm, nullptr) == hipSuccess;
            ok = ok && shelf::kernel::launch_hyper_apply(ba, nullptr) == hipSuccess;
            ok = ok && hipDeviceSynchronize() == hipSuccess;
            std::vector<shelf::bf16_t> got_mix(rows * kHidden);
            std::vector<shelf::bf16_t> got_apply(rows * kWidth);
            ok = ok && hipMemcpy(got_mix.data(), d_bm, got_mix.size() * sizeof(shelf::bf16_t),
                                 hipMemcpyDeviceToHost) == hipSuccess;
            ok = ok && hipMemcpy(got_apply.data(), d_ba,
                                 got_apply.size() * sizeof(shelf::bf16_t),
                                 hipMemcpyDeviceToHost) == hipSuccess;
            double big_mix_err = 0.0;
            double big_apply_err = 0.0;
            for (std::size_t i = 0u; ok && i < got_mix.size(); ++i)
                big_mix_err = std::max(big_mix_err,
                    std::fabs(static_cast<double>(bf16_to_f32(got_mix[i].data)) -
                              want_big_mix[i]));
            for (std::size_t i = 0u; ok && i < got_apply.size(); ++i)
                big_apply_err = std::max(big_apply_err,
                    std::fabs(static_cast<double>(bf16_to_f32(got_apply[i].data)) -
                              want_big_apply[i]));
            std::fprintf(stderr, "rows>16 mix max_abs=%g apply max_abs=%g\n",
                         big_mix_err, big_apply_err);
            context.check(ok && big_mix_err <= 2.0e-2, "hyper mix rows>16 matches CPU reference");
            context.check(ok && big_apply_err <= 2.0e-2,
                  "hyper apply rows>16 matches CPU reference");
        } else {
            context.check(false, "hyper rows>16 device setup");
        }
        (void)hipFree(d_bg);
        (void)hipFree(d_bn);
        (void)hipFree(d_bm);
        (void)hipFree(d_br);
        (void)hipFree(d_by);
        (void)hipFree(d_bi);
        (void)hipFree(d_ba);
    }

    {
        auto run_fused_case = [&](std::uint32_t rows, std::uint32_t hc, std::uint32_t hidden,
                                  std::uint32_t pad, std::uint32_t ptr_offset,
                                  bool in_place_raw, bool adversarial, const char* label) {
            const std::uint32_t width = hc * hidden;
            const std::uint32_t raw_stride = width + pad;
            const std::uint32_t y_stride = hidden + pad;
            const std::uint32_t inj_stride = hc + (pad > 0u ? 4u : 0u);
            const std::uint32_t apply_stride = width + pad;
            const std::uint32_t norm_stride = width + pad;

            std::vector<shelf::bf16_t> h_raw = random_bf16(rows * raw_stride + ptr_offset, rng);
            std::vector<shelf::bf16_t> h_y = random_bf16(rows * y_stride + ptr_offset, rng);
            std::vector<shelf::bf16_t> h_inj = random_bf16(rows * inj_stride + ptr_offset, rng);
            std::vector<shelf::bf16_t> h_w = random_bf16(width + ptr_offset, rng);

            if (adversarial) {
                const std::uint16_t adv_vals[] = {
                    0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x007fu, 0x3c00u,
                    0xbc00u, 0x5c00u, 0xdc00u, 0x7e00u, 0xfe00u, 0x3f80u,
                };
                const std::size_t n_adv = sizeof(adv_vals) / sizeof(adv_vals[0]);
                for (std::uint32_t r = 0u; r < rows; ++r) {
                    for (std::uint32_t i = 0u; i < width; ++i) {
                        h_raw[ptr_offset + r * raw_stride + i].data =
                            adv_vals[(r * 13u + i) % n_adv];
                    }
                    for (std::uint32_t i = 0u; i < hidden; ++i) {
                        h_y[ptr_offset + r * y_stride + i].data =
                            adv_vals[(r * 7u + i + 3u) % n_adv];
                    }
                    for (std::uint32_t h = 0u; h < hc; ++h) {
                        h_inj[ptr_offset + r * inj_stride + h].data =
                            adv_vals[(r * 5u + h + 1u) % n_adv];
                    }
                }
                for (std::uint32_t i = 0u; i < width; ++i) {
                    h_w[ptr_offset + i].data = adv_vals[(i * 3u) % n_adv];
                }
            }

            shelf::bf16_t* d_raw = nullptr;
            shelf::bf16_t* d_raw_fused = nullptr;
            shelf::bf16_t* d_y = nullptr;
            shelf::bf16_t* d_inj = nullptr;
            shelf::bf16_t* d_w = nullptr;
            shelf::bf16_t* d_ref_apply = nullptr;
            shelf::bf16_t* d_ref_norm = nullptr;
            shelf::bf16_t* d_fused_apply = nullptr;
            shelf::bf16_t* d_fused_norm = nullptr;

            const std::size_t raw_elems = rows * raw_stride + ptr_offset;
            const std::size_t y_elems = rows * y_stride + ptr_offset;
            const std::size_t inj_elems = rows * inj_stride + ptr_offset;
            const std::size_t w_elems = width + ptr_offset;
            const std::size_t apply_elems = rows * apply_stride + ptr_offset;
            const std::size_t norm_elems = rows * norm_stride + ptr_offset;

            bool ok = hipMalloc(&d_raw, raw_elems * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_raw_fused, raw_elems * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_y, y_elems * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_inj, inj_elems * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_w, w_elems * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_ref_apply, apply_elems * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_ref_norm, norm_elems * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_fused_apply, apply_elems * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_fused_norm, norm_elems * sizeof(shelf::bf16_t)) == hipSuccess;

            if (ok) {
                ok = hipMemcpy(d_raw, h_raw.data(), raw_elems * sizeof(shelf::bf16_t),
                               hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_raw_fused, h_raw.data(), raw_elems * sizeof(shelf::bf16_t),
                                     hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_y, h_y.data(), y_elems * sizeof(shelf::bf16_t),
                                     hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_inj, h_inj.data(), inj_elems * sizeof(shelf::bf16_t),
                                     hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_w, h_w.data(), w_elems * sizeof(shelf::bf16_t),
                                     hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemset(d_ref_apply, 0xa5, apply_elems * sizeof(shelf::bf16_t)) == hipSuccess;
                ok = ok && hipMemset(d_ref_norm, 0xa5, norm_elems * sizeof(shelf::bf16_t)) == hipSuccess;
                ok = ok && hipMemset(d_fused_apply, 0x5a, apply_elems * sizeof(shelf::bf16_t)) == hipSuccess;
                ok = ok && hipMemset(d_fused_norm, 0x5a, norm_elems * sizeof(shelf::bf16_t)) == hipSuccess;

                shelf::kernel::HyperApplyArgs ref_apply{};
                ref_apply.raw = d_raw + ptr_offset;
                ref_apply.y = d_y + ptr_offset;
                ref_apply.injection = d_inj + ptr_offset;
                ref_apply.output = in_place_raw ? (d_raw + ptr_offset) : (d_ref_apply + ptr_offset);
                ref_apply.rows = rows;
                ref_apply.hc = hc;
                ref_apply.hidden = hidden;
                ref_apply.raw_stride = raw_stride;
                ref_apply.y_stride = y_stride;
                ref_apply.injection_stride = inj_stride;
                ref_apply.output_stride = in_place_raw ? raw_stride : apply_stride;

                ok = ok && shelf::kernel::launch_hyper_apply(ref_apply, nullptr) == hipSuccess;
                ok = ok && shelf::kernel::launch_rmsnorm(
                               ref_apply.output, shelf::kernel::RmsNormDataType::BF16,
                               d_w + ptr_offset, shelf::kernel::RmsNormDataType::BF16,
                               shelf::kernel::RmsNormWeightLayout::PER_FEATURE,
                               shelf::kernel::RmsNormWeightMode::ONE_PLUS,
                               d_ref_norm + ptr_offset, shelf::kernel::RmsNormDataType::BF16,
                               rows, width, hidden, ref_apply.output_stride, norm_stride,
                               1e-6f, nullptr) == hipSuccess;

                shelf::kernel::HyperApplyRmsNormArgs fused{};
                fused.raw = d_raw_fused + ptr_offset;
                fused.y = d_y + ptr_offset;
                fused.injection = d_inj + ptr_offset;
                fused.weight = d_w + ptr_offset;
                fused.apply_output = in_place_raw ? (d_raw_fused + ptr_offset)
                                                  : (d_fused_apply + ptr_offset);
                fused.norm_output = d_fused_norm + ptr_offset;
                fused.rows = rows;
                fused.hc = hc;
                fused.hidden = hidden;
                fused.raw_stride = raw_stride;
                fused.y_stride = y_stride;
                fused.injection_stride = inj_stride;
                fused.apply_output_stride = in_place_raw ? raw_stride : apply_stride;
                fused.norm_output_stride = norm_stride;
                fused.eps = 1e-6f;

                ok = ok && shelf::kernel::launch_hyper_apply_rmsnorm(fused, nullptr) == hipSuccess;
                ok = ok && hipDeviceSynchronize() == hipSuccess;

                std::vector<shelf::bf16_t> got_ref_apply(apply_elems);
                std::vector<shelf::bf16_t> got_fused_apply(apply_elems);
                std::vector<shelf::bf16_t> got_ref_norm(norm_elems);
                std::vector<shelf::bf16_t> got_fused_norm(norm_elems);
                ok = ok && hipMemcpy(got_ref_apply.data(),
                                     in_place_raw ? d_raw : d_ref_apply,
                                     apply_elems * sizeof(shelf::bf16_t),
                                     hipMemcpyDeviceToHost) == hipSuccess;
                ok = ok && hipMemcpy(got_fused_apply.data(),
                                     in_place_raw ? d_raw_fused : d_fused_apply,
                                     apply_elems * sizeof(shelf::bf16_t),
                                     hipMemcpyDeviceToHost) == hipSuccess;
                ok = ok && hipMemcpy(got_ref_norm.data(), d_ref_norm,
                                     norm_elems * sizeof(shelf::bf16_t),
                                     hipMemcpyDeviceToHost) == hipSuccess;
                ok = ok && hipMemcpy(got_fused_norm.data(), d_fused_norm,
                                     norm_elems * sizeof(shelf::bf16_t),
                                     hipMemcpyDeviceToHost) == hipSuccess;

                std::size_t apply_diff = 0u;
                std::size_t norm_diff = 0u;
                const std::uint32_t eff_apply_stride = in_place_raw ? raw_stride : apply_stride;
                for (std::uint32_t r = 0u; ok && r < rows; ++r) {
                    for (std::uint32_t c = 0u; c < width; ++c) {
                        const std::size_t ai = ptr_offset + r * eff_apply_stride + c;
                        const std::size_t ni = ptr_offset + r * norm_stride + c;
                        if (got_ref_apply[ai].data != got_fused_apply[ai].data) ++apply_diff;
                        if (got_ref_norm[ni].data != got_fused_norm[ni].data) ++norm_diff;
                    }
                }
                if (apply_diff != 0u || norm_diff != 0u) {
                    std::fprintf(stderr, "fused %s mismatch: apply_diff=%zu norm_diff=%zu\n",
                                 label, apply_diff, norm_diff);
                }
                context.check(ok && apply_diff == 0u && norm_diff == 0u, label);
            } else {
                context.check(false, label);
            }

            (void)hipFree(d_raw);
            (void)hipFree(d_raw_fused);
            (void)hipFree(d_y);
            (void)hipFree(d_inj);
            (void)hipFree(d_w);
            (void)hipFree(d_ref_apply);
            (void)hipFree(d_ref_norm);
            (void)hipFree(d_fused_apply);
            (void)hipFree(d_fused_norm);
        };

        run_fused_case(1u, 4u, 2560u, 0u, 0u, false, false,
                       "fused apply+rmsnorm qwen4exp r1 bit-exact");
        run_fused_case(8u, 4u, 2560u, 0u, 0u, false, false,
                       "fused apply+rmsnorm qwen4exp r8 bit-exact");
        run_fused_case(33u, 4u, 2560u, 16u, 0u, false, false,
                       "fused apply+rmsnorm qwen4exp r33 strided bit-exact");
        run_fused_case(4u, 4u, 128u, 0u, 0u, true, true,
                       "fused apply+rmsnorm inplace adversarial h128 bit-exact");
        run_fused_case(3u, 4u, 255u, 5u, 1u, false, true,
                       "fused apply+rmsnorm unaligned tail h255 bit-exact");
        run_fused_case(2u, 4u, 5120u, 0u, 0u, false, false,
                       "fused apply+rmsnorm large hidden h5120 reload bit-exact");
    }

    {
        auto quantize_cpu_int8_w32 = [](const std::vector<float>& src, std::uint32_t rows,
                                        std::uint32_t cols, std::vector<std::uint8_t>& codes,
                                        std::vector<shelf::fp16_t>& scales) {
            const std::uint32_t ng = cols / 32u;
            codes.resize(static_cast<std::size_t>(rows) * cols);
            scales.resize(static_cast<std::size_t>(rows) * ng);
            for (std::uint32_t r = 0u; r < rows; ++r) {
                for (std::uint32_t g = 0u; g < ng; ++g) {
                    float amax = 0.0f;
                    for (std::uint32_t j = 0u; j < 32u; ++j) {
                        amax = std::max(amax, std::fabs(src[(r * cols) + g * 32u + j]));
                    }
                    const float sc_f = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
                    const shelf::fp16_t sc_h = shelf::f32_to_fp16(sc_f);
                    const float sc_q = shelf::fp16_to_f32(sc_h);
                    scales[r * ng + g] = sc_h;
                    for (std::uint32_t j = 0u; j < 32u; ++j) {
                        const float v = src[r * cols + g * 32u + j] / sc_q;
                        const int q = std::max(-127, std::min(127, static_cast<int>(std::nearbyint(v))));
                        codes[r * cols + g * 32u + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
                    }
                }
            }
        };

        auto run_up_mix_int8 = [&](std::uint32_t rows, std::uint32_t k, const char* label) {
            constexpr std::uint32_t hc = 4u;
            constexpr std::uint32_t hidden = 2048u;
            constexpr std::uint32_t width = hc * hidden;
            std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
            std::vector<float> w_f(static_cast<std::size_t>(width) * k);
            for (float& x : w_f) x = dist(rng);
            std::vector<std::uint8_t> h_codes;
            std::vector<shelf::fp16_t> h_scales;
            quantize_cpu_int8_w32(w_f, width, k, h_codes, h_scales);

            std::vector<shelf::bf16_t> h_in = random_bf16(rows * k, rng);
            std::vector<shelf::bf16_t> h_norm = random_bf16(rows * width, rng);
            std::vector<float> want(static_cast<std::size_t>(rows) * hidden, 0.0f);
            for (std::uint32_t row = 0u; row < rows; ++row) {
                for (std::uint32_t i = 0u; i < hidden; ++i) {
                    double mix = 0.0;
                    for (std::uint32_t h = 0u; h < hc; ++h) {
                        const std::uint32_t r = h * hidden + i;
                        double acc = 0.0;
                        for (std::uint32_t g = 0u; g < k / 32u; ++g) {
                            const double s = static_cast<double>(shelf::fp16_to_f32(h_scales[r * (k / 32u) + g]));
                            double p = 0.0;
                            for (std::uint32_t j = 0u; j < 32u; ++j) {
                                const double wi = static_cast<double>(static_cast<std::int8_t>(h_codes[r * k + g * 32u + j]));
                                const double xi = static_cast<double>(bf16_to_f32(h_in[row * k + g * 32u + j].data));
                                p += wi * xi;
                            }
                            acc += p * s;
                        }
                        const float up_bf = bf16_to_f32(shelf::f32_to_bf16_rne(static_cast<float>(acc)));
                        const double gate = 1.0 / (1.0 + std::exp(-static_cast<double>(up_bf)));
                        const double nval = static_cast<double>(bf16_to_f32(h_norm[row * width + r].data));
                        mix += gate * nval;
                    }
                    want[row * hidden + i] = bf16_to_f32(shelf::f32_to_bf16_rne(static_cast<float>(mix / static_cast<double>(hc))));
                }
            }

            void *d_c = nullptr, *d_s = nullptr, *d_i = nullptr, *d_n = nullptr, *d_o = nullptr;
            bool ok = hipMalloc(&d_c, h_codes.size()) == hipSuccess;
            ok = ok && hipMalloc(&d_s, h_scales.size() * sizeof(shelf::fp16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_i, h_in.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_n, h_norm.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_o, static_cast<std::size_t>(rows) * hidden * sizeof(shelf::bf16_t)) == hipSuccess;
            if (ok) {
                ok = hipMemcpy(d_c, h_codes.data(), h_codes.size(), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_s, h_scales.data(), h_scales.size() * sizeof(shelf::fp16_t), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_i, h_in.data(), h_in.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_n, h_norm.data(), h_norm.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess;
                shelf::kernel::HyperUpMixArgs args{};
                args.up_weight = d_c;
                args.up_scales = d_s;
                args.up_is_int8_w32 = 1u;
                args.input = d_i;
                args.normed = d_n;
                args.output = d_o;
                args.rows = rows;
                args.hc = hc;
                args.hidden = hidden;
                args.k = k;
                args.input_stride = k;
                args.normed_stride = width;
                args.output_stride = hidden;
                args.sigmoid_gate = 1u;
                ok = ok && shelf::kernel::launch_hyper_up_mix(args, nullptr) == hipSuccess;
                ok = ok && hipDeviceSynchronize() == hipSuccess;
                std::vector<shelf::bf16_t> got(static_cast<std::size_t>(rows) * hidden);
                ok = ok && hipMemcpy(got.data(), d_o, got.size() * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess;
                double max_abs = 0.0;
                for (std::size_t idx = 0u; ok && idx < got.size(); ++idx) {
                    max_abs = std::max(max_abs, std::fabs(static_cast<double>(bf16_to_f32(got[idx].data)) - want[idx]));
                }
                std::fprintf(stderr, "%s max_abs=%g\n", label, max_abs);
                context.check(ok && max_abs <= 1.0e-2, label);
            } else {
                context.check(false, label);
            }
            (void)hipFree(d_c);
            (void)hipFree(d_s);
            (void)hipFree(d_i);
            (void)hipFree(d_n);
            (void)hipFree(d_o);
        };

        run_up_mix_int8(1u, 256u, "hyper_up_mix int8_w32 k=256 M=1");
        run_up_mix_int8(3u, 256u, "hyper_up_mix int8_w32 k=256 M=3");
        run_up_mix_int8(16u, 256u, "hyper_up_mix int8_w32 k=256 M=16");
        run_up_mix_int8(1u, 320u, "hyper_up_mix int8_w32 k=320 M=1");
        run_up_mix_int8(3u, 320u, "hyper_up_mix int8_w32 k=320 M=3");
        run_up_mix_int8(16u, 320u, "hyper_up_mix int8_w32 k=320 M=16");

        auto run_linear_i8_bf16 = [&](std::uint32_t rows, std::uint32_t n_out, std::uint32_t k_in, const char* label) {
            std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
            std::vector<float> w_f(static_cast<std::size_t>(n_out) * k_in);
            for (float& x : w_f) x = dist(rng);
            std::vector<std::uint8_t> h_codes;
            std::vector<shelf::fp16_t> h_scales;
            quantize_cpu_int8_w32(w_f, n_out, k_in, h_codes, h_scales);
            std::vector<shelf::bf16_t> h_in = random_bf16(static_cast<std::size_t>(rows) * k_in, rng);
            std::vector<float> want(static_cast<std::size_t>(rows) * n_out, 0.0f);
            for (std::uint32_t r = 0u; r < rows; ++r) {
                for (std::uint32_t o = 0u; o < n_out; ++o) {
                    double acc = 0.0;
                    for (std::uint32_t g = 0u; g < k_in / 32u; ++g) {
                        const double s = static_cast<double>(shelf::fp16_to_f32(h_scales[o * (k_in / 32u) + g]));
                        double p = 0.0;
                        for (std::uint32_t j = 0u; j < 32u; ++j) {
                            const double wi = static_cast<double>(static_cast<std::int8_t>(h_codes[o * k_in + g * 32u + j]));
                            const double xi = static_cast<double>(bf16_to_f32(h_in[r * k_in + g * 32u + j].data));
                            p += wi * xi;
                        }
                        acc += p * s;
                    }
                    want[r * n_out + o] = static_cast<float>(acc);
                }
            }
            void *d_c = nullptr, *d_s = nullptr, *d_i = nullptr, *d_o = nullptr;
            bool ok = hipMalloc(&d_c, h_codes.size()) == hipSuccess;
            ok = ok && hipMalloc(&d_s, h_scales.size() * sizeof(shelf::fp16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_i, h_in.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_o, want.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            if (ok) {
                ok = hipMemcpy(d_c, h_codes.data(), h_codes.size(), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_s, h_scales.data(), h_scales.size() * sizeof(shelf::fp16_t), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_i, h_in.data(), h_in.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && shelf::kernel::launch_linear_int8_w32(
                    static_cast<const shelf::bf16_t*>(d_i), k_in,
                    static_cast<const std::uint8_t*>(d_c),
                    static_cast<const shelf::fp16_t*>(d_s),
                    d_o, n_out, shelf::kernel::Int8W32GemmOutputDType::BF16,
                    rows, n_out, k_in, nullptr) == hipSuccess;
                ok = ok && hipDeviceSynchronize() == hipSuccess;
                std::vector<shelf::bf16_t> got(want.size());
                ok = ok && hipMemcpy(got.data(), d_o, got.size() * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess;
                double max_abs = 0.0;
                for (std::size_t idx = 0u; ok && idx < got.size(); ++idx) {
                    max_abs = std::max(max_abs, std::fabs(static_cast<double>(bf16_to_f32(got[idx].data)) - want[idx]));
                }
                std::fprintf(stderr, "%s max_abs=%g\n", label, max_abs);
                context.check(ok && max_abs <= 1.5e-1, label);
            } else {
                context.check(false, label);
            }
            (void)hipFree(d_c);
            (void)hipFree(d_s);
            (void)hipFree(d_i);
            (void)hipFree(d_o);
        };

        run_linear_i8_bf16(1u, 256u, 8192u, "linear_int8_w32 hc_down 256x8192 M=1");
        run_linear_i8_bf16(16u, 256u, 8192u, "linear_int8_w32 hc_down 256x8192 M=16");
        run_linear_i8_bf16(33u, 256u, 8192u, "linear_int8_w32 hc_down 256x8192 M=33");
        run_linear_i8_bf16(1u, 8192u, 256u, "linear_int8_w32 hc_up 8192x256 M=1");
        run_linear_i8_bf16(33u, 8192u, 256u, "linear_int8_w32 hc_up 8192x256 M=33");
        run_linear_i8_bf16(1u, 320u, 8192u, "linear_int8_w32 hc_down 320x8192 M=1");
        run_linear_i8_bf16(1u, 8192u, 320u, "linear_int8_w32 k=320 8192x320 M=1");
        run_linear_i8_bf16(4u, 8192u, 320u, "linear_int8_w32 k=320 8192x320 M=4");
        run_linear_i8_bf16(16u, 8192u, 320u, "linear_int8_w32 k=320 8192x320 M=16");
        run_linear_i8_bf16(33u, 8192u, 320u, "linear_int8_w32 k=320 8192x320 M=33");
    }

    {
        auto run_up_mix_bf16_wide = [&](std::uint32_t rows, std::uint32_t hidden, std::uint32_t k,
                                        std::uint32_t pad, std::uint32_t sigmoid_gate,
                                        const char* label) {
            constexpr std::uint32_t hc = 4u;
            const std::uint32_t width = hc * hidden;
            const std::uint32_t in_stride = k + pad;
            const std::uint32_t norm_stride = width + pad;
            const std::uint32_t out_stride = hidden + pad;
            std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
            std::vector<shelf::bf16_t> h_w(static_cast<std::size_t>(width) * k);
            std::vector<shelf::bf16_t> h_in(static_cast<std::size_t>(rows) * in_stride);
            std::vector<shelf::bf16_t> h_norm(static_cast<std::size_t>(rows) * norm_stride);
            for (auto& v : h_w) v.data = shelf::f32_to_bf16_rne(dist(rng));
            for (auto& v : h_in) v.data = shelf::f32_to_bf16_rne(dist(rng));
            for (auto& v : h_norm) v.data = shelf::f32_to_bf16_rne(dist(rng));

            std::vector<float> want(static_cast<std::size_t>(rows) * hidden, 0.0f);
            for (std::uint32_t r = 0u; r < rows; ++r) {
                for (std::uint32_t i = 0u; i < hidden; ++i) {
                    double mix = 0.0;
                    for (std::uint32_t c = 0u; c < hc; ++c) {
                        const std::size_t wrow = static_cast<std::size_t>(c) * hidden + i;
                        double acc = 0.0;
                        for (std::uint32_t kk = 0u; kk < k; ++kk) {
                            acc += static_cast<double>(bf16_to_f32(h_w[wrow * k + kk].data)) *
                                   static_cast<double>(
                                       bf16_to_f32(h_in[static_cast<std::size_t>(r) * in_stride + kk].data));
                        }
                        const float g = bf16_to_f32(shelf::f32_to_bf16_rne(static_cast<float>(acc)));
                        const double gate = sigmoid_gate != 0u
                            ? (1.0 / (1.0 + std::exp(-static_cast<double>(g))))
                            : static_cast<double>(g);
                        const double nv = static_cast<double>(
                            bf16_to_f32(h_norm[static_cast<std::size_t>(r) * norm_stride + wrow].data));
                        mix += gate * nv;
                    }
                    want[static_cast<std::size_t>(r) * hidden + i] =
                        bf16_to_f32(shelf::f32_to_bf16_rne(static_cast<float>(mix / 4.0)));
                }
            }

            void *d_w = nullptr, *d_in = nullptr, *d_norm = nullptr, *d_out = nullptr;
            const std::size_t out_elems = static_cast<std::size_t>(rows) * out_stride;
            bool ok = hipMalloc(&d_w, h_w.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_in, h_in.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_norm, h_norm.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_out, out_elems * sizeof(shelf::bf16_t)) == hipSuccess;
            if (ok) {
                ok = hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_in, h_in.data(), h_in.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_norm, h_norm.data(), h_norm.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemset(d_out, 0x5a, out_elems * sizeof(shelf::bf16_t)) == hipSuccess;
                shelf::kernel::HyperUpMixArgs args{};
                args.up_weight = d_w;
                args.input = d_in;
                args.normed = d_norm;
                args.output = d_out;
                args.rows = rows;
                args.hc = hc;
                args.hidden = hidden;
                args.k = k;
                args.input_stride = in_stride;
                args.normed_stride = norm_stride;
                args.output_stride = out_stride;
                args.sigmoid_gate = sigmoid_gate;
                auto misaligned = args;
                misaligned.input = static_cast<shelf::bf16_t*>(d_in) + 1u;
                context.check(!shelf::kernel::hyper_up_mix_wide_eligible(misaligned),
                      "wide fusion rejects misaligned input");
                if (rows > 16u && hidden % 16u == 0u && k % 16u == 0u)
                    ok = ok && shelf::kernel::hyper_up_mix_wide_eligible(args);
                ok = ok && shelf::kernel::launch_hyper_up_mix(args, nullptr, true) == hipSuccess;
                ok = ok && hipDeviceSynchronize() == hipSuccess;
                std::vector<shelf::bf16_t> got(out_elems);
                ok = ok && hipMemcpy(got.data(), d_out, out_elems * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess;
                double max_abs = 0.0;
                bool has_nan = false;
                for (std::uint32_t r = 0u; ok && r < rows; ++r) {
                    for (std::uint32_t i = 0u; i < hidden; ++i) {
                        const float gv = bf16_to_f32(got[static_cast<std::size_t>(r) * out_stride + i].data);
                        if (std::isnan(gv) || std::isinf(gv)) has_nan = true;
                        max_abs = std::max(max_abs, std::fabs(static_cast<double>(gv) - want[static_cast<std::size_t>(r) * hidden + i]));
                    }
                }
                std::fprintf(stderr, "%s max_abs=%g\n", label, max_abs);
                context.check(ok && !has_nan && max_abs <= 1.5e-2, label);
            } else {
                context.check(false, label);
            }
            (void)hipFree(d_w);
            (void)hipFree(d_in);
            (void)hipFree(d_norm);
            (void)hipFree(d_out);
        };

        const auto saved_rng = rng;
        for (std::uint32_t rows = 1u; rows <= 48u; ++rows) {
            run_up_mix_bf16_wide(rows, 64u, 96u, 8u, 1u, "BF16 small/tail");
        }
        run_up_mix_bf16_wide(3u, 63u, 47u, 1u, 0u, "BF16 unaligned fallback");
        run_up_mix_bf16_wide(24u, 64u, 544u, 8u, 0u, "BF16 global activation");
        rng = saved_rng;
        run_up_mix_bf16_wide(17u, 128u, 256u, 0u, 1u, "hyper_up_mix_wide M=17 h=128 k=256");
        run_up_mix_bf16_wide(64u, 256u, 256u, 8u, 1u, "hyper_up_mix_wide M=64 h=256 k=256 strided");
        run_up_mix_bf16_wide(65u, 128u, 320u, 0u, 1u, "hyper_up_mix_wide M=65 h=128 k=320");
        run_up_mix_bf16_wide(129u, 256u, 256u, 0u, 1u, "hyper_up_mix_wide M=129 h=256 k=256");
        run_up_mix_bf16_wide(257u, 256u, 80u, 16u, 0u, "hyper_up_mix_wide M=257 h=256 k=80 no-sigmoid");
        run_up_mix_bf16_wide(1u, 2048u, 256u, 0u, 1u, "hyper_up_mix_bf16_vec M=1 h=2048 k=256");
        run_up_mix_bf16_wide(3u, 2048u, 256u, 0u, 1u, "hyper_up_mix_bf16_vec M=3 h=2048 k=256");
        run_up_mix_bf16_wide(6u, 2048u, 256u, 0u, 1u, "hyper_up_mix_bf16_vec M=6 h=2048 k=256");
        run_up_mix_bf16_wide(12u, 2048u, 256u, 0u, 1u, "hyper_up_mix_bf16_vec M=12 h=2048 k=256");
        run_up_mix_bf16_wide(16u, 2048u, 256u, 0u, 1u, "hyper_up_mix_bf16_vec M=16 h=2048 k=256");
    }

    {
        auto run_mix_case = [&](std::uint32_t rows, std::uint32_t hidden, std::uint32_t pad,
                                const char* label) {
            constexpr std::uint32_t hc = 4u;
            const std::uint32_t width = hc * hidden;
            const std::uint32_t g_stride = width + pad;
            const std::uint32_t n_stride = width + pad;
            const std::uint32_t o_stride = hidden + pad;
            const auto h_g = random_bf16(static_cast<std::size_t>(rows) * g_stride, rng);
            const auto h_n = random_bf16(static_cast<std::size_t>(rows) * n_stride, rng);
            void *d_g = nullptr, *d_n = nullptr, *d_o = nullptr;
            const std::size_t o_elems = static_cast<std::size_t>(rows) * o_stride;
            bool ok = hipMalloc(&d_g, h_g.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_n, h_n.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_o, o_elems * sizeof(shelf::bf16_t)) == hipSuccess;
            if (ok) {
                ok = hipMemcpy(d_g, h_g.data(), h_g.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_n, h_n.data(), h_n.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess;
                shelf::kernel::HyperMixArgs args{};
                args.gate = d_g;
                args.normed = d_n;
                args.output = d_o;
                args.rows = rows;
                args.hc = hc;
                args.hidden = hidden;
                args.gate_stride = g_stride;
                args.normed_stride = n_stride;
                args.output_stride = o_stride;
                args.sigmoid_gate = 1u;
                ok = ok && shelf::kernel::launch_hyper_mix(args, nullptr) == hipSuccess;
                ok = ok && hipDeviceSynchronize() == hipSuccess;
                std::vector<shelf::bf16_t> got(o_elems);
                ok = ok && hipMemcpy(got.data(), d_o, o_elems * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess;
                double max_abs = 0.0;
                for (std::uint32_t r = 0u; ok && r < rows; ++r) {
                    for (std::uint32_t i = 0u; i < hidden; ++i) {
                        double acc = 0.0;
                        for (std::uint32_t c = 0u; c < hc; ++c) {
                            const double g = bf16_to_f32(h_g[static_cast<std::size_t>(r) * g_stride + c * hidden + i].data);
                            const double n = bf16_to_f32(h_n[static_cast<std::size_t>(r) * n_stride + c * hidden + i].data);
                            acc += (1.0 / (1.0 + std::exp(-g))) * n;
                        }
                        const float gv = bf16_to_f32(got[static_cast<std::size_t>(r) * o_stride + i].data);
                        max_abs = std::max(max_abs, std::fabs(static_cast<double>(gv) - acc / 4.0));
                    }
                }
                std::fprintf(stderr, "%s max_abs=%g\n", label, max_abs);
                context.check(ok && max_abs <= 2.0e-2, label);
            } else {
                context.check(false, label);
            }
            (void)hipFree(d_g);
            (void)hipFree(d_n);
            (void)hipFree(d_o);
        };
        run_mix_case(257u, 2048u, 0u, "hyper_mix vec8 M=257 h=2048");
        run_mix_case(19u, 255u, 3u, "hyper_mix unaligned M=19 h=255");
    }

    {
        auto quantize_cpu_w32 = [](const std::vector<float>& src, std::uint32_t rows,
                                   std::uint32_t cols, std::vector<std::uint8_t>& codes,
                                   std::vector<shelf::fp16_t>& scales) {
            const std::uint32_t ng = cols / 32u;
            codes.resize(static_cast<std::size_t>(rows) * cols);
            scales.resize(static_cast<std::size_t>(rows) * ng);
            for (std::uint32_t r = 0u; r < rows; ++r) {
                for (std::uint32_t g = 0u; g < ng; ++g) {
                    float amax = 0.0f;
                    for (std::uint32_t j = 0u; j < 32u; ++j) {
                        amax = std::max(amax, std::fabs(src[static_cast<std::size_t>(r) * cols + g * 32u + j]));
                    }
                    const float sc_f = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
                    const shelf::fp16_t sc_h = shelf::f32_to_fp16(sc_f);
                    const float sc_q = shelf::fp16_to_f32(sc_h);
                    scales[static_cast<std::size_t>(r) * ng + g] = sc_h;
                    for (std::uint32_t j = 0u; j < 32u; ++j) {
                        const float v = src[static_cast<std::size_t>(r) * cols + g * 32u + j] / sc_q;
                        const int q = std::max(-127, std::min(127, static_cast<int>(std::nearbyintf(v))));
                        codes[static_cast<std::size_t>(r) * cols + g * 32u + j] =
                            static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
                    }
                }
            }
        };

        auto quantize_act_cpu_g32 = [](const shelf::bf16_t* src, std::uint32_t rows,
                                       std::uint32_t stride, std::uint32_t k,
                                       std::vector<std::uint8_t>& codes,
                                       std::vector<float>& scales) {
            const std::uint32_t ng = k / 32u;
            codes.resize(static_cast<std::size_t>(rows) * k);
            scales.resize(static_cast<std::size_t>(rows) * ng);
            for (std::uint32_t r = 0u; r < rows; ++r) {
                for (std::uint32_t g = 0u; g < ng; ++g) {
                    float amax = 0.0f;
                    for (std::uint32_t j = 0u; j < 32u; ++j) {
                        amax = std::max(
                            amax,
                            std::fabs(bf16_to_f32(
                                src[static_cast<std::size_t>(r) * stride + g * 32u + j].data)));
                    }
                    const float sc = (amax > 0.0f && std::isfinite(amax)) ? (amax / 127.0f) : 1.0f;
                    const float inv = (amax > 0.0f && std::isfinite(amax)) ? (127.0f / amax) : 0.0f;
                    scales[static_cast<std::size_t>(r) * ng + g] = sc;
                    for (std::uint32_t j = 0u; j < 32u; ++j) {
                        const float v = bf16_to_f32(
                            src[static_cast<std::size_t>(r) * stride + g * 32u + j].data);
                        const int q = std::max(-127, std::min(127, static_cast<int>(std::nearbyintf(v * inv))));
                        codes[static_cast<std::size_t>(r) * k + g * 32u + j] =
                            static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
                    }
                }
            }
        };

        auto run_up_mix_wide_w8a8 = [&](std::uint32_t rows, std::uint32_t hidden, std::uint32_t k,
                                        std::uint32_t pad, std::uint32_t sigmoid_gate,
                                        bool skewed, const char* label) {
            constexpr std::uint32_t hc = 4u;
            const std::uint32_t width = hc * hidden;
            const std::uint32_t in_stride = k + pad;
            const std::uint32_t norm_stride = width + pad;
            const std::uint32_t out_stride = hidden + pad;
            std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
            std::vector<float> w_f(static_cast<std::size_t>(width) * k);
            for (float& x : w_f) x = dist(rng);
            std::vector<std::uint8_t> h_codes;
            std::vector<shelf::fp16_t> h_scales;
            quantize_cpu_w32(w_f, width, k, h_codes, h_scales);

            std::vector<shelf::bf16_t> h_in(static_cast<std::size_t>(rows) * in_stride);
            std::vector<shelf::bf16_t> h_norm(static_cast<std::size_t>(rows) * norm_stride);
            for (std::uint32_t r = 0u; r < rows; ++r) {
                for (std::uint32_t j = 0u; j < in_stride; ++j) {
                    float v = dist(rng);
                    if (skewed && (j % 32u == 0u)) v *= 284.0f;
                    h_in[static_cast<std::size_t>(r) * in_stride + j].data =
                        shelf::f32_to_bf16_rne(v);
                }
            }
            for (auto& v : h_norm) v.data = shelf::f32_to_bf16_rne(dist(rng));

            std::vector<std::uint8_t> a_codes;
            std::vector<float> a_scales;
            quantize_act_cpu_g32(h_in.data(), rows, in_stride, k, a_codes, a_scales);

            std::vector<float> want(static_cast<std::size_t>(rows) * hidden, 0.0f);
            const std::uint32_t ng = k / 32u;
            for (std::uint32_t r = 0u; r < rows; ++r) {
                for (std::uint32_t i = 0u; i < hidden; ++i) {
                    float mix = 0.0f;
                    for (std::uint32_t c = 0u; c < hc; ++c) {
                        const std::size_t wrow = static_cast<std::size_t>(c) * hidden + i;
                        float acc = 0.0f;
                        for (std::uint32_t g = 0u; g < ng; ++g) {
                            std::int32_t dot = 0;
                            for (std::uint32_t j = 0u; j < 32u; ++j) {
                                dot += static_cast<std::int32_t>(
                                           static_cast<std::int8_t>(
                                               a_codes[static_cast<std::size_t>(r) * k + g * 32u + j])) *
                                       static_cast<std::int32_t>(
                                           static_cast<std::int8_t>(
                                               h_codes[wrow * k + g * 32u + j]));
                            }
                            const float ws = shelf::fp16_to_f32(h_scales[wrow * ng + g]);
                            const float as = a_scales[static_cast<std::size_t>(r) * ng + g];
                            acc = std::fmaf(static_cast<float>(dot), ws * as, acc);
                        }
                        const float g_bf = bf16_to_f32(shelf::f32_to_bf16_rne(acc));
                        const float gate = sigmoid_gate != 0u
                                               ? (1.0f / (1.0f + std::exp(-g_bf)))
                                               : g_bf;
                        const float nv = bf16_to_f32(
                            h_norm[static_cast<std::size_t>(r) * norm_stride + wrow].data);
                        mix = std::fmaf(gate, nv, mix);
                    }
                    want[static_cast<std::size_t>(r) * hidden + i] =
                        bf16_to_f32(shelf::f32_to_bf16_rne(mix * 0.25f));
                }
            }

            void *d_c = nullptr, *d_s = nullptr, *d_in = nullptr, *d_n = nullptr, *d_o = nullptr;
            const std::size_t out_elems = static_cast<std::size_t>(rows) * out_stride;
            bool ok = hipMalloc(&d_c, h_codes.size()) == hipSuccess;
            ok = ok && hipMalloc(&d_s, h_scales.size() * sizeof(shelf::fp16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_in, h_in.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_n, h_norm.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_o, out_elems * sizeof(shelf::bf16_t)) == hipSuccess;
            if (ok) {
                ok = hipMemcpy(d_c, h_codes.data(), h_codes.size(), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_s, h_scales.data(), h_scales.size() * sizeof(shelf::fp16_t),
                                     hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_in, h_in.data(), h_in.size() * sizeof(shelf::bf16_t),
                                     hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_n, h_norm.data(), h_norm.size() * sizeof(shelf::bf16_t),
                                     hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemset(d_o, 0x5a, out_elems * sizeof(shelf::bf16_t)) == hipSuccess;
                shelf::kernel::HyperUpMixArgs args{};
                args.up_weight = d_c;
                args.up_scales = d_s;
                args.up_is_int8_w32 = 1u;
                args.input = d_in;
                args.normed = d_n;
                args.output = d_o;
                args.rows = rows;
                args.hc = hc;
                args.hidden = hidden;
                args.k = k;
                args.input_stride = in_stride;
                args.normed_stride = norm_stride;
                args.output_stride = out_stride;
                args.sigmoid_gate = sigmoid_gate;
                auto bad_scales = args;
                bad_scales.up_scales = nullptr;
                context.check(!shelf::kernel::hyper_up_mix_wide_eligible(bad_scales),
                              "w8a8 wide rejects null scales");
                ok = ok && shelf::kernel::hyper_up_mix_wide_eligible(args);
                ok = ok && shelf::kernel::launch_hyper_up_mix(args, nullptr) == hipSuccess;
                ok = ok && hipDeviceSynchronize() == hipSuccess;
                std::vector<shelf::bf16_t> got(out_elems);
                ok = ok && hipMemcpy(got.data(), d_o, out_elems * sizeof(shelf::bf16_t),
                                     hipMemcpyDeviceToHost) == hipSuccess;
                double err_sq = 0.0;
                double ref_sq = 0.0;
                bool has_nan = false;
                for (std::uint32_t r = 0u; ok && r < rows; ++r) {
                    for (std::uint32_t i = 0u; i < hidden; ++i) {
                        const float gv =
                            bf16_to_f32(got[static_cast<std::size_t>(r) * out_stride + i].data);
                        if (std::isnan(gv) || std::isinf(gv)) has_nan = true;
                        const double wv = want[static_cast<std::size_t>(r) * hidden + i];
                        const double d = static_cast<double>(gv) - wv;
                        err_sq += d * d;
                        ref_sq += wv * wv;
                    }
                }
                const double rel_l2 = std::sqrt(err_sq / std::max(ref_sq, 1e-12));
                std::fprintf(stderr, "%s rel_L2=%g\n", label, rel_l2);
                context.check(ok && !has_nan && rel_l2 < 1.0e-4, label);
            } else {
                context.check(false, label);
            }
            (void)hipFree(d_c);
            (void)hipFree(d_s);
            (void)hipFree(d_in);
            (void)hipFree(d_n);
            (void)hipFree(d_o);
        };

        run_up_mix_wide_w8a8(17u, 128u, 256u, 0u, 1u, false, "hyper_up_mix_wide_w8a8 M=17 h=128 k=256");
        run_up_mix_wide_w8a8(64u, 256u, 256u, 8u, 1u, true, "hyper_up_mix_wide_w8a8 M=64 h=256 k=256 strided skew");
        run_up_mix_wide_w8a8(65u, 128u, 320u, 0u, 1u, false, "hyper_up_mix_wide_w8a8 M=65 h=128 k=320");
        run_up_mix_wide_w8a8(131u, 256u, 256u, 0u, 1u, true, "hyper_up_mix_wide_w8a8 M=131 h=256 k=256 skew");
        run_up_mix_wide_w8a8(257u, 256u, 96u, 16u, 0u, false, "hyper_up_mix_wide_w8a8 M=257 h=256 k=96 no-sig");
        run_up_mix_wide_w8a8(64u, 2048u, 256u, 0u, 1u, true, "hyper_up_mix_wide_w8a8 M=64 h=2048 k=256 qwen4");
        run_up_mix_wide_w8a8(131u, 2048u, 256u, 0u, 1u, true, "hyper_up_mix_wide_w8a8 M=131 h=2048 k=256 qwen4");
        run_up_mix_wide_w8a8(2048u, 2048u, 256u, 0u, 1u, true, "hyper_up_mix_wide_w8a8 M=2048 h=2048 k=256 qwen4");

        auto run_apply_rmsnorm_quant = [&](std::uint32_t rows, std::uint32_t hidden,
                                           std::uint32_t pad, const char* label) {
            constexpr std::uint32_t hc = 4u;
            const std::uint32_t width = hc * hidden;
            const std::uint32_t ng = width / 32u;
            const std::uint32_t r_stride = width + pad;
            const std::uint32_t q_stride = width + pad;
            const std::uint32_t s_stride = ng + (pad / 32u);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            std::vector<shelf::bf16_t> h_raw(static_cast<std::size_t>(rows) * r_stride);
            std::vector<shelf::bf16_t> h_y(static_cast<std::size_t>(rows) * hidden);
            std::vector<shelf::bf16_t> h_inj(static_cast<std::size_t>(rows) * hc);
            std::vector<shelf::bf16_t> h_w(width);
            for (auto& v : h_raw) v.data = shelf::f32_to_bf16_rne(dist(rng));
            for (auto& v : h_y) v.data = shelf::f32_to_bf16_rne(dist(rng));
            for (auto& v : h_inj) v.data = shelf::f32_to_bf16_rne(dist(rng));
            for (std::uint32_t i = 0u; i < width; ++i) {
                float wv = dist(rng);
                if ((i % 32u) == 0u) wv = 283.0f;
                h_w[i].data = shelf::f32_to_bf16_rne(wv);
            }

            void *d_raw = nullptr, *d_y = nullptr, *d_inj = nullptr, *d_w = nullptr;
            void *d_a0 = nullptr, *d_n0 = nullptr, *d_a1 = nullptr, *d_n1 = nullptr;
            void *d_qc = nullptr, *d_qs = nullptr;
            bool ok = hipMalloc(&d_raw, h_raw.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_y, h_y.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_inj, h_inj.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_w, h_w.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_a0, static_cast<std::size_t>(rows) * r_stride * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_n0, static_cast<std::size_t>(rows) * r_stride * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_a1, static_cast<std::size_t>(rows) * r_stride * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_n1, static_cast<std::size_t>(rows) * r_stride * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_qc, static_cast<std::size_t>(rows) * q_stride) == hipSuccess;
            ok = ok && hipMalloc(&d_qs, static_cast<std::size_t>(rows) * s_stride * sizeof(float)) == hipSuccess;
            if (ok) {
                ok = hipMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_y, h_y.data(), h_y.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess;
                shelf::kernel::HyperApplyRmsNormArgs args{};
                args.raw = d_raw;
                args.y = d_y;
                args.injection = d_inj;
                args.weight = d_w;
                args.apply_output = d_a0;
                args.norm_output = d_n0;
                args.rows = rows;
                args.hc = hc;
                args.hidden = hidden;
                args.raw_stride = r_stride;
                args.y_stride = hidden;
                args.injection_stride = hc;
                args.apply_output_stride = r_stride;
                args.norm_output_stride = r_stride;
                args.eps = 1e-6f;
                ok = ok && shelf::kernel::launch_hyper_apply_rmsnorm(args, nullptr) == hipSuccess;

                auto qargs = args;
                qargs.apply_output = d_a1;
                qargs.norm_output = d_n1;
                qargs.quant_codes = d_qc;
                qargs.quant_scales = static_cast<float*>(d_qs);
                qargs.quant_codes_stride = q_stride;
                qargs.quant_scales_stride = s_stride;
                ok = ok && shelf::kernel::launch_hyper_apply_rmsnorm(qargs, nullptr) == hipSuccess;
                ok = ok && hipDeviceSynchronize() == hipSuccess;

                std::vector<shelf::bf16_t> a0(static_cast<std::size_t>(rows) * r_stride);
                std::vector<shelf::bf16_t> n0(static_cast<std::size_t>(rows) * r_stride);
                std::vector<shelf::bf16_t> a1(static_cast<std::size_t>(rows) * r_stride);
                std::vector<shelf::bf16_t> n1(static_cast<std::size_t>(rows) * r_stride);
                std::vector<std::uint8_t> qc(static_cast<std::size_t>(rows) * q_stride);
                std::vector<float> qs(static_cast<std::size_t>(rows) * s_stride);
                ok = ok && hipMemcpy(a0.data(), d_a0, a0.size() * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess;
                ok = ok && hipMemcpy(n0.data(), d_n0, n0.size() * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess;
                ok = ok && hipMemcpy(a1.data(), d_a1, a1.size() * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess;
                ok = ok && hipMemcpy(n1.data(), d_n1, n1.size() * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess;
                ok = ok && hipMemcpy(qc.data(), d_qc, qc.size(), hipMemcpyDeviceToHost) == hipSuccess;
                ok = ok && hipMemcpy(qs.data(), d_qs, qs.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess;

                std::size_t bf16_diffs = 0u;
                for (std::uint32_t r = 0u; r < rows; ++r) {
                    for (std::uint32_t i = 0u; i < width; ++i) {
                        const std::size_t idx = static_cast<std::size_t>(r) * r_stride + i;
                        if (a0[idx].data != a1[idx].data || n0[idx].data != n1[idx].data) ++bf16_diffs;
                    }
                }
                std::vector<std::uint8_t> ref_c;
                std::vector<float> ref_s;
                quantize_act_cpu_g32(n0.data(), rows, r_stride, width, ref_c, ref_s);
                double max_scale_rel = 0.0;
                std::size_t code_bad = 0u;
                for (std::uint32_t r = 0u; r < rows; ++r) {
                    for (std::uint32_t g = 0u; g < ng; ++g) {
                        const float got_s = qs[static_cast<std::size_t>(r) * s_stride + g];
                        const float want_s = ref_s[static_cast<std::size_t>(r) * ng + g];
                        max_scale_rel = std::max(
                            max_scale_rel,
                            static_cast<double>(std::fabs(got_s - want_s)) /
                                std::max(static_cast<double>(std::fabs(want_s)), 1e-12));
                    }
                    for (std::uint32_t i = 0u; i < width; ++i) {
                        const int gc = static_cast<int>(static_cast<std::int8_t>(
                            qc[static_cast<std::size_t>(r) * q_stride + i]));
                        const int wc = static_cast<int>(static_cast<std::int8_t>(
                            ref_c[static_cast<std::size_t>(r) * width + i]));
                        if (std::abs(gc - wc) > 1) ++code_bad;
                    }
                }
                std::fprintf(stderr, "%s bf16_diffs=%zu code_bad=%zu max_scale_rel=%g\n",
                             label, bf16_diffs, code_bad, max_scale_rel);
                context.check(ok && bf16_diffs == 0u && code_bad == 0u && max_scale_rel < 1e-6, label);
            } else {
                context.check(false, label);
            }
            (void)hipFree(d_raw);
            (void)hipFree(d_y);
            (void)hipFree(d_inj);
            (void)hipFree(d_w);
            (void)hipFree(d_a0);
            (void)hipFree(d_n0);
            (void)hipFree(d_a1);
            (void)hipFree(d_n1);
            (void)hipFree(d_qc);
            (void)hipFree(d_qs);
        };

        run_apply_rmsnorm_quant(1u, 32u, 0u, "hyper_apply_rmsnorm_quant M=1 h=32");
        run_apply_rmsnorm_quant(17u, 96u, 0u, "hyper_apply_rmsnorm_quant M=17 h=96");
        run_apply_rmsnorm_quant(33u, 2048u, 32u, "hyper_apply_rmsnorm_quant M=33 h=2048 strided");
        run_apply_rmsnorm_quant(2048u, 2048u, 0u, "hyper_apply_rmsnorm_quant_vec8 M=2048 h=2048");
        run_apply_rmsnorm_quant(19u, 2560u, 0u, "hyper_apply_rmsnorm_quant M=19 h=2560");

        auto run_w8a8_down_parity = [&](std::uint32_t rows, std::uint32_t n_out, std::uint32_t k_in,
                                        std::uint32_t pad, bool out_bf16, const char* label) {
            const std::uint32_t ng = k_in / 32u;
            const std::uint32_t in_stride = k_in + pad;
            const std::uint32_t out_stride = n_out + pad;
            std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
            std::vector<float> w_f(static_cast<std::size_t>(n_out) * k_in);
            for (float& x : w_f) x = dist(rng);
            std::vector<std::uint8_t> w_codes;
            std::vector<shelf::fp16_t> w_scales;
            quantize_cpu_w32(w_f, n_out, k_in, w_codes, w_scales);

            std::vector<shelf::bf16_t> h_in(static_cast<std::size_t>(rows) * in_stride);
            for (std::uint32_t r = 0u; r < rows; ++r) {
                for (std::uint32_t j = 0u; j < in_stride; ++j) {
                    float v = dist(rng);
                    if ((j % 32u) == 0u) v *= 284.0f;
                    h_in[static_cast<std::size_t>(r) * in_stride + j].data =
                        shelf::f32_to_bf16_rne(v);
                }
            }
            std::vector<std::uint8_t> a_codes;
            std::vector<float> a_scales;
            quantize_act_cpu_g32(h_in.data(), rows, in_stride, k_in, a_codes, a_scales);

            std::vector<float> want(static_cast<std::size_t>(rows) * n_out, 0.0f);
            for (std::uint32_t r = 0u; r < rows; ++r) {
                for (std::uint32_t o = 0u; o < n_out; ++o) {
                    float acc = 0.0f;
                    for (std::uint32_t g = 0u; g < ng; ++g) {
                        std::int32_t dot = 0;
                        for (std::uint32_t j = 0u; j < 32u; ++j) {
                            dot += static_cast<std::int32_t>(
                                       static_cast<std::int8_t>(
                                           a_codes[static_cast<std::size_t>(r) * k_in + g * 32u + j])) *
                                   static_cast<std::int32_t>(
                                       static_cast<std::int8_t>(
                                           w_codes[static_cast<std::size_t>(o) * k_in + g * 32u + j]));
                        }
                        const float ws = shelf::fp16_to_f32(w_scales[static_cast<std::size_t>(o) * ng + g]);
                        const float as = a_scales[static_cast<std::size_t>(r) * ng + g];
                        acc = std::fmaf(static_cast<float>(dot), ws * as, acc);
                    }
                    want[static_cast<std::size_t>(r) * n_out + o] =
                        out_bf16 ? bf16_to_f32(shelf::f32_to_bf16_rne(acc)) : acc;
                }
            }

            void *d_wc = nullptr, *d_ws = nullptr, *d_ac = nullptr, *d_as = nullptr;
            void *d_in = nullptr, *d_out_pq = nullptr, *d_out_otf = nullptr;
            const std::size_t elem_sz = out_bf16 ? sizeof(shelf::bf16_t) : sizeof(float);
            const std::size_t out_bytes = static_cast<std::size_t>(rows) * out_stride * elem_sz;
            bool ok = hipMalloc(&d_wc, w_codes.size()) == hipSuccess;
            ok = ok && hipMalloc(&d_ws, w_scales.size() * sizeof(shelf::fp16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_ac, a_codes.size()) == hipSuccess;
            ok = ok && hipMalloc(&d_as, a_scales.size() * sizeof(float)) == hipSuccess;
            ok = ok && hipMalloc(&d_in, h_in.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_out_pq, out_bytes) == hipSuccess;
            ok = ok && hipMalloc(&d_out_otf, out_bytes) == hipSuccess;
            if (ok) {
                ok = hipMemcpy(d_wc, w_codes.data(), w_codes.size(), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_ws, w_scales.data(), w_scales.size() * sizeof(shelf::fp16_t),
                                     hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_ac, a_codes.data(), a_codes.size(), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_as, a_scales.data(), a_scales.size() * sizeof(float),
                                     hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_in, h_in.data(), h_in.size() * sizeof(shelf::bf16_t),
                                     hipMemcpyHostToDevice) == hipSuccess;
                const auto dtype = out_bf16 ? shelf::kernel::Int8W32GemmOutputDType::BF16
                                            : shelf::kernel::Int8W32GemmOutputDType::F32;
                ok = ok && shelf::kernel::launch_linear_int8_w32_w8a8_prequant(
                               static_cast<const std::uint8_t*>(d_ac), k_in,
                               static_cast<const float*>(d_as), ng,
                               static_cast<const std::uint8_t*>(d_wc),
                               static_cast<const shelf::fp16_t*>(d_ws),
                               d_out_pq, out_stride, dtype, rows, n_out, k_in, nullptr) == hipSuccess;
                if (out_bf16 && rows > 16u) {
                    ok = ok && shelf::kernel::launch_linear_int8_w32(
                                   static_cast<const shelf::bf16_t*>(d_in), in_stride,
                                   static_cast<const std::uint8_t*>(d_wc),
                                   static_cast<const shelf::fp16_t*>(d_ws),
                                   d_out_otf, out_stride, dtype, rows, n_out, k_in, nullptr, true) == hipSuccess;
                }
                ok = ok && hipDeviceSynchronize() == hipSuccess;
                double err_sq = 0.0, ref_sq = 0.0, otf_err_sq = 0.0;
                if (out_bf16) {
                    std::vector<shelf::bf16_t> got_pq(static_cast<std::size_t>(rows) * out_stride);
                    std::vector<shelf::bf16_t> got_otf(static_cast<std::size_t>(rows) * out_stride);
                    ok = ok && hipMemcpy(got_pq.data(), d_out_pq, out_bytes, hipMemcpyDeviceToHost) == hipSuccess;
                    if (rows > 16u) {
                        ok = ok && hipMemcpy(got_otf.data(), d_out_otf, out_bytes, hipMemcpyDeviceToHost) == hipSuccess;
                    }
                    for (std::uint32_t r = 0u; ok && r < rows; ++r) {
                        for (std::uint32_t o = 0u; o < n_out; ++o) {
                            const double wv = want[static_cast<std::size_t>(r) * n_out + o];
                            const double pqv = bf16_to_f32(
                                got_pq[static_cast<std::size_t>(r) * out_stride + o].data);
                            err_sq += (pqv - wv) * (pqv - wv);
                            ref_sq += wv * wv;
                            if (rows > 16u) {
                                const double otfv = bf16_to_f32(
                                    got_otf[static_cast<std::size_t>(r) * out_stride + o].data);
                                otf_err_sq += (otfv - wv) * (otfv - wv);
                            }
                        }
                    }
                } else {
                    std::vector<float> got_pq(static_cast<std::size_t>(rows) * out_stride);
                    ok = ok && hipMemcpy(got_pq.data(), d_out_pq, out_bytes, hipMemcpyDeviceToHost) == hipSuccess;
                    for (std::uint32_t r = 0u; ok && r < rows; ++r) {
                        for (std::uint32_t o = 0u; o < n_out; ++o) {
                            const double wv = want[static_cast<std::size_t>(r) * n_out + o];
                            const double pqv = got_pq[static_cast<std::size_t>(r) * out_stride + o];
                            err_sq += (pqv - wv) * (pqv - wv);
                            ref_sq += wv * wv;
                        }
                    }
                }
                const double rel_l2 = std::sqrt(err_sq / std::max(ref_sq, 1e-12));
                const double otf_rel_l2 = std::sqrt(otf_err_sq / std::max(ref_sq, 1e-12));
                std::fprintf(stderr, "%s pq_rel_L2=%g otf_rel_L2=%g\n", label, rel_l2, otf_rel_l2);
                context.check(ok && rel_l2 < 1.0e-4 && otf_rel_l2 < 1.0e-4, label);
            } else {
                context.check(false, label);
            }
            (void)hipFree(d_wc);
            (void)hipFree(d_ws);
            (void)hipFree(d_ac);
            (void)hipFree(d_as);
            (void)hipFree(d_in);
            (void)hipFree(d_out_pq);
            (void)hipFree(d_out_otf);
        };

        run_w8a8_down_parity(1u, 129u, 96u, 0u, false, "hc_down_w8a8 M=1 N=129 K=96 F32");
        run_w8a8_down_parity(17u, 256u, 8192u, 16u, true, "hc_down_w8a8 M=17 N=256 K=8192 strided");
        run_w8a8_down_parity(33u, 129u, 320u, 8u, true, "hc_down_w8a8 M=33 N=129 K=320 strided");
        run_w8a8_down_parity(64u, 256u, 8192u, 0u, false, "hc_down_w8a8 M=64 N=256 K=8192 F32");
        run_w8a8_down_parity(529u, 256u, 512u, 0u, true, "hc_down_w8a8 M=529 N=256 K=512 tile64x128_k128");
        run_w8a8_down_parity(2048u, 33u, 32u, 0u, true, "hc_down M=2048 N=33 K=32");
        run_w8a8_down_parity(4096u, 33u, 96u, 0u, true, "hc_down M=4096 N=33 K=96");
        run_w8a8_down_parity(529u, 256u, 160u, 0u, true, "hc_down_w8a8 M=529 N=256 K=160 tail_k128");
        run_w8a8_down_parity(529u, 640u, 256u, 0u, true, "hc_down_w8a8 M=529 N=640 K=256 tile64x128");
        run_w8a8_down_parity(1025u, 256u, 256u, 0u, true, "hc_down_w8a8 M=1025 N=256 K=256 tile128x64");
        run_w8a8_down_parity(2048u, 256u, 512u, 0u, true, "hc_down_w8a8 M=2048 N=256 K=512 tile128x64");
    }

    {
        auto run_pq_up_mix_parity = [&](std::uint32_t rows, std::uint32_t hidden, std::uint32_t k_in,
                                        std::uint32_t pad, std::uint32_t sigmoid_gate,
                                        float silu_scale, const char* label) {
            constexpr std::uint32_t hc = 4u;
            const std::uint32_t width = hc * hidden;
            const std::uint32_t in_stride = k_in + pad;
            const std::uint32_t norm_stride = width + pad;
            const std::uint32_t out_stride = hidden + pad;
            const std::uint32_t ng = k_in / 32u;

            const auto h_w_bf16 = random_bf16(static_cast<std::size_t>(width) * k_in, rng);
            const auto h_in = random_bf16(static_cast<std::size_t>(rows) * in_stride, rng);
            const auto h_norm = random_bf16(static_cast<std::size_t>(rows) * norm_stride, rng);

            std::vector<std::uint8_t> w_codes(static_cast<std::size_t>(width) * k_in);
            std::vector<shelf::fp16_t> w_scales(static_cast<std::size_t>(width) * ng);
            for (std::uint32_t o = 0u; o < width; ++o) {
                for (std::uint32_t g = 0u; g < ng; ++g) {
                    float amax = 0.0f;
                    for (std::uint32_t t = 0u; t < 32u; ++t) {
                        amax = std::max(
                            amax, std::fabs(bf16_to_f32(
                                      h_w_bf16[static_cast<std::size_t>(o) * k_in + g * 32u + t].data)));
                    }
                    const float sf = amax > 0.0f ? (amax / 127.0f) : 1.0f;
                    const shelf::fp16_t s16 = shelf::f32_to_fp16(sf);
                    w_scales[static_cast<std::size_t>(o) * ng + g] = s16;
                    const float inv = 1.0f / shelf::fp16_to_f32(s16);
                    for (std::uint32_t t = 0u; t < 32u; ++t) {
                        const float v = bf16_to_f32(
                            h_w_bf16[static_cast<std::size_t>(o) * k_in + g * 32u + t].data);
                        const float q = std::max(-127.0f, std::min(127.0f, std::nearbyint(v * inv)));
                        w_codes[static_cast<std::size_t>(o) * k_in + g * 32u + t] =
                            static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
                    }
                }
            }

            std::vector<std::uint8_t> a_codes(static_cast<std::size_t>(rows) * k_in);
            std::vector<float> a_scales(static_cast<std::size_t>(rows) * ng);
            for (std::uint32_t r = 0u; r < rows; ++r) {
                for (std::uint32_t g = 0u; g < ng; ++g) {
                    float vals[32];
                    float amax = 0.0f;
                    for (std::uint32_t t = 0u; t < 32u; ++t) {
                        const float x = bf16_to_f32(
                            h_in[static_cast<std::size_t>(r) * in_stride + g * 32u + t].data) *
                            silu_scale;
                        const float y = x / (1.0f + std::exp(-x));
                        const float yb = bf16_to_f32(shelf::f32_to_bf16_rne(y));
                        vals[t] = yb;
                        amax = std::max(amax, std::fabs(yb));
                    }
                    const float sf = amax > 0.0f ? (amax / 127.0f) : 1.0f;
                    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
                    a_scales[static_cast<std::size_t>(r) * ng + g] = sf;
                    for (std::uint32_t t = 0u; t < 32u; ++t) {
                        const float q = std::max(-127.0f, std::min(127.0f, std::nearbyint(vals[t] * inv)));
                        a_codes[static_cast<std::size_t>(r) * k_in + g * 32u + t] =
                            static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
                    }
                }
            }

            std::vector<double> want(static_cast<std::size_t>(rows) * hidden, 0.0);
            for (std::uint32_t r = 0u; r < rows; ++r) {
                for (std::uint32_t i = 0u; i < hidden; ++i) {
                    float total = 0.0f;
                    for (std::uint32_t c = 0u; c < hc; ++c) {
                        const std::uint32_t o = c * hidden + i;
                        float dot = 0.0f;
                        for (std::uint32_t g = 0u; g < ng; ++g) {
                            std::int32_t idot = 0;
                            for (std::uint32_t t = 0u; t < 32u; ++t) {
                                const std::int32_t aq = static_cast<std::int8_t>(
                                    a_codes[static_cast<std::size_t>(r) * k_in + g * 32u + t]);
                                const std::int32_t wq = static_cast<std::int8_t>(
                                    w_codes[static_cast<std::size_t>(o) * k_in + g * 32u + t]);
                                idot += aq * wq;
                            }
                            const float ws = shelf::fp16_to_f32(
                                w_scales[static_cast<std::size_t>(o) * ng + g]);
                            const float as = a_scales[static_cast<std::size_t>(r) * ng + g];
                            dot = std::fma(static_cast<float>(idot), ws * as, dot);
                        }
                        const float gd = bf16_to_f32(shelf::f32_to_bf16_rne(dot));
                        const float gate =
                            sigmoid_gate != 0u ? (1.0f / (1.0f + std::exp(-gd))) : gd;
                        const float nv = bf16_to_f32(
                            h_norm[static_cast<std::size_t>(r) * norm_stride + c * hidden + i].data);
                        total = std::fma(gate, nv, total);
                    }
                    want[static_cast<std::size_t>(r) * hidden + i] =
                        bf16_to_f32(shelf::f32_to_bf16_rne(total * 0.25f));
                }
            }

            void *d_wc = nullptr, *d_ws = nullptr, *d_in = nullptr, *d_ac = nullptr,
                 *d_as = nullptr, *d_norm = nullptr, *d_out = nullptr;
            const std::size_t out_elems = static_cast<std::size_t>(rows) * out_stride;
            bool ok = hipMalloc(&d_wc, w_codes.size()) == hipSuccess;
            ok = ok && hipMalloc(&d_ws, w_scales.size() * sizeof(shelf::fp16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_in, h_in.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_ac, a_codes.size()) == hipSuccess;
            ok = ok && hipMalloc(&d_as, a_scales.size() * sizeof(float)) == hipSuccess;
            ok = ok && hipMalloc(&d_norm, h_norm.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_out, out_elems * sizeof(shelf::bf16_t)) == hipSuccess;
            if (ok) {
                ok = hipMemcpy(d_wc, w_codes.data(), w_codes.size(), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_ws, w_scales.data(), w_scales.size() * sizeof(shelf::fp16_t),
                                     hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_in, h_in.data(), h_in.size() * sizeof(shelf::bf16_t),
                                     hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_norm, h_norm.data(), h_norm.size() * sizeof(shelf::bf16_t),
                                     hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && shelf::kernel::launch_silu_scale_quant_int8_g32(
                               static_cast<const shelf::bf16_t*>(d_in), in_stride,
                               static_cast<std::uint8_t*>(d_ac), k_in,
                               static_cast<float*>(d_as), ng, silu_scale, rows, k_in,
                               nullptr) == hipSuccess;
                shelf::kernel::HyperUpMixArgs args{};
                args.up_weight = d_wc;
                args.up_scales = d_ws;
                args.up_is_int8_w32 = 1u;
                args.input = d_ac;
                args.act_scales = static_cast<const float*>(d_as);
                args.act_scales_stride = ng;
                args.act_is_int8_g32 = 1u;
                args.normed = d_norm;
                args.output = d_out;
                args.rows = rows;
                args.hc = hc;
                args.hidden = hidden;
                args.k = k_in;
                args.input_stride = k_in;
                args.normed_stride = norm_stride;
                args.output_stride = out_stride;
                args.sigmoid_gate = sigmoid_gate;
                ok = ok && shelf::kernel::hyper_up_mix_wide_eligible(args);
                ok = ok && shelf::kernel::launch_hyper_up_mix(args, nullptr) == hipSuccess;
                ok = ok && hipDeviceSynchronize() == hipSuccess;
                std::vector<shelf::bf16_t> got(out_elems);
                ok = ok && hipMemcpy(got.data(), d_out, out_elems * sizeof(shelf::bf16_t),
                                     hipMemcpyDeviceToHost) == hipSuccess;
                double err_sq = 0.0, ref_sq = 0.0;
                for (std::uint32_t r = 0u; ok && r < rows; ++r) {
                    for (std::uint32_t i = 0u; i < hidden; ++i) {
                        const double gv = bf16_to_f32(
                            got[static_cast<std::size_t>(r) * out_stride + i].data);
                        const double wv = want[static_cast<std::size_t>(r) * hidden + i];
                        err_sq += (gv - wv) * (gv - wv);
                        ref_sq += wv * wv;
                    }
                }
                const double rel_l2 = std::sqrt(err_sq / std::max(ref_sq, 1e-12));
                std::fprintf(stderr, "%s rel_L2=%g\n", label, rel_l2);
                context.check(ok && rel_l2 < 1.0e-4, label);
            } else {
                context.check(false, label);
            }
            (void)hipFree(d_wc);
            (void)hipFree(d_ws);
            (void)hipFree(d_in);
            (void)hipFree(d_ac);
            (void)hipFree(d_as);
            (void)hipFree(d_norm);
            (void)hipFree(d_out);
        };

        run_pq_up_mix_parity(33u, 128u, 96u, 8u, 1u, 0.25f, "silu_pq_up_mix M=33 h=128 k=96 strided");
        run_pq_up_mix_parity(131u, 2048u, 256u, 0u, 1u, 0.25f, "silu_pq_up_mix M=131 h=2048 k=256");
        run_pq_up_mix_parity(131u, 256u, 256u, 0u, 0u, 0.25f, "silu_pq_up_mix M=131 h=256 k=256 no-sigmoid");
        run_pq_up_mix_parity(131u, 2560u, 320u, 0u, 1u, 0.25f, "silu_pq_up_mix M=131 h=2560 k=320");
        run_pq_up_mix_parity(2048u, 2048u, 256u, 0u, 1u, 0.25f, "silu_pq_up_mix M=2048 h=2048 k=256");

        {
            constexpr std::uint32_t rows = 131u;
            constexpr std::uint32_t hc = 4u;
            constexpr std::uint32_t hidden = 256u;
            constexpr std::uint32_t k_in = 128u;
            constexpr std::uint32_t ng = k_in / 32u;
            constexpr std::uint32_t width = hc * hidden;
            const auto h_w = random_bf16(static_cast<std::size_t>(width) * k_in, rng);
            const auto h_in = random_bf16(static_cast<std::size_t>(rows) * k_in, rng);
            const auto h_norm = random_bf16(static_cast<std::size_t>(rows) * width, rng);
            const auto h_inj_in = random_bf16(static_cast<std::size_t>(rows) * hc, rng);
            std::vector<std::uint8_t> w_c(h_w.size(), 1u);
            std::vector<shelf::fp16_t> w_s(static_cast<std::size_t>(width) * ng, shelf::f32_to_fp16(0.01f));
            std::vector<std::uint8_t> a_c(h_in.size(), 1u);
            std::vector<float> a_s(static_cast<std::size_t>(rows) * ng, 0.01f);
            void *d_wc = nullptr, *d_ws = nullptr, *d_ac = nullptr, *d_as = nullptr;
            void *d_n = nullptr, *d_o = nullptr, *d_ii = nullptr, *d_io = nullptr, *d_ir = nullptr;
            bool ok = hipMalloc(&d_wc, w_c.size()) == hipSuccess;
            ok = ok && hipMalloc(&d_ws, w_s.size() * sizeof(shelf::fp16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_ac, a_c.size()) == hipSuccess;
            ok = ok && hipMalloc(&d_as, a_s.size() * sizeof(float)) == hipSuccess;
            ok = ok && hipMalloc(&d_n, h_norm.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_o, static_cast<std::size_t>(rows) * hidden * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_ii, h_inj_in.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_io, h_inj_in.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_ir, h_inj_in.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            if (ok) {
                ok = hipMemcpy(d_wc, w_c.data(), w_c.size(), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_ws, w_s.data(), w_s.size() * sizeof(shelf::fp16_t), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_ac, a_c.data(), a_c.size(), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_as, a_s.data(), a_s.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_n, h_norm.data(), h_norm.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_ii, h_inj_in.data(), h_inj_in.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess;
                shelf::kernel::HyperUpMixArgs args{};
                args.up_weight = d_wc;
                args.up_scales = d_ws;
                args.up_is_int8_w32 = 1u;
                args.input = d_ac;
                args.act_scales = static_cast<const float*>(d_as);
                args.act_scales_stride = ng;
                args.act_is_int8_g32 = 1u;
                args.normed = d_n;
                args.output = d_o;
                args.rows = rows;
                args.hc = hc;
                args.hidden = hidden;
                args.k = k_in;
                args.input_stride = k_in;
                args.normed_stride = width;
                args.output_stride = hidden;
                args.sigmoid_gate = 1u;
                args.inject_input = d_ii;
                args.inject_output = d_io;
                args.inject_input_stride = hc;
                args.inject_output_stride = hc;
                args.inject_scale = 2.0f;
                args.inject_inv_hc = 0.25f;
                shelf::kernel::HyperInjectArgs iargs{};
                iargs.input = d_ii;
                iargs.output = d_ir;
                iargs.rows = rows;
                iargs.hc = hc;
                iargs.input_stride = hc;
                iargs.output_stride = hc;
                iargs.scale = 2.0f;
                iargs.inverse_hc = 0.25f;
                auto invalid = args;
                invalid.inject_input = nullptr;
                context.check(shelf::kernel::launch_hyper_up_mix(invalid, nullptr) == hipErrorInvalidValue,
                              "hyper_up_mix rejects incomplete inject pair");
                invalid = args;
                invalid.inject_output_stride = hc - 1u;
                context.check(shelf::kernel::launch_hyper_up_mix(invalid, nullptr) == hipErrorInvalidValue,
                              "hyper_up_mix rejects short inject stride");
                ok = ok && shelf::kernel::hyper_up_mix_wide_eligible(args);
                ok = ok && shelf::kernel::launch_hyper_up_mix(args, nullptr) == hipSuccess;
                ok = ok && shelf::kernel::launch_hyper_inject(iargs, nullptr) == hipSuccess;
                ok = ok && hipDeviceSynchronize() == hipSuccess;
                std::vector<shelf::bf16_t> got_i(h_inj_in.size()), ref_i(h_inj_in.size());
                ok = ok && hipMemcpy(got_i.data(), d_io, got_i.size() * 2u, hipMemcpyDeviceToHost) == hipSuccess;
                ok = ok && hipMemcpy(ref_i.data(), d_ir, ref_i.size() * 2u, hipMemcpyDeviceToHost) == hipSuccess;
                std::size_t idiff = 0u;
                for (std::size_t i = 0u; i < got_i.size(); ++i) {
                    if (got_i[i].data != ref_i[i].data) ++idiff;
                }
                context.check(ok && idiff == 0u, "hyper_up_mix_wide_w8a8_pq epilogue hyper_inject bit-exact");
            } else {
                context.check(false, "hyper_up_mix_wide_w8a8_pq epilogue hyper_inject alloc");
            }
            (void)hipFree(d_wc);
            (void)hipFree(d_ws);
            (void)hipFree(d_ac);
            (void)hipFree(d_as);
            (void)hipFree(d_n);
            (void)hipFree(d_o);
            (void)hipFree(d_ii);
            (void)hipFree(d_io);
            (void)hipFree(d_ir);
        }

        auto quantize_cpu_w32 = [](const std::vector<float>& src, std::uint32_t rows,
                                   std::uint32_t cols, std::vector<std::uint8_t>& codes,
                                   std::vector<shelf::fp16_t>& scales) {
            const std::uint32_t ng = cols / 32u;
            codes.resize(static_cast<std::size_t>(rows) * cols);
            scales.resize(static_cast<std::size_t>(rows) * ng);
            for (std::uint32_t r = 0u; r < rows; ++r) {
                for (std::uint32_t g = 0u; g < ng; ++g) {
                    float amax = 0.0f;
                    for (std::uint32_t j = 0u; j < 32u; ++j) {
                        amax = std::max(amax, std::fabs(src[static_cast<std::size_t>(r) * cols + g * 32u + j]));
                    }
                    const float sc_f = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
                    const shelf::fp16_t sc_h = shelf::f32_to_fp16(sc_f);
                    const float sc_q = shelf::fp16_to_f32(sc_h);
                    scales[static_cast<std::size_t>(r) * ng + g] = sc_h;
                    for (std::uint32_t j = 0u; j < 32u; ++j) {
                        const float v = src[static_cast<std::size_t>(r) * cols + g * 32u + j] / sc_q;
                        const int q = std::max(-127, std::min(127, static_cast<int>(std::nearbyintf(v))));
                        codes[static_cast<std::size_t>(r) * cols + g * 32u + j] =
                            static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
                    }
                }
            }
        };

        auto run_decode_up_mix_vec = [&](std::uint32_t rows, std::uint32_t hidden,
                                         std::uint32_t k_in, const char* label) {
            constexpr std::uint32_t hc = 4u;
            const std::uint32_t width = hc * hidden;
            std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
            std::vector<float> w_f32(static_cast<std::size_t>(width) * k_in);
            for (float& x : w_f32) x = dist(rng);
            std::vector<std::uint8_t> w_codes;
            std::vector<shelf::fp16_t> w_scales;
            quantize_cpu_w32(w_f32, width, k_in, w_codes, w_scales);
            const auto h_in = random_bf16(static_cast<std::size_t>(rows) * k_in, rng);
            const auto h_norm = random_bf16(static_cast<std::size_t>(rows) * width, rng);
            const std::uint32_t ng = k_in / 32u;
            std::vector<double> want(static_cast<std::size_t>(rows) * hidden, 0.0);
            for (std::uint32_t r = 0u; r < rows; ++r) {
                for (std::uint32_t i = 0u; i < hidden; ++i) {
                    double mix = 0.0;
                    for (std::uint32_t c = 0u; c < hc; ++c) {
                        const std::size_t wrow = static_cast<std::size_t>(c) * hidden + i;
                        double dot = 0.0;
                        for (std::uint32_t g = 0u; g < ng; ++g) {
                            const double sc = shelf::fp16_to_f32(w_scales[wrow * ng + g]);
                            double gdot = 0.0;
                            for (std::uint32_t j = 0u; j < 32u; ++j) {
                                const std::uint32_t kk = g * 32u + j;
                                const double wq = static_cast<double>(
                                    static_cast<std::int8_t>(w_codes[wrow * k_in + kk]));
                                const double xv = bf16_to_f32(h_in[static_cast<std::size_t>(r) * k_in + kk].data);
                                gdot += wq * xv;
                            }
                            dot += gdot * sc;
                        }
                        const double gd = bf16_to_f32(shelf::f32_to_bf16_rne(static_cast<float>(dot)));
                        const double gate = 1.0 / (1.0 + std::exp(-gd));
                        const double nv = bf16_to_f32(
                            h_norm[static_cast<std::size_t>(r) * width + c * hidden + i].data);
                        mix += gate * nv;
                    }
                    want[static_cast<std::size_t>(r) * hidden + i] =
                        bf16_to_f32(shelf::f32_to_bf16_rne(static_cast<float>(mix * 0.25)));
                }
            }
            void *d_wc = nullptr, *d_ws = nullptr, *d_in = nullptr, *d_norm = nullptr, *d_out = nullptr;
            bool ok = hipMalloc(&d_wc, w_codes.size()) == hipSuccess;
            ok = ok && hipMalloc(&d_ws, w_scales.size() * sizeof(shelf::fp16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_in, h_in.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_norm, h_norm.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_out, static_cast<std::size_t>(rows) * hidden * sizeof(shelf::bf16_t)) == hipSuccess;
            if (ok) {
                ok = hipMemcpy(d_wc, w_codes.data(), w_codes.size(), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_ws, w_scales.data(), w_scales.size() * sizeof(shelf::fp16_t), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_in, h_in.data(), h_in.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_norm, h_norm.data(), h_norm.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess;
                shelf::kernel::HyperUpMixArgs args{};
                args.up_weight = d_wc;
                args.up_scales = d_ws;
                args.up_is_int8_w32 = 1u;
                args.input = d_in;
                args.normed = d_norm;
                args.output = d_out;
                args.rows = rows;
                args.hc = hc;
                args.hidden = hidden;
                args.k = k_in;
                args.input_stride = k_in;
                args.normed_stride = width;
                args.output_stride = hidden;
                args.sigmoid_gate = 1u;
                ok = ok && shelf::kernel::launch_hyper_up_mix(args, nullptr) == hipSuccess;
                ok = ok && hipDeviceSynchronize() == hipSuccess;
                std::vector<shelf::bf16_t> got(static_cast<std::size_t>(rows) * hidden);
                ok = ok && hipMemcpy(got.data(), d_out, got.size() * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess;
                double max_abs = 0.0;
                for (std::size_t idx = 0u; ok && idx < got.size(); ++idx) {
                    max_abs = std::max(max_abs, std::fabs(static_cast<double>(bf16_to_f32(got[idx].data)) - want[idx]));
                }
                std::fprintf(stderr, "%s max_abs=%g\n", label, max_abs);
                context.check(ok && max_abs <= 1.5e-2, label);
            } else {
                context.check(false, label);
            }
            (void)hipFree(d_wc);
            (void)hipFree(d_ws);
            (void)hipFree(d_in);
            (void)hipFree(d_norm);
            (void)hipFree(d_out);
        };
        run_decode_up_mix_vec(1u, 2560u, 320u, "hyper_up_mix_int8_vec M=1 h=2560 k=320");
        run_decode_up_mix_vec(4u, 2560u, 320u, "hyper_up_mix_int8_vec M=4 h=2560 k=320");
        run_decode_up_mix_vec(8u, 2560u, 320u, "hyper_up_mix_int8_vec M=8 h=2560 k=320");
        run_decode_up_mix_vec(16u, 2560u, 320u, "hyper_up_mix_int8_vec M=16 h=2560 k=320");

        auto run_rmsnorm_quant_down = [&](std::uint32_t rows, std::uint32_t hidden,
                                          std::uint32_t lowrank, const char* label) {
            constexpr std::uint32_t hc = 4u;
            const std::uint32_t width = hc * hidden;
            const std::uint32_t ng = width / 32u;
            const auto h_in = random_bf16(static_cast<std::size_t>(rows) * width, rng);
            const auto h_nw = random_bf16(width, rng);
            std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
            std::vector<float> w_f32(static_cast<std::size_t>(lowrank) * width);
            for (float& x : w_f32) x = dist(rng);
            std::vector<std::uint8_t> w_codes;
            std::vector<shelf::fp16_t> w_scales;
            quantize_cpu_w32(w_f32, lowrank, width, w_codes, w_scales);

            std::vector<shelf::bf16_t> ref_norm(static_cast<std::size_t>(rows) * width);
            for (std::uint32_t r = 0u; r < rows; ++r) {
                for (std::uint32_t c = 0u; c < hc; ++c) {
                    double sq = 0.0;
                    for (std::uint32_t i = 0u; i < hidden; ++i) {
                        const double v = bf16_to_f32(h_in[static_cast<std::size_t>(r) * width + c * hidden + i].data);
                        sq += v * v;
                    }
                    const double inv = 1.0 / std::sqrt(sq / static_cast<double>(hidden) + 1e-6);
                    for (std::uint32_t i = 0u; i < hidden; ++i) {
                        const double v = bf16_to_f32(h_in[static_cast<std::size_t>(r) * width + c * hidden + i].data);
                        const double w = bf16_to_f32(h_nw[c * hidden + i].data);
                        ref_norm[static_cast<std::size_t>(r) * width + c * hidden + i] =
                            shelf::bf16_t{shelf::f32_to_bf16_rne(static_cast<float>((v * inv) * (1.0 + w)))};
                    }
                }
            }

            void *d_in = nullptr, *d_nw = nullptr, *d_norm = nullptr;
            void *d_ac = nullptr, *d_as = nullptr, *d_wc = nullptr, *d_ws = nullptr;
            void *d_out = nullptr, *d_ref_out = nullptr;
            int32_t* d_split = nullptr;
            const std::size_t split_bytes = shelf::kernel::int8_w32_splitk_workspace_bytes(rows, lowrank, width);
            bool ok = hipMalloc(&d_in, h_in.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_nw, h_nw.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_norm, h_in.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_ac, static_cast<std::size_t>(rows) * width) == hipSuccess;
            ok = ok && hipMalloc(&d_as, static_cast<std::size_t>(rows) * ng * sizeof(float)) == hipSuccess;
            ok = ok && hipMalloc(&d_wc, w_codes.size()) == hipSuccess;
            ok = ok && hipMalloc(&d_ws, w_scales.size() * sizeof(shelf::fp16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_out, static_cast<std::size_t>(rows) * lowrank * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_ref_out, static_cast<std::size_t>(rows) * lowrank * sizeof(shelf::bf16_t)) == hipSuccess;
            if (split_bytes != 0u)
                ok = ok && hipMalloc(reinterpret_cast<void**>(&d_split), split_bytes) == hipSuccess;
            if (ok) {
                ok = hipMemcpy(d_in, h_in.data(), h_in.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_wc, w_codes.data(), w_codes.size(), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_ws, w_scales.data(), w_scales.size() * sizeof(shelf::fp16_t), hipMemcpyHostToDevice) == hipSuccess;
                shelf::kernel::RmsNormQuantInt8G32Args rargs{};
                rargs.input = d_in;
                rargs.weight = d_nw;
                rargs.norm_output = d_norm;
                rargs.quant_codes = d_ac;
                rargs.quant_scales = static_cast<float*>(d_as);
                rargs.rows = rows;
                rargs.hc = hc;
                rargs.hidden = hidden;
                rargs.input_stride = width;
                rargs.norm_output_stride = width;
                rargs.quant_codes_stride = width;
                rargs.quant_scales_stride = ng;
                rargs.eps = 1e-6f;
                ok = ok && shelf::kernel::launch_rmsnorm_oneplus_quant_int8_g32(rargs, nullptr) == hipSuccess;
                ok = ok && shelf::kernel::launch_linear_int8_w32_w8a8_prequant(
                               static_cast<const std::uint8_t*>(d_ac), width,
                               static_cast<const float*>(d_as), ng,
                               static_cast<const std::uint8_t*>(d_wc),
                               static_cast<const shelf::fp16_t*>(d_ws),
                               d_out, lowrank, shelf::kernel::Int8W32GemmOutputDType::BF16,
                               rows, lowrank, width, nullptr, d_split, split_bytes) == hipSuccess;
                if (ok && split_bytes != 0u) {
                    const std::size_t legacy_group_bytes =
                        static_cast<std::size_t>(rows) * lowrank * (width / 32u) * sizeof(int32_t);
                    context.check(split_bytes < legacy_group_bytes,
                                  "Split-K workspace reduces partial buffer below per-group int32");
                    ok = shelf::kernel::launch_linear_int8_w32_w8a8_prequant(
                             static_cast<const std::uint8_t*>(d_ac), width,
                             static_cast<const float*>(d_as), ng,
                             static_cast<const std::uint8_t*>(d_wc),
                             static_cast<const shelf::fp16_t*>(d_ws), d_ref_out, lowrank,
                             shelf::kernel::Int8W32GemmOutputDType::BF16, rows, lowrank, width,
                             nullptr, d_split, split_bytes - 1u) == hipSuccess;
                    std::vector<std::uint16_t> split(static_cast<std::size_t>(rows) * lowrank);
                    std::vector<std::uint16_t> serial(split.size());
                    ok = ok && hipMemcpy(split.data(), d_out, split.size() * sizeof(split[0]), hipMemcpyDeviceToHost) == hipSuccess;
                    ok = ok && hipMemcpy(serial.data(), d_ref_out, serial.size() * sizeof(serial[0]), hipMemcpyDeviceToHost) == hipSuccess;
                    std::vector<std::int8_t> codes(static_cast<std::size_t>(rows) * width);
                    std::vector<float> scales(static_cast<std::size_t>(rows) * ng);
                    ok = ok && hipMemcpy(codes.data(), d_ac, codes.size(), hipMemcpyDeviceToHost) == hipSuccess;
                    ok = ok && hipMemcpy(scales.data(), d_as, scales.size() * sizeof(float),
                                         hipMemcpyDeviceToHost) == hipSuccess;
                    double max_split_diff = 0.0;
                    for (std::size_t idx = 0u; ok && idx < split.size(); ++idx) {
                        const double a = bf16_to_f32(split[idx]);
                        const double b = bf16_to_f32(serial[idx]);
                        ok = std::isfinite(a) && std::isfinite(b);
                        if (a == b) continue;
                        max_split_diff = std::max(max_split_diff, std::fabs(a - b));
                        const auto row = idx / lowrank;
                        const auto col = idx % lowrank;
                        double ref = 0.0;
                        for (std::size_t g = 0; g < ng; ++g) {
                            int dot = 0;
                            for (std::size_t j = g * 32; j < (g + 1) * 32; ++j)
                                dot += codes[row * width + j] *
                                       static_cast<std::int8_t>(w_codes[col * width + j]);
                            ref += static_cast<double>(dot) * scales[row * ng + g] *
                                   shelf::fp16_to_f32(w_scales[col * ng + g]);
                        }
                        const double limit = std::fabs(ref) / 256.0 + 2e-5;
                        ok = ok && std::fabs(a - ref) <= limit && std::fabs(b - ref) <= limit;
                    }
                    std::fprintf(stderr, "%s Split-K max_abs=%g\n", label, max_split_diff);
                    context.check(ok, "Split-K と非分割結果が倍精度の参照値の丸め範囲に収まる");
                }
                ok = ok && shelf::kernel::launch_linear_int8_w32(
                               static_cast<const shelf::bf16_t*>(d_norm), width,
                               static_cast<const std::uint8_t*>(d_wc),
                               static_cast<const shelf::fp16_t*>(d_ws),
                               d_ref_out, lowrank, shelf::kernel::Int8W32GemmOutputDType::BF16,
                               rows, lowrank, width, nullptr, false) == hipSuccess;
                ok = ok && hipDeviceSynchronize() == hipSuccess;
                std::vector<shelf::bf16_t> got_out(static_cast<std::size_t>(rows) * lowrank);
                std::vector<shelf::bf16_t> ref_out(static_cast<std::size_t>(rows) * lowrank);
                ok = ok && hipMemcpy(got_out.data(), d_out, got_out.size() * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess;
                ok = ok && hipMemcpy(ref_out.data(), d_ref_out, ref_out.size() * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess;
                double err_sq = 0.0, ref_sq = 0.0;
                for (std::size_t idx = 0u; ok && idx < got_out.size(); ++idx) {
                    const double g = bf16_to_f32(got_out[idx].data);
                    const double r = bf16_to_f32(ref_out[idx].data);
                    err_sq += (g - r) * (g - r);
                    ref_sq += r * r;
                }
                const double rel_l2 = std::sqrt(err_sq / std::max(ref_sq, 1e-12));
                std::fprintf(stderr, "%s rel_L2=%g\n", label, rel_l2);
                context.check(ok && rel_l2 < 1.5e-2, label);
                std::vector<shelf::bf16_t> edge(width);
                edge[1].data = 0x0080u;
                edge[hidden].data = 0x7fc0u;
                edge[2u * hidden].data = 0x7f80u;
                rargs.rows = 1u;
                rargs.eps = 1.0f;
                ok = ok && hipMemcpy(d_in, edge.data(), width * sizeof(edge[0]), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemset(d_nw, 0, width * sizeof(edge[0])) == hipSuccess;
                ok = ok && shelf::kernel::launch_rmsnorm_oneplus_quant_int8_g32(rargs, nullptr) == hipSuccess;
                std::vector<std::int8_t> codes(width);
                std::vector<float> scales(ng);
                ok = ok && hipMemcpy(codes.data(), d_ac, width, hipMemcpyDeviceToHost) == hipSuccess;
                ok = ok && hipMemcpy(scales.data(), d_as, ng * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess;
                for (std::uint32_t c = 0; c < width; ++c) {
                    ok = ok && codes[c] == (c == 1u ? 1 : 0);
                }
                for (float scale : scales) ok = ok && std::isfinite(scale) && scale > 0.0f;
                context.check(ok && scales[0] == 0x1p-126f, "RMSNorm INT8 finite scales and codes");
            } else {
                context.check(false, label);
            }
            (void)hipFree(d_in);
            (void)hipFree(d_nw);
            (void)hipFree(d_norm);
            (void)hipFree(d_ac);
            (void)hipFree(d_as);
            (void)hipFree(d_wc);
            (void)hipFree(d_ws);
            (void)hipFree(d_out);
            (void)hipFree(d_ref_out);
            (void)hipFree(d_split);
        };
        for (auto rows : {1u, 3u, 5u, 9u, 15u, 17u, 33u, 63u, 65u}) {
            run_rmsnorm_quant_down(rows, 512u, 65u, "rmsnorm quant down partial tiles");
        }
        run_rmsnorm_quant_down(17u, 544u, 513u, "Split-K 端数タイル");
        run_rmsnorm_quant_down(16u, 2560u, 320u, "rmsnorm_quant_w8a8_down M=16 h=2560 r=320");
        run_rmsnorm_quant_down(32u, 2560u, 320u, "rmsnorm_quant_w8a8_down M=32 h=2560 r=320");
        run_rmsnorm_quant_down(64u, 2560u, 320u, "rmsnorm_quant_w8a8_down M=64 h=2560 r=320");

        auto run_hc_read_fused = [&](std::uint32_t rows, std::uint32_t hidden,
                                     std::uint32_t lowrank, bool with_rmsnorm, bool with_inject,
                                     bool use_graph, const char* label) {
            constexpr std::uint32_t hc = 4u;
            const float inject_scale = with_rmsnorm ? 2.0f : -0.5f;
            const std::uint32_t width = hc * hidden;
            const auto h_raw = random_bf16(static_cast<std::size_t>(rows) * width, rng);
            const auto h_nw = random_bf16(width, rng);
            const auto h_inj_w = random_bf16(static_cast<std::size_t>(hc) * width, rng);
            std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
            std::vector<float> down_f32(static_cast<std::size_t>(lowrank) * width);
            std::vector<float> up_f32(static_cast<std::size_t>(width) * lowrank);
            for (float& x : down_f32) x = dist(rng);
            for (float& x : up_f32) x = dist(rng);
            std::vector<std::uint8_t> d_codes, u_codes;
            std::vector<shelf::fp16_t> d_scales, u_scales;
            quantize_cpu_w32(down_f32, lowrank, width, d_codes, d_scales);
            quantize_cpu_w32(up_f32, width, lowrank, u_codes, u_scales);

            std::vector<shelf::bf16_t> h_norm(static_cast<std::size_t>(rows) * width);
            if (with_rmsnorm) {
                for (std::uint32_t r = 0u; r < rows; ++r) {
                    for (std::uint32_t c = 0u; c < hc; ++c) {
                        double sq = 0.0;
                        for (std::uint32_t i = 0u; i < hidden; ++i) {
                            const double v = bf16_to_f32(h_raw[static_cast<std::size_t>(r) * width + c * hidden + i].data);
                            sq += v * v;
                        }
                        const double inv = 1.0 / std::sqrt(sq / static_cast<double>(hidden) + 1e-6);
                        for (std::uint32_t i = 0u; i < hidden; ++i) {
                            const double v = bf16_to_f32(h_raw[static_cast<std::size_t>(r) * width + c * hidden + i].data);
                            const double w = bf16_to_f32(h_nw[c * hidden + i].data);
                            h_norm[static_cast<std::size_t>(r) * width + c * hidden + i] =
                                shelf::bf16_t{shelf::f32_to_bf16_rne(static_cast<float>((v * inv) * (1.0 + w)))};
                        }
                    }
                }
            } else {
                h_norm = h_raw;
            }

            const std::uint32_t d_ng = width / 32u;
            const std::uint32_t u_ng = lowrank / 32u;
            std::vector<shelf::bf16_t> ref_act(static_cast<std::size_t>(rows) * lowrank);
            for (std::uint32_t r = 0u; r < rows; ++r) {
                for (std::uint32_t n = 0u; n < lowrank; ++n) {
                    double dot = 0.0;
                    for (std::uint32_t g = 0u; g < d_ng; ++g) {
                        const double sc = shelf::fp16_to_f32(d_scales[static_cast<std::size_t>(n) * d_ng + g]);
                        double gd = 0.0;
                        for (std::uint32_t j = 0u; j < 32u; ++j) {
                            const std::uint32_t kk = g * 32u + j;
                            gd += static_cast<double>(static_cast<std::int8_t>(d_codes[static_cast<std::size_t>(n) * width + kk])) *
                                  bf16_to_f32(h_norm[static_cast<std::size_t>(r) * width + kk].data);
                        }
                        dot += gd * sc;
                    }
                    const double db = bf16_to_f32(shelf::f32_to_bf16_rne(static_cast<float>(dot)));
                    const double xs = db * 0.25;
                    ref_act[static_cast<std::size_t>(r) * lowrank + n] =
                        shelf::bf16_t{shelf::f32_to_bf16_rne(static_cast<float>(xs / (1.0 + std::exp(-xs))))};
                }
            }
            std::vector<double> ref_out(static_cast<std::size_t>(rows) * hidden, 0.0);
            for (std::uint32_t r = 0u; r < rows; ++r) {
                for (std::uint32_t i = 0u; i < hidden; ++i) {
                    double mix = 0.0;
                    for (std::uint32_t c = 0u; c < hc; ++c) {
                        const std::size_t wrow = static_cast<std::size_t>(c) * hidden + i;
                        double dot = 0.0;
                        for (std::uint32_t g = 0u; g < u_ng; ++g) {
                            const double sc = shelf::fp16_to_f32(u_scales[wrow * u_ng + g]);
                            double gd = 0.0;
                            for (std::uint32_t j = 0u; j < 32u; ++j) {
                                const std::uint32_t kk = g * 32u + j;
                                gd += static_cast<double>(static_cast<std::int8_t>(u_codes[wrow * lowrank + kk])) *
                                      bf16_to_f32(ref_act[static_cast<std::size_t>(r) * lowrank + kk].data);
                            }
                            dot += gd * sc;
                        }
                        const double gd = bf16_to_f32(shelf::f32_to_bf16_rne(static_cast<float>(dot)));
                        const double gate = 1.0 / (1.0 + std::exp(-gd));
                        mix += gate * bf16_to_f32(h_norm[static_cast<std::size_t>(r) * width + c * hidden + i].data);
                    }
                    ref_out[static_cast<std::size_t>(r) * hidden + i] =
                        bf16_to_f32(shelf::f32_to_bf16_rne(static_cast<float>(mix * 0.25)));
                }
            }
            std::vector<double> ref_inj(static_cast<std::size_t>(rows) * hc, 0.0);
            if (with_inject) {
                for (std::uint32_t r = 0u; r < rows; ++r) {
                    for (std::uint32_t c = 0u; c < hc; ++c) {
                        double dot = 0.0;
                        for (std::uint32_t kk = 0u; kk < width; ++kk) {
                            dot += bf16_to_f32(h_inj_w[static_cast<std::size_t>(c) * width + kk].data) *
                                   bf16_to_f32(h_norm[static_cast<std::size_t>(r) * width + kk].data);
                        }
                        const double db = bf16_to_f32(shelf::f32_to_bf16_rne(static_cast<float>(dot)));
                        ref_inj[static_cast<std::size_t>(r) * hc + c] =
                            bf16_to_f32(shelf::f32_to_bf16_rne(static_cast<float>(inject_scale / (1.0 + std::exp(-db * 0.25)))));
                    }
                }
            }

            void *d_raw = nullptr, *d_nw = nullptr, *d_norm = nullptr;
            void *d_dc = nullptr, *d_ds = nullptr, *d_iw = nullptr;
            void *d_act = nullptr, *d_uc = nullptr, *d_us = nullptr;
            void *d_out = nullptr, *d_inj = nullptr;
            shelf::kernel::HyperReadWorkState* work = nullptr;
            hipStream_t strm = nullptr;
            const std::uint32_t cu_mask[] = {3u, 0u};
            const bool limited = rows == 7u;
            bool ok = (limited ? hipExtStreamCreateWithCUMask(&strm, 2u, cu_mask)
                               : hipStreamCreate(&strm)) == hipSuccess;
            ok = ok && hipMalloc(&d_raw, h_raw.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_nw, h_nw.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_norm, h_norm.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_dc, d_codes.size()) == hipSuccess;
            ok = ok && hipMalloc(&d_ds, d_scales.size() * sizeof(shelf::fp16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_iw, h_inj_w.size() * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_act, static_cast<std::size_t>(rows) * lowrank * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_uc, u_codes.size()) == hipSuccess;
            ok = ok && hipMalloc(&d_us, u_scales.size() * sizeof(shelf::fp16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_out, static_cast<std::size_t>(rows) * hidden * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&d_inj, static_cast<std::size_t>(rows) * hc * sizeof(shelf::bf16_t)) == hipSuccess;
            ok = ok && hipMalloc(&work, sizeof(*work)) == hipSuccess;
            ok = ok && hipMemset(work, 0, sizeof(*work)) == hipSuccess;
            if (ok) {
                ok = hipMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_norm, h_norm.data(), h_norm.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_dc, d_codes.data(), d_codes.size(), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_ds, d_scales.data(), d_scales.size() * sizeof(shelf::fp16_t), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_iw, h_inj_w.data(), h_inj_w.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_uc, u_codes.data(), u_codes.size(), hipMemcpyHostToDevice) == hipSuccess;
                ok = ok && hipMemcpy(d_us, u_scales.data(), u_scales.size() * sizeof(shelf::fp16_t), hipMemcpyHostToDevice) == hipSuccess;

                shelf::kernel::HyperReadFusedArgs args{};
                args.work = work;
                args.raw_input = with_rmsnorm ? d_raw : nullptr;
                args.norm_weight = with_rmsnorm ? d_nw : nullptr;
                args.normed = d_norm;
                args.down_codes = d_dc;
                args.down_scales = d_ds;
                args.inject_weight = with_inject ? d_iw : nullptr;
                args.down_act = d_act;
                args.up_codes = d_uc;
                args.up_scales = d_us;
                args.output = d_out;
                args.injection = with_inject ? d_inj : nullptr;
                args.rows = rows;
                args.hc = hc;
                args.hidden = hidden;
                args.lowrank = lowrank;
                args.raw_stride = width;
                args.normed_stride = width;
                args.down_act_stride = lowrank;
                args.output_stride = hidden;
                args.injection_stride = hc;
                args.eps = 1e-6f;
                args.silu_scale = 0.25f;
                args.inject_scale = inject_scale;
                args.inject_inv_hc = 0.25f;
                args.sigmoid_gate = 1u;

                ok = ok && shelf::kernel::hyper_read_fused_eligible(args);
                auto invalid = args;
                invalid.output = static_cast<shelf::bf16_t*>(d_norm) + 2;
                ok = ok && !shelf::kernel::hyper_read_fused_eligible(invalid);
                invalid = args;
                invalid.rows = 0u;
                ok = ok && !shelf::kernel::hyper_read_fused_eligible(invalid);
                for (uint32_t n = 17u; n <= 48u; ++n) {
                    invalid.rows = n;
                    ok = ok && !shelf::kernel::hyper_read_fused_eligible(invalid);
                }
                if (ok && use_graph) {
                    hipGraph_t graph = nullptr;
                    hipGraphExec_t exec = nullptr;
                    ok = hipStreamBeginCapture(strm, hipStreamCaptureModeGlobal) == hipSuccess;
                    ok = ok && shelf::kernel::launch_hyper_read_fused_int8_w32(args, strm, true) == hipSuccess;
                    ok = ok && hipStreamEndCapture(strm, &graph) == hipSuccess;
                    std::size_t nodes = 0;
                    ok = ok && hipGraphGetNodes(graph, nullptr, &nodes) == hipSuccess && nodes == 1u;
                    ok = ok && hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess;
                    for (int rep = 0; ok && rep < 3; ++rep) {
                        ok = hipMemsetAsync(d_out, 0xff, static_cast<std::size_t>(rows) * hidden * 2u, strm) == hipSuccess;
                        ok = ok && hipGraphLaunch(exec, strm) == hipSuccess;
                    }
                    ok = ok && hipStreamSynchronize(strm) == hipSuccess;
                    if (exec != nullptr) (void)hipGraphExecDestroy(exec);
                    if (graph != nullptr) (void)hipGraphDestroy(graph);
                } else if (ok) {
                    ok = shelf::kernel::launch_hyper_read_fused_int8_w32(args, strm, true) == hipSuccess;
                    ok = ok && hipStreamSynchronize(strm) == hipSuccess;
                }

                std::vector<shelf::bf16_t> got_out(static_cast<std::size_t>(rows) * hidden);
                std::vector<shelf::bf16_t> got_inj(static_cast<std::size_t>(rows) * hc);
                ok = ok && hipMemcpy(got_out.data(), d_out, got_out.size() * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess;
                if (with_inject) {
                    ok = ok && hipMemcpy(got_inj.data(), d_inj, got_inj.size() * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess;
                }
                shelf::kernel::HyperReadWorkState counters{};
                ok = ok && hipMemcpy(&counters, work, sizeof(counters), hipMemcpyDeviceToHost) == hipSuccess;
                ok = ok && !counters.norm_next && !counters.norm_done && !counters.projection_next &&
                     !counters.projection_done && !counters.retired && !counters.reduce_next && !counters.reduce_done;
                double max_out = 0.0;
                for (std::size_t idx = 0u; ok && idx < got_out.size(); ++idx) {
                    ok = std::isfinite(bf16_to_f32(got_out[idx].data));
                    max_out = std::max(max_out, std::fabs(static_cast<double>(bf16_to_f32(got_out[idx].data)) - ref_out[idx]));
                }
                double max_inj = 0.0;
                if (with_inject) {
                    for (std::size_t idx = 0u; ok && idx < got_inj.size(); ++idx) {
                        ok = std::isfinite(bf16_to_f32(got_inj[idx].data));
                        max_inj = std::max(max_inj, std::fabs(static_cast<double>(bf16_to_f32(got_inj[idx].data)) - ref_inj[idx]));
                    }
                }
                std::fprintf(stderr, "%s max_out=%g max_inj=%g\n", label, max_out, max_inj);
                context.check(ok && max_out <= 2.5e-2 && max_inj <= 2.5e-2, label);
                if (rows == 4u && hidden == 96u) {
                    args.raw_input = nullptr;
                    args.inject_weight = nullptr;
                    std::fill(h_norm.begin(), h_norm.end(), shelf::bf16_t{});
                    h_norm[0].data = shelf::f32_to_bf16_rne(4.0f);
                    h_norm[1].data = shelf::f32_to_bf16_rne(4.0f);
                    std::fill(d_codes.begin(), d_codes.end(), 0u);
                    d_codes[0] = 1u;
                    d_codes[1] = 255u;
                    const auto unit_scale = shelf::f32_to_fp16(1.0f);
                    shelf::bf16_t first{};
                    ok = ok && hipMemcpy(d_norm, h_norm.data(), h_norm.size() * sizeof(first), hipMemcpyHostToDevice) == hipSuccess;
                    ok = ok && hipMemcpy(d_dc, d_codes.data(), d_codes.size(), hipMemcpyHostToDevice) == hipSuccess;
                    ok = ok && hipMemcpy(d_ds, &unit_scale, sizeof(unit_scale), hipMemcpyHostToDevice) == hipSuccess;
                    ok = ok && shelf::kernel::launch_hyper_read_fused_int8_w32(args, strm) == hipSuccess;
                    ok = ok && hipStreamSynchronize(strm) == hipSuccess;
                    ok = ok && hipMemcpy(&first, d_act, sizeof(first), hipMemcpyDeviceToHost) == hipSuccess;
                    context.check(ok && first.data == 0u, "hyper read decodes signed int8 weights");
                }
            } else {
                context.check(false, label);
            }
            if (strm != nullptr) (void)hipStreamDestroy(strm);
            (void)hipFree(work);
            (void)hipFree(d_raw);
            (void)hipFree(d_nw);
            (void)hipFree(d_norm);
            (void)hipFree(d_dc);
            (void)hipFree(d_ds);
            (void)hipFree(d_iw);
            (void)hipFree(d_act);
            (void)hipFree(d_uc);
            (void)hipFree(d_us);
            (void)hipFree(d_out);
            (void)hipFree(d_inj);
        };
        for (std::uint32_t rows = 1u; rows <= 16u; ++rows) {
            run_hc_read_fused(rows, 96u, 64u, true, true, true, "hc_read_fused partial row tiles");
        }
        for (std::uint32_t rows = 3u; rows <= 8u; ++rows) {
            run_hc_read_fused(rows, 256u, 64u, true, true, true, "HC split-k boundary");
        }
        run_hc_read_fused(15u, 96u, 576u, false, true, false, "hc_read_fused global activation");
        run_hc_read_fused(1u, 2560u, 320u, true, true, true, "hc_read_fused M=1 h=2560 r=320 rms+inj graph");
        run_hc_read_fused(3u, 2560u, 320u, true, true, true, "hc_read_fused M=3 h=2560 r=320 wmma graph");
        run_hc_read_fused(4u, 2560u, 320u, true, true, false, "hc_read_fused M=4 h=2560 r=320 rms+inj");
        run_hc_read_fused(8u, 2560u, 320u, false, true, false, "hc_read_fused M=8 h=2560 r=320 inj");
        run_hc_read_fused(12u, 2560u, 320u, true, true, true, "hc_read_fused M=12 h=2560 r=320 wmma graph");
        run_hc_read_fused(16u, 2560u, 320u, true, false, true, "hc_read_fused M=16 h=2560 r=320 mixer graph");
        run_hc_read_fused(1u, 2048u, 256u, true, true, true, "hc_read_fused M=1 h=2048 r=256 qwen4 graph");
        run_hc_read_fused(2u, 2048u, 256u, true, true, true, "hc_read_fused M=2 h=2048 r=256 qwen4 graph");
        run_hc_read_fused(3u, 2048u, 256u, true, true, true, "hc_read_fused M=3 h=2048 r=256 qwen4 graph");
        run_hc_read_fused(4u, 2048u, 256u, true, true, true, "hc_read_fused M=4 h=2048 r=256 qwen4 graph");
        run_hc_read_fused(6u, 2048u, 256u, true, true, true, "hc_read_fused M=6 h=2048 r=256 qwen4 graph");
        run_hc_read_fused(8u, 2048u, 256u, true, true, true, "hc_read_fused M=8 h=2048 r=256 qwen4 graph");
        run_hc_read_fused(12u, 2048u, 256u, true, true, true, "hc_read_fused M=12 h=2048 r=256 qwen4 graph");
        run_hc_read_fused(16u, 2048u, 256u, true, true, true, "hc_read_fused M=16 h=2048 r=256 qwen4 graph");
    }

    std::fprintf(stderr, context.failed == 0 ? "PASS\n" : "FAILURES=%d\n", context.failed);
    return context.failed == 0 ? 0 : 1;
}
