#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/memory/types.h>
#include <shelf/kernels/fused/hyper_connection.h>
#include <shelf/kernels/optimized/rmsnorm.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    } else {
        std::fprintf(stderr, "ok: %s\n", what);
    }
}

float bf16_to_float(std::uint16_t bits) {
    const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16u;
    float value = 0.0f;
    std::memcpy(&value, &wide, sizeof(value));
    return value;
}

std::vector<shelf::bf16_t> random_bf16(std::size_t count, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<shelf::bf16_t> out(count);
    for (auto& value : out) value.data = shelf::f32_to_bf16_rne(dist(rng));
    return out;
}

}  // namespace

int main() {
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
                const float g = bf16_to_float(gate[offset].data);
                const float sigmoid = 1.0f / (1.0f + std::exp(-g));
                acc += sigmoid * bf16_to_float(normed[offset].data);
            }
            want_mix[row * kHidden + i] = acc / static_cast<float>(kHc);
        }
    }
    std::vector<float> want_apply(kRows * kWidth);
    for (std::uint32_t row = 0; row < kRows; ++row) {
        for (std::uint32_t h = 0; h < kHc; ++h) {
            const float scale = bf16_to_float(injection[row * kHc + h].data);
            for (std::uint32_t i = 0; i < kHidden; ++i) {
                const std::uint32_t offset = row * kWidth + h * kHidden + i;
                want_apply[offset] = bf16_to_float(raw[offset].data) +
                                     bf16_to_float(y[row * kHidden + i].data) * scale;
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
    check(hipMalloc(&d_gate, gate.size() * sizeof(shelf::bf16_t)) == hipSuccess,
          "hipMalloc gate");
    check(hipMalloc(&d_normed, normed.size() * sizeof(shelf::bf16_t)) == hipSuccess,
          "hipMalloc normed");
    check(hipMalloc(&d_mix, kRows * kHidden * sizeof(shelf::bf16_t)) == hipSuccess,
          "hipMalloc mix");
    check(hipMalloc(&d_raw, raw.size() * sizeof(shelf::bf16_t)) == hipSuccess,
          "hipMalloc raw");
    check(hipMalloc(&d_y, y.size() * sizeof(shelf::bf16_t)) == hipSuccess, "hipMalloc y");
    check(hipMalloc(&d_injection, injection.size() * sizeof(shelf::bf16_t)) == hipSuccess,
          "hipMalloc injection");
    check(hipMalloc(&d_apply, kRows * kWidth * sizeof(shelf::bf16_t)) == hipSuccess,
          "hipMalloc apply");

    check(hipMemcpy(d_gate, gate.data(), gate.size() * sizeof(shelf::bf16_t),
                    hipMemcpyHostToDevice) == hipSuccess, "h2d d_gate");
    check(hipMemcpy(d_normed, normed.data(), normed.size() * sizeof(shelf::bf16_t),
          hipMemcpyHostToDevice) == hipSuccess, "h2d d_normed");
    check(hipMemcpy(d_raw, raw.data(), raw.size() * sizeof(shelf::bf16_t),
                    hipMemcpyHostToDevice) == hipSuccess, "h2d d_raw");
    check(hipMemcpy(d_y, y.data(), y.size() * sizeof(shelf::bf16_t),
                    hipMemcpyHostToDevice) == hipSuccess, "h2d d_y");
    check(hipMemcpy(d_injection, injection.data(), injection.size() * sizeof(shelf::bf16_t),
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
    check(shelf::kernel::launch_hyper_mix(mix_args, nullptr) == hipSuccess,
          "hyper mix launch");
    check(hipDeviceSynchronize() == hipSuccess, "hyper mix sync");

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
    check(shelf::kernel::launch_hyper_apply(apply_args, nullptr) == hipSuccess,
          "hyper apply launch");
    check(hipDeviceSynchronize() == hipSuccess, "hyper apply sync");

    std::vector<shelf::bf16_t> got_mix(kRows * kHidden);
    std::vector<shelf::bf16_t> got_apply(kRows * kWidth);
    check(hipMemcpy(got_mix.data(), d_mix, got_mix.size() * sizeof(shelf::bf16_t),
          hipMemcpyDeviceToHost) == hipSuccess, "d2h got_mix.data()");
    check(hipMemcpy(got_apply.data(), d_apply, got_apply.size() * sizeof(shelf::bf16_t),
          hipMemcpyDeviceToHost) == hipSuccess, "d2h got_apply.data()");

    double max_mix = 0.0;
    double max_apply = 0.0;
    for (std::size_t i = 0; i < got_mix.size(); ++i) {
        max_mix = std::max(max_mix,
                           std::fabs(static_cast<double>(bf16_to_float(got_mix[i].data)) -
                                     want_mix[i]));
    }
    for (std::size_t i = 0; i < got_apply.size(); ++i) {
        max_apply = std::max(max_apply,
                             std::fabs(static_cast<double>(bf16_to_float(got_apply[i].data)) -
                                       want_apply[i]));
    }
    void* d_inject_in = nullptr;
    void* d_inject_out = nullptr;
    check(hipMalloc(&d_inject_in, kRows * kHc * sizeof(shelf::bf16_t)) == hipSuccess,
          "hipMalloc inject in");
    check(hipMalloc(&d_inject_out, kRows * kHc * sizeof(shelf::bf16_t)) == hipSuccess,
          "hipMalloc inject out");
    const auto inject_logits = random_bf16(kRows * kHc, rng);
    check(hipMemcpy(d_inject_in, inject_logits.data(),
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
    check(shelf::kernel::launch_hyper_inject(inject_args, nullptr) == hipSuccess,
          "hyper inject launch");
    check(hipDeviceSynchronize() == hipSuccess, "hyper inject sync");
    std::vector<shelf::bf16_t> got_inject(kRows * kHc);
    check(hipMemcpy(got_inject.data(), d_inject_out, got_inject.size() * sizeof(shelf::bf16_t),
          hipMemcpyDeviceToHost) == hipSuccess, "d2h got_inject.data()");
    double max_inject = 0.0;
    for (std::size_t i = 0; i < got_inject.size(); ++i) {
        const float x = bf16_to_float(inject_logits[i].data) /
                        static_cast<float>(kHc);
        const float want = 2.0f / (1.0f + std::exp(-x));
        max_inject = std::max<double>(
            max_inject, std::fabs(static_cast<double>(bf16_to_float(got_inject[i].data)) -
                                  want));
    }
    std::fprintf(stderr, "hyper inject max_abs=%g\n", max_inject);
    check(max_inject <= 2.0e-2, "hyper inject matches the CPU reference");
    (void)hipFree(d_inject_in);
    (void)hipFree(d_inject_out);

    std::fprintf(stderr, "hyper mix max_abs=%g apply max_abs=%g\n", max_mix, max_apply);
    check(max_mix <= 2.0e-2, "hyper mix matches the CPU reference");
    check(max_apply <= 2.0e-2, "hyper apply matches the CPU reference");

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
                    const float g = bf16_to_float(big_gate[offset].data);
                    acc += (1.0f / (1.0f + std::exp(-g))) *
                           bf16_to_float(big_normed[offset].data);
                }
                want_big_mix[row * kHidden + i] = acc / static_cast<float>(kHc);
            }
            for (std::uint32_t h = 0u; h < kHc; ++h) {
                const float scale = bf16_to_float(big_injection[row * kHc + h].data);
                for (std::uint32_t i = 0u; i < kHidden; ++i) {
                    const std::uint32_t offset = row * kWidth + h * kHidden + i;
                    want_big_apply[offset] =
                        bf16_to_float(big_raw[offset].data) +
                        bf16_to_float(big_y[row * kHidden + i].data) * scale;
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
                    std::fabs(static_cast<double>(bf16_to_float(got_mix[i].data)) -
                              want_big_mix[i]));
            for (std::size_t i = 0u; ok && i < got_apply.size(); ++i)
                big_apply_err = std::max(big_apply_err,
                    std::fabs(static_cast<double>(bf16_to_float(got_apply[i].data)) -
                              want_big_apply[i]));
            std::fprintf(stderr, "rows>16 mix max_abs=%g apply max_abs=%g\n",
                         big_mix_err, big_apply_err);
            check(ok && big_mix_err <= 2.0e-2, "hyper mix rows>16 matches CPU reference");
            check(ok && big_apply_err <= 2.0e-2,
                  "hyper apply rows>16 matches CPU reference");
        } else {
            check(false, "hyper rows>16 device setup");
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
                check(ok && apply_diff == 0u && norm_diff == 0u, label);
            } else {
                check(false, label);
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

    std::fprintf(stderr, failures == 0 ? "PASS\n" : "FAILURES=%d\n", failures);
    return failures == 0 ? 0 : 1;
}
