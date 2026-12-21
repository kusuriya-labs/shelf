#include <shelf/core/memory/arena.h>
#include <shelf/kernels/optimized/activation_quantize.h>
#include <shelf/kernels/optimized/linear/fp8.h>
#include <shelf/quantization/codec/e4m3.h>
#include <shelf/quantization/fp8/fp8_native.h>
#include <shelf/quantization/fp8/fp8_frag.h>
#include <shelf/runtime/execution/int8_activation_workspace.h>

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

float bf16_value(shelf::bf16_t v) {
    const std::uint32_t wide = static_cast<std::uint32_t>(v.data) << 16;
    float out = 0.0f;
    std::memcpy(&out, &wide, sizeof(out));
    return out;
}

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    } else {
        std::fprintf(stderr, "ok: %s\n", what);
    }
}

struct HostPlane {
    std::uint32_t experts = 0;
    std::uint32_t n = 0;
    std::uint32_t k = 0;
    std::vector<std::uint8_t> canonical_codes;
    std::vector<float> canonical_scales;
    std::vector<float> dequant;
};

HostPlane make_plane(std::uint32_t experts, std::uint32_t n, std::uint32_t k,
                     std::mt19937& rng) {
    HostPlane p;
    p.experts = experts;
    p.n = n;
    p.k = k;
    const std::uint32_t sn = n / 128u;
    const std::uint32_t sk = k / 128u;
    p.canonical_codes.resize(static_cast<std::size_t>(experts) * n * k);
    p.canonical_scales.resize(static_cast<std::size_t>(experts) * sn * sk);
    p.dequant.resize(static_cast<std::size_t>(experts) * n * k);
    std::vector<float> raw(static_cast<std::size_t>(experts) * n * k);
    std::normal_distribution<float> dist(0.0f, 0.05f);
    for (auto& v : raw) v = dist(rng);
    for (std::uint32_t e = 0; e < experts; ++e) {
        for (std::uint32_t rb = 0; rb < sn; ++rb) {
            for (std::uint32_t cb = 0; cb < sk; ++cb) {
                float peak = 0.0f;
                for (std::uint32_t r = 0; r < 128u; ++r) {
                    for (std::uint32_t c = 0; c < 128u; ++c) {
                        const std::uint32_t o = rb * 128u + r;
                        const std::uint32_t kk = cb * 128u + c;
                        peak = std::max(peak, std::fabs(raw[
                            (static_cast<std::size_t>(e) * n + o) * k + kk]));
                    }
                }
                const float scale = peak > 0.0f ? peak / 448.0f : 0.0f;
                p.canonical_scales[static_cast<std::size_t>(e) * sn * sk +
                                    rb * sk + cb] = scale;
                for (std::uint32_t r = 0; r < 128u; ++r) {
                    for (std::uint32_t c = 0; c < 128u; ++c) {
                        const std::uint32_t o = rb * 128u + r;
                        const std::uint32_t kk = cb * 128u + c;
                        const std::size_t idx =
                            (static_cast<std::size_t>(e) * n + o) * k + kk;
                        const float w = raw[idx];
                        const float q = scale > 0.0f ? w / scale : 0.0f;
                        const std::uint8_t code =
                            shelf::quantization::codec::e4m3_encode_u8(q);
                        p.canonical_codes[idx] = code;
                        p.dequant[idx] =
                            shelf::quantization::codec::e4m3_decode_f32(code) * scale;
                    }
                }
            }
        }
    }
    return p;
}

struct NativePlane {
    std::vector<std::uint8_t> codes;
    std::vector<float> scales;
    std::uint64_t codes_per_expert = 0;
    std::uint64_t scale_per_expert = 0;
    std::uint32_t codes_row_stride = 0;
    std::uint32_t scale_row_stride = 0;
};

NativePlane native_plane(const HostPlane& p) {
    NativePlane out;
    const std::uint32_t sn = p.n / 128u;
    const std::uint32_t sk = p.k / 128u;
    for (std::uint32_t e = 0; e < p.experts; ++e) {
        shelf::quantization::fp8::Fp8BlockCanonicalView cv;
        cv.batch = 1;
        cv.n = p.n;
        cv.padded_k = p.k;
        cv.codes = p.canonical_codes.data() + static_cast<std::size_t>(e) * p.n * p.k;
        cv.codes_bytes = static_cast<std::uint64_t>(p.n) * p.k;
        cv.scales = p.canonical_scales.data() + static_cast<std::size_t>(e) * sn * sk;
        cv.scales_bytes = static_cast<std::uint64_t>(sn) * sk * sizeof(float);
        cv.scale_n = sn;
        cv.scale_k = sk;
        cv.scale_block_k = 128;
        shelf::quantization::fp8::Fp8NativeHost native;
        check(shelf::quantization::fp8::preshuffle_fp8_native(cv, native),
              "preshuffle expert");
        if (e == 0) {
            out.codes_per_expert = native.codes_bytes;
            out.scale_per_expert = native.scale_count * sizeof(float);
            out.codes_row_stride = static_cast<std::uint32_t>(native.codes_row_stride_bytes);
            out.scale_row_stride = static_cast<std::uint32_t>(sk * sizeof(float));
            out.codes.resize(static_cast<std::size_t>(native.codes_bytes) * p.experts);
            out.scales.resize(static_cast<std::size_t>(native.scale_count) * p.experts);
        }
        std::memcpy(out.codes.data() + static_cast<std::size_t>(e) * out.codes_per_expert,
                    native.codes.get(), native.codes_bytes);
        std::memcpy(out.scales.data() +
                        static_cast<std::size_t>(e) * (out.scale_per_expert / sizeof(float)),
                    native.scales.get(), native.scale_count * sizeof(float));
    }
    return out;
}

}  // namespace

int main() {
    check(hipSetDevice(0) == hipSuccess, "select device");
    hipStream_t stream = nullptr;
    check(hipStreamCreate(&stream) == hipSuccess, "stream");
    auto arena_result = shelf::gpu::GpuArena::create(0, 512ull * 1024ull * 1024ull);
    check(arena_result.ok(), "arena");
    if (!arena_result.ok()) return 1;
    auto& arena = arena_result.value();

    std::mt19937 rng(12345);
    constexpr std::uint32_t kExperts = 3;
    constexpr std::uint32_t kGroups = 3;
    constexpr std::uint32_t kRows = kGroups * 16u;

    struct Shape {
        std::uint32_t n;
        std::uint32_t k;
    };
    for (const Shape shape : {Shape{256u, 512u}, Shape{512u, 256u}}) {
        HostPlane plane = make_plane(kExperts, shape.n, shape.k, rng);
        NativePlane native = native_plane(plane);

        auto* d_codes = static_cast<std::uint8_t*>(
            arena.allocate_aligned(native.codes.size(), 256).value().data());
        auto* d_scales = static_cast<float*>(
            arena.allocate_aligned(native.scales.size() * sizeof(float), 256).value().data());
        check(hipMemcpyAsync(d_codes, native.codes.data(), native.codes.size(),
                             hipMemcpyHostToDevice, stream) == hipSuccess, "codes upload");
        check(hipMemcpyAsync(d_scales, native.scales.data(),
                             native.scales.size() * sizeof(float), hipMemcpyHostToDevice,
                             stream) == hipSuccess, "scales upload");

        std::vector<shelf::bf16_t> input(kRows * shape.k);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        for (auto& v : input) v = shelf::bf16_t{shelf::f32_to_bf16_rne(dist(rng))};
        auto* d_input = static_cast<shelf::bf16_t*>(
            arena.allocate_aligned(input.size() * sizeof(shelf::bf16_t), 256).value().data());
        check(hipMemcpyAsync(d_input, input.data(), input.size() * sizeof(shelf::bf16_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess, "input upload");

        const auto layout = shelf::runtime::Int8ActivationWorkspaceLayout::make(shape.k, kRows);
        auto* workspace = static_cast<std::uint8_t*>(
            arena.allocate_aligned(layout.total_bytes, 256).value().data());
        check(shelf::kernel::launch_activation_quantize_fp8_finegrained(
                  d_input, workspace + layout.codes_offset,
                  reinterpret_cast<float*>(workspace + layout.scales_offset), kRows, shape.k,
                  shape.k, shape.k, layout.code_row_stride_bytes,
                  layout.scale_row_stride_bytes, stream, nullptr) == hipSuccess,
              "activation quantize");

        auto* d_out = static_cast<shelf::bf16_t*>(
            arena.allocate_aligned(static_cast<std::size_t>(kRows) * shape.n *
                                       sizeof(shelf::bf16_t),
                                   256).value().data());
        const std::vector<std::uint32_t> experts = {0u, 1u, 2u};
        const std::vector<std::uint32_t> rows = {16u, 16u, 16u};
        const std::vector<std::uint32_t> base = {0u, 1u, 2u};
        const std::uint32_t group_count = kGroups;
        auto* d_experts = static_cast<std::uint32_t*>(
            arena.allocate_aligned(experts.size() * 4u, 256).value().data());
        auto* d_rows = static_cast<std::uint32_t*>(
            arena.allocate_aligned(rows.size() * 4u, 256).value().data());
        auto* d_base = static_cast<std::uint32_t*>(
            arena.allocate_aligned(base.size() * 4u, 256).value().data());
        auto* d_count = static_cast<std::uint32_t*>(
            arena.allocate_aligned(4u, 256).value().data());
        check(hipMemcpyAsync(d_experts, experts.data(), experts.size() * 4u,
                             hipMemcpyHostToDevice, stream) == hipSuccess, "experts upload");
        check(hipMemcpyAsync(d_rows, rows.data(), rows.size() * 4u, hipMemcpyHostToDevice,
                             stream) == hipSuccess, "rows upload");
        check(hipMemcpyAsync(d_base, base.data(), base.size() * 4u, hipMemcpyHostToDevice,
                             stream) == hipSuccess, "base upload");
        check(hipMemcpyAsync(d_count, &group_count, 4u, hipMemcpyHostToDevice, stream) ==
                  hipSuccess, "count upload");

        const hipError_t launched = shelf::kernel::launch_gemm_fp8_finegrained_w8a8_grouped(
            d_codes, d_scales, workspace + layout.codes_offset,
            reinterpret_cast<const float*>(workspace + layout.scales_offset), d_out,
            shelf::kernel::Fp8FinegrainedGemmOutputDType::BF16, shape.n, shape.k,
            native.codes_per_expert, native.scale_per_expert, native.scale_row_stride,
            layout.code_row_stride_bytes, layout.scale_row_stride_bytes, shape.n, d_experts,
            d_rows, d_base, d_count, kGroups, stream);
        check(launched == hipSuccess, "grouped launch");
        check(hipStreamSynchronize(stream) == hipSuccess, "sync");

        std::vector<shelf::bf16_t> out(kRows * shape.n);
        check(hipMemcpy(out.data(), d_out, out.size() * sizeof(shelf::bf16_t),
                        hipMemcpyDeviceToHost) == hipSuccess, "output readback");

        // Cross-check the grouped indexing against the dense 16-row kernel on the first
        // group. If the dense path matches the reference, a grouped mismatch is in the
        // group table / offset adaptation rather than in the fragment layout.
        auto* d_dense = static_cast<shelf::bf16_t*>(
            arena.allocate_aligned(static_cast<std::size_t>(kRows) * shape.n *
                                       sizeof(shelf::bf16_t),
                                   256).value().data());
        const hipError_t dense_launched =
            shelf::kernel::launch_gemm_fp8_finegrained_w8a8_wmma(
                shelf::kernel::Fp8FinegrainedGemmConfig{},
                d_codes + static_cast<std::size_t>(experts[0]) * native.codes_per_expert,
                d_scales + static_cast<std::size_t>(experts[0]) *
                               (native.scale_per_expert / sizeof(float)),
                reinterpret_cast<const int8_t*>(workspace + layout.codes_offset),
                reinterpret_cast<const float*>(workspace + layout.scales_offset), d_dense,
                shelf::kernel::Fp8FinegrainedGemmOutputDType::BF16, kRows, shape.n, shape.k,
                native.scale_row_stride, layout.code_row_stride_bytes,
                layout.scale_row_stride_bytes, shape.n, stream);
        check(dense_launched == hipSuccess, "dense cross-check launch");
        std::vector<shelf::bf16_t> dense(kRows * shape.n);
        check(hipMemcpy(dense.data(), d_dense, dense.size() * sizeof(shelf::bf16_t),
                        hipMemcpyDeviceToHost) == hipSuccess, "dense readback");

        // CPU reference built from the activation plane the producer actually wrote.
        // Decoding the fragment layout removes encoder-tie and layout ambiguity from the
        // comparison, so a mismatch is a GEMM/scale error, not a reference-model error.
        std::vector<std::uint8_t> ws_host(layout.total_bytes);
        check(hipMemcpy(ws_host.data(), workspace, layout.total_bytes,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "activation plane readback");
        const std::uint8_t* gcodes = ws_host.data() + layout.codes_offset;
        const float* gscales =
            reinterpret_cast<const float*>(ws_host.data() + layout.scales_offset);
        double max_rel = 0.0;
        double max_abs = 0.0;
        double max_dense_rel = 0.0;
        double worst = -1.0;
        std::uint32_t worst_group = 0, worst_row = 0, worst_col = 0;
        std::vector<float> aq(kRows * shape.k);
        for (std::uint32_t r = 0; r < kRows; ++r) {
            for (std::uint32_t kk = 0; kk < shape.k; ++kk) {
                const std::uint32_t tile = r / 16u;
                const std::uint32_t mt = r & 15u;
                const std::uint32_t block = kk / 64u;
                const std::uint32_t within = kk & 63u;
                const std::size_t off =
                    static_cast<std::size_t>(tile) * layout.code_row_stride_bytes * 16u +
                    static_cast<std::size_t>(block) *
                        shelf::quantization::fp8::kFragBlockBytes +
                    shelf::quantization::fp8::fp8_frag_offset(mt, within);
                const std::uint8_t code = gcodes[off];
                const float scale =
                    gscales[static_cast<std::size_t>(r) *
                                (layout.scale_row_stride_bytes / sizeof(float)) +
                            kk / 128u];
                aq[r * shape.k + kk] =
                    shelf::quantization::codec::e4m3_decode_f32(code) * scale;
            }
        }
        for (std::uint32_t gi = 0; gi < kGroups; ++gi) {
            for (std::uint32_t inside = 0; inside < rows[gi]; ++inside) {
                const std::uint32_t r = base[gi] * 16u + inside;
                for (std::uint32_t o = 0; o < shape.n; ++o) {
                    double ref = 0.0;
                    for (std::uint32_t kk = 0; kk < shape.k; ++kk) {
                        const std::size_t widx =
                            (static_cast<std::size_t>(experts[gi]) * shape.n + o) * shape.k + kk;
                        ref += static_cast<double>(plane.dequant[widx]) *
                               static_cast<double>(aq[r * shape.k + kk]);
                    }
                    const double got = static_cast<double>(bf16_value(
                        out[r * shape.n + o]));
                    const double abs_err = std::fabs(got - ref);
                    const double rel = abs_err / (std::fabs(ref) + 1e-6);
                    max_abs = std::max(max_abs, abs_err);
                    if (std::fabs(ref) > 0.1 && rel > worst) {
                        worst = rel;
                        worst_group = gi;
                        worst_row = r;
                        worst_col = o;
                    }
                    max_rel = std::max(max_rel, rel);

                }
            }
        }
        std::fprintf(stderr, "shape n=%u k=%u grouped max_abs=%g max_rel=%g\n",
                     shape.n, shape.k, max_abs, max_rel);
        for (std::uint32_t gi = 0; gi < kGroups; ++gi) {
            const hipError_t err = shelf::kernel::launch_gemm_fp8_finegrained_w8a8_wmma(
                shelf::kernel::Fp8FinegrainedGemmConfig{},
                d_codes + static_cast<std::size_t>(experts[gi]) * native.codes_per_expert,
                d_scales + static_cast<std::size_t>(experts[gi]) *
                               (native.scale_per_expert / sizeof(float)),
                reinterpret_cast<const int8_t*>(workspace + layout.codes_offset +
                                                static_cast<std::size_t>(gi) * 16u *
                                                    layout.code_row_stride_bytes),
                reinterpret_cast<const float*>(workspace + layout.scales_offset +
                                               static_cast<std::size_t>(gi) * 16u *
                                                   layout.scale_row_stride_bytes),
                d_dense,
                shelf::kernel::Fp8FinegrainedGemmOutputDType::BF16, 16u, shape.n, shape.k,
                native.scale_row_stride, layout.code_row_stride_bytes,
                layout.scale_row_stride_bytes, shape.n, stream);
            check(err == hipSuccess, "dense per-group launch");
            check(hipMemcpy(dense.data(), d_dense, 16u * shape.n * sizeof(shelf::bf16_t),
                            hipMemcpyDeviceToHost) == hipSuccess, "dense per-group readback");
            double group_dense_rel = 0.0;
            double group_dense_abs = 0.0;
            bool group_bitwise = true;
            for (std::uint32_t inside = 0; inside < 16u; ++inside) {
                const std::uint32_t r = gi * 16u + inside;
                for (std::uint32_t o = 0; o < shape.n; ++o) {
                    if (dense[inside * shape.n + o].data !=
                        out[r * shape.n + o].data)
                        group_bitwise = false;
                    double ref = 0.0;
                    for (std::uint32_t kk = 0; kk < shape.k; ++kk) {
                        const std::size_t widx =
                            (static_cast<std::size_t>(experts[gi]) * shape.n + o) * shape.k + kk;
                        ref += static_cast<double>(plane.dequant[widx]) *
                               static_cast<double>(aq[r * shape.k + kk]);
                    }
                    const double dgot = static_cast<double>(bf16_value(dense[inside * shape.n + o]));
                    group_dense_abs = std::max(group_dense_abs, std::fabs(dgot - ref));
                    if (std::fabs(ref) > 0.1)
                        group_dense_rel = std::max(group_dense_rel,
                                                   std::fabs(dgot - ref) / std::fabs(ref));
                }
            }
            std::fprintf(stderr, "  dense group=%u max_abs=%g max_rel=|ref|>0.1:%g bitwise=%d\n",
                         gi, group_dense_abs, group_dense_rel, group_bitwise ? 1 : 0);
            check(group_bitwise, "grouped output is bitwise identical to the dense path");
            check(group_dense_abs < 2.0e-2, "dense FP8 group matches the CPU reference");
            if (gi == 0u) max_dense_rel = group_dense_rel;
        }
        {
            double ref = 0.0;
            for (std::uint32_t kk = 0; kk < shape.k; ++kk) {
                const std::size_t widx =
                    (static_cast<std::size_t>(experts[worst_group]) * shape.n + worst_col) *
                        shape.k + kk;
                ref += static_cast<double>(plane.dequant[widx]) *
                       static_cast<double>(aq[worst_row * shape.k + kk]);
            }
            std::fprintf(stderr,
                         "  worst group=%u row=%u col=%u rel=%g ref=%g got=%g\n",
                         worst_group, worst_row, worst_col, worst, ref,
                         static_cast<double>(bf16_value(out[worst_row * shape.n + worst_col])));
        }
        for (std::uint32_t o = 0; o < 4u && o < shape.n; ++o) {
            double ref = 0.0;
            for (std::uint32_t kk = 0; kk < shape.k; ++kk) {
                const std::size_t widx =
                    (static_cast<std::size_t>(experts[0]) * shape.n + o) * shape.k + kk;
                ref += static_cast<double>(plane.dequant[widx]) *
                       static_cast<double>(aq[kk]);
            }
            std::fprintf(stderr, "  o=%u ref=%g dense=%g grouped=%g\n", o, ref,
                         static_cast<double>(bf16_value(dense[o])),
                         static_cast<double>(bf16_value(out[o])));
        }

        check(max_abs < 2.0e-2 && max_rel < 2.0e-2,
              "grouped FP8 output matches the CPU reference");
    }
    check(hipStreamDestroy(stream) == hipSuccess, "stream destroy");
    std::fprintf(stderr, failures == 0 ? "PASS\n" : "FAIL\n");
    return failures == 0 ? 0 : 1;
}
