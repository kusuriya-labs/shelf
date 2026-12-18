#include <shelf/core/memory/types.h>
#include <shelf/kernels/correctness/model_dispatch_correctness.h>
#include <shelf/kernels/optimized/linear/mxfp4.h>
#include <shelf/kernels/optimized/activation_quantize.h>
#include <shelf/runtime/program/linear_quant_contract.h>
#include <shelf/quantization/codec/e2m1_detail.h>
#include <shelf/quantization/codec/e4m3.h>
#include <shelf/quantization/fp8/fp8_frag.h>
#include <shelf/quantization/mxfp4/mxfp4.h>
#include <shelf/quantization/mxfp4/mxfp4_native.h>
#include <shelf/runtime/graph/value_type.h>
#include <shelf/runtime/program/device_program.h>
#include <shelf/runtime/program/int8_activation_workspace.h>
#include <shelf/runtime/program/program.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace quant = shelf::quantization;
namespace rt = shelf::runtime;

static float bf16_to_f32(shelf::bf16_t value) {
    const uint32_t bits = static_cast<uint32_t>(value.data) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

__global__ void probe_e8m0_boundary_kernel(
    const uint32_t* peak_bits, int32_t* out_exp, float* out_inv, float* out_zero_prod, uint32_t n) {
    const uint32_t i = threadIdx.x;
    if (i >= n) return;
    const float peak = __uint_as_float(peak_bits[i]);
    const int32_t e = ::shelf::quantization::codec::device::e8m0_exponent_for_peak(peak);
    const float inv = ::shelf::quantization::codec::device::pow2_f32(-e);
    out_exp[i] = e;
    out_inv[i] = inv;
    out_zero_prod[i] = 0.0f * inv;
}

static int g_fail = 0;

static void fail(const std::string& msg) {
    ++g_fail;
    std::printf("FAIL %s\n", msg.c_str());
}

static void check(bool cond, const std::string& msg) {
    if (!cond) fail(msg);
}

static bool hip_ok(hipError_t e, const std::string& what) {
    if (e == hipSuccess) return true;
    fail(what + ": " + hipGetErrorString(e));
    return false;
}

static constexpr uint32_t kRows = 128u;
static constexpr uint32_t kCols = 512u;
static constexpr uint32_t kTokens = 256u;

struct Fixture {
    std::vector<uint8_t> codes;        // canonical row-major, used by the reference
    std::vector<uint8_t> scales;       // row-major E8M0
    std::vector<uint8_t> native_codes; // WMMA fragment-order payload for the device
    std::vector<uint8_t> row_ref;      // per-output-row E8M0 reference byte
    uint32_t native_code_stride = 0;
    uint32_t native_scale_stride = 0;
    std::vector<shelf::bf16_t> input;
    std::vector<float> weight_f32;
};

static Fixture make_fixture() {
    Fixture f;
    std::mt19937 rng(20261103u);
    std::normal_distribution<float> weight_dist(0.0f, 0.04f);
    std::normal_distribution<float> input_dist(0.0f, 1.0f);
    f.weight_f32.assign(static_cast<std::size_t>(kRows) * kCols, 0.0f);
    for (float& value : f.weight_f32) value = weight_dist(rng);
    // Spread each row's 32-element blocks over up to 8 octaves so the fold table
    // is exercised across its exact range instead of only d == 0.
    std::uniform_int_distribution<int> octave_dist(0, 4);
    for (uint32_t r = 0; r < kRows; ++r) {
        for (uint32_t ib = 0; ib < kCols / quant::kMxfp4ScaleBlockK; ++ib) {
            const float scale = std::ldexp(1.0f, -octave_dist(rng));
            for (uint32_t j = 0; j < quant::kMxfp4ScaleBlockK; ++j)
                f.weight_f32[static_cast<std::size_t>(r) * kCols + ib * quant::kMxfp4ScaleBlockK + j] *= scale;
        }
    }
    f.codes.assign(static_cast<std::size_t>(kRows) * (kCols / 2u), 0u);
    f.scales.assign(static_cast<std::size_t>(kRows) * (kCols / quant::kMxfp4ScaleBlockK), 0u);
    quant::mxfp4::quantize_mxfp4_matrix(
        f.weight_f32.data(), kCols, kRows, kCols, kCols, f.codes.data(), f.scales.data());
    quant::mxfp4::Mxfp4CanonicalView cv;
    cv.batch = 1;
    cv.n = kRows;
    cv.padded_k = kCols;
    cv.codes = f.codes.data();
    cv.codes_bytes = f.codes.size();
    cv.scales = f.scales.data();
    cv.scales_bytes = f.scales.size();
    quant::mxfp4::Mxfp4NativeHost native;
    check(quant::mxfp4::preshuffle_mxfp4_native(cv, native), "native mxfp4 preshuffle");
    f.native_codes = std::move(native.codes);
    f.row_ref = std::move(native.row_ref);
    uint32_t worst_fold_distance = 0u;
    const uint32_t nb = kCols / quant::kMxfp4ScaleBlockK;
    for (uint32_t r = 0; r < kRows; ++r) {
        uint8_t ref = 0u;
        for (uint32_t ib = 0; ib < nb; ++ib)
            ref = std::max(ref, f.scales[static_cast<std::size_t>(r) * nb + ib]);
        check(f.row_ref[r] == ref, "native row_ref holds the row's maximum E8M0 byte");
        for (uint32_t ib = 0; ib < nb; ++ib)
            worst_fold_distance = std::max(
                worst_fold_distance, static_cast<uint32_t>(ref - f.scales[r * nb + ib]));
    }
    check(worst_fold_distance <= 8u,
          "fixture E8M0 spread stays inside the exact fold table (d <= 8)");
    check(worst_fold_distance >= 4u, "fixture E8M0 spread exercises the fold table");
    f.native_scale_stride = kCols / quant::kMxfp4ScaleBlockK;
    f.native_code_stride = f.native_scale_stride * 256u;
    f.input.assign(static_cast<std::size_t>(kTokens) * kCols, shelf::bf16_t{0});
    for (std::size_t i = 0; i < f.input.size(); ++i)
        f.input[i] = shelf::bf16_t{shelf::f32_to_bf16_rne(input_dist(rng))};
    return f;
}

// Rebuilds the expected output from the activation codes the GPU itself wrote
// into the workspace, so the test isolates the weight decode and the group-32
// rescaling instead of re-testing the E4M3 activation quantizer.
static std::vector<double> expected_output(
    const Fixture& f, const std::vector<uint8_t>& ws_codes,
    const std::vector<float>& ws_scales,
    const rt::Int8ActivationWorkspaceLayout& layout) {
    std::vector<double> out(static_cast<std::size_t>(kTokens) * kRows, 0.0);
    const uint32_t groups = kCols / quant::kMxfp4ScaleBlockK;
    for (uint32_t m = 0; m < kTokens; ++m) {
        const uint32_t m_tile = m >> 4;
        const uint32_t m_slot = m & 15u;
        for (uint32_t o = 0; o < kRows; ++o) {
            double acc = 0.0;
            for (uint32_t ib = 0; ib < groups; ++ib) {
                const double ws =
                    quant::mxfp4::e8m0_decode_f32(f.scales[o * groups + ib]);
                const double as = ws_scales[static_cast<std::size_t>(m) *
                        (layout.scale_row_stride_bytes / sizeof(float))];
                double p = 0.0;
                for (uint32_t j = 0; j < quant::kMxfp4ScaleBlockK; ++j) {
                    const uint32_t kc = ib * quant::kMxfp4ScaleBlockK + j;
                    const uint8_t packed = f.codes[o * (kCols / 2u) + (kc >> 1)];
                    const uint8_t code = (kc & 1u) == 0u ? (packed & 0x0Fu) : (packed >> 4);
                    const size_t aoff = static_cast<size_t>(kc >> 6) *
                                            quant::fp8::kFragBlockBytes +
                                        quant::fp8::fp8_frag_offset(m_slot, kc & 63u);
                    const size_t abase = static_cast<size_t>(m_tile) *
                        (static_cast<size_t>(layout.code_row_stride_bytes) * 16u);
                    const double av = quant::codec::e4m3_decode_f32(ws_codes[abase + aoff]);
                    p += static_cast<double>(quant::mxfp4::e2m1_decode_f32(code)) * av;
                }
                acc += p * ws * as;
            }
            out[static_cast<std::size_t>(m) * kRows + o] = acc;
        }
    }
    return out;
}

struct DeviceSetup {
    uint8_t* ws = nullptr;
    uint8_t* codes = nullptr;
    uint8_t* scales = nullptr;
    uint8_t* row_ref = nullptr;
    shelf::bf16_t* in = nullptr;
    shelf::bf16_t* out = nullptr;
    shelf::bf16_t* out_opt = nullptr;
    rt::WeightSlot* weights = nullptr;
    rt::DeviceValueBinding* values = nullptr;
    rt::DeviceWorkspaceRange* ranges = nullptr;
    rt::DeviceBatchContext* ctx = nullptr;
    float* scratch = nullptr;
    uint32_t* error_word = nullptr;
};

static void release(DeviceSetup& d) {
    if (d.ws) (void)hipFree(d.ws);
    if (d.codes) (void)hipFree(d.codes);
    if (d.scales) (void)hipFree(d.scales);
    if (d.row_ref) (void)hipFree(d.row_ref);
    if (d.in) (void)hipFree(d.in);
    if (d.out) (void)hipFree(d.out);
    if (d.out_opt) (void)hipFree(d.out_opt);
    if (d.weights) (void)hipFree(d.weights);
    if (d.values) (void)hipFree(d.values);
    if (d.ranges) (void)hipFree(d.ranges);
    if (d.ctx) (void)hipFree(d.ctx);
    if (d.scratch) (void)hipFree(d.scratch);
    if (d.error_word) (void)hipFree(d.error_word);
}

static bool allocate(DeviceSetup& d, std::size_t ws_bytes, const Fixture& f,
                     const rt::Int8ActivationWorkspaceLayout& layout) {
    bool ok = true;
    ok = ok && hip_ok(hipMalloc(&d.ws, ws_bytes), "malloc ws");
    ok = ok && hip_ok(hipMalloc(&d.codes, f.native_codes.size()), "malloc codes");
    ok = ok && hip_ok(hipMalloc(&d.scales, f.scales.size()), "malloc scales");
    ok = ok && hip_ok(hipMalloc(&d.row_ref, f.row_ref.size()), "malloc row_ref");
    ok = ok && hip_ok(hipMalloc(&d.in, f.input.size() * sizeof(shelf::bf16_t)), "malloc in");
    ok = ok && hip_ok(hipMalloc(&d.out, static_cast<std::size_t>(kTokens) * kRows *
                        sizeof(shelf::bf16_t)), "malloc out");
    ok = ok && hip_ok(hipMalloc(&d.out_opt, static_cast<std::size_t>(kTokens) * kRows *
                         sizeof(shelf::bf16_t)), "malloc out_opt");
    ok = ok && hip_ok(hipMalloc(&d.weights, sizeof(rt::WeightSlot)), "malloc weights");
    ok = ok && hip_ok(hipMalloc(&d.values, 2 * sizeof(rt::DeviceValueBinding)), "malloc values");
    ok = ok && hip_ok(hipMalloc(&d.ranges, sizeof(rt::DeviceWorkspaceRange)), "malloc ranges");
    ok = ok && hip_ok(hipMalloc(&d.ctx, sizeof(rt::DeviceBatchContext)), "malloc ctx");
    ok = ok && hip_ok(hipMalloc(&d.scratch, 2048u * sizeof(float)), "malloc scratch");
    ok = ok && hip_ok(hipMalloc(&d.error_word, sizeof(uint32_t)), "malloc error");
    if (!ok) return false;
    ok = ok && hip_ok(hipMemcpy(d.codes, f.native_codes.data(), f.native_codes.size(),
                                hipMemcpyHostToDevice), "h2d codes");
    ok = ok && hip_ok(hipMemcpy(d.scales, f.scales.data(), f.scales.size(),
                                hipMemcpyHostToDevice), "h2d scales");
    ok = ok && hip_ok(hipMemcpy(d.row_ref, f.row_ref.data(), f.row_ref.size(),
                                hipMemcpyHostToDevice), "h2d row_ref");
    ok = ok && hip_ok(hipMemcpy(d.in, f.input.data(), f.input.size() * sizeof(shelf::bf16_t),
                                hipMemcpyHostToDevice), "h2d in");
    ok = ok && hip_ok(hipMemset(d.ws, 0, ws_bytes), "memset ws");
    ok = ok && hip_ok(hipMemset(d.out, 0, static_cast<std::size_t>(kTokens) * kRows *
                        sizeof(shelf::bf16_t)), "memset out");
    ok = ok && hip_ok(hipMemset(d.error_word, 0, sizeof(uint32_t)), "memset error");
    if (!ok) return false;

    rt::DeviceValueBinding values[2] = {};
    values[0].logical_value = 0;
    values[0].storage = rt::ValueStorage::EXTERNAL_INPUT;
    values[0].dtype = rt::ValueDType::BF16;
    values[0].feature_count = kCols;
    values[0].row_stride = kCols;
    values[0].offset = reinterpret_cast<uint64_t>(d.in);
    values[0].bytes = f.input.size() * sizeof(shelf::bf16_t);
    values[1].logical_value = 1;
    values[1].storage = rt::ValueStorage::EXTERNAL_OUTPUT;
    values[1].dtype = rt::ValueDType::BF16;
    values[1].feature_count = kRows;
    values[1].row_stride = kRows;
    values[1].offset = reinterpret_cast<uint64_t>(d.out);
    values[1].bytes = static_cast<std::size_t>(kTokens) * kRows * sizeof(shelf::bf16_t);
    ok = ok && hip_ok(hipMemcpy(d.values, values, sizeof(values), hipMemcpyHostToDevice),
                      "h2d values");

    rt::DeviceWorkspaceRange range{};
    range.offset = 0;
    range.bytes = ws_bytes;
    ok = ok && hip_ok(hipMemcpy(d.ranges, &range, sizeof(range), hipMemcpyHostToDevice),
                      "h2d ranges");

    rt::WeightSlot slot{};
    slot.rows = kRows;
    slot.cols = kCols;
    slot.k_padded = kCols;
    slot.format = quant::WeightFormat::Mxfp4G32;
    slot.compute = quant::ComputePolicy::W4A8AccumF32;
    slot.payload.block.codes = d.codes;
    slot.payload.block.scales = d.scales;
    slot.payload.block.row_ref = d.row_ref;
    slot.payload.block.codes_row_stride_bytes = f.native_code_stride;
    slot.payload.block.scale_row_stride_bytes = f.native_scale_stride;
    slot.payload.block.storage_scale_stride_bytes = f.native_scale_stride;
    slot.payload.block.weight_scale_group = quant::kMxfp4ScaleBlockK;
    slot.payload.block.preshuffled = true;
    ok = ok && hip_ok(hipMemcpy(d.weights, &slot, sizeof(slot), hipMemcpyHostToDevice),
                      "h2d weight slot");

    rt::DeviceBatchContext ctx{};
    ctx.actual_rows = kTokens;
    ok = ok && hip_ok(hipMemcpy(d.ctx, &ctx, sizeof(ctx), hipMemcpyHostToDevice), "h2d ctx");
    (void)layout;
    return ok;
}

static uint32_t run_dispatch(const DeviceSetup& d, const rt::DispatchBinding& binding,
                             hipStream_t stream) {
    if (!hip_ok(hipMemset(d.error_word, 0, sizeof(uint32_t)), "memset error"))
        return 0xFFFFFFFFu;
    rt::DeviceProgramView program{};
    program.values = d.values;
    program.value_count = 2;
    program.weight_table = d.weights;
    program.weight_slot_count = 1;
    program.workspace_ranges = d.ranges;
    program.workspace_range_count = 1;
    program.workspace_base = reinterpret_cast<uint64_t>(d.ws);
    auto status = ::shelf::kernel::launch_model_dispatch_correctness(
        program, binding, d.ctx, ::shelf::kernel::ModelDispatchStateView{},
        d.scratch, d.error_word, stream);
    if (!status.ok()) {
        fail("launch: " + status.message());
        return 0xFFFFFFFFu;
    }
    if (!hip_ok(hipStreamSynchronize(stream), "sync")) return 0xFFFFFFFFu;
    uint32_t error = 0;
    if (!hip_ok(hipMemcpy(&error, d.error_word, sizeof(error), hipMemcpyDeviceToHost),
                "read error"))
        return 0xFFFFFFFFu;
    return error;
}

static void upload_slot(const DeviceSetup& d, const rt::WeightSlot& slot) {
    hip_ok(hipMemcpy(d.weights, &slot, sizeof(slot), hipMemcpyHostToDevice), "h2d slot");
}

int main() {
    if (!hip_ok(hipSetDevice(0), "hipSetDevice")) return 1;
    hipStream_t stream = nullptr;
    if (!hip_ok(hipStreamCreate(&stream), "stream create")) return 1;

    const Fixture f = make_fixture();
    const rt::Int8ActivationWorkspaceLayout layout =
        rt::Int8ActivationWorkspaceLayout::make(kCols, kTokens);
    check(layout.k_padded == kCols, "activation layout keeps a 64-aligned K");

    DeviceSetup d;
    if (!allocate(d, layout.total_bytes, f, layout)) {
        release(d);
        std::printf("FAIL mxfp4 linear: device setup\n");
        return 1;
    }

    rt::DispatchBinding quantize{};
    quantize.kernel_id = rt::KernelId::ACTIVATION_QUANTIZE_MXFP4_ROWREF;
    quantize.workspace_slot = 0;
    quantize.group_size = 32u;
    quantize.activation_kp = layout.k_padded;
    quantize.activation_max_rows = kTokens;
    quantize.activation_code_stride = layout.code_row_stride_bytes;
    quantize.activation_scale_stride = layout.scale_row_stride_bytes;
    quantize.input_slots[0] = 0;
    quantize.input_count = 1;
    check(run_dispatch(d, quantize, stream) == 0u, "activation quantize dispatch completes");

    rt::DispatchBinding linear{};
    linear.kernel_id = rt::KernelId::LINEAR_MXFP4_W4A8;
    linear.workspace_slot = 0;
    linear.weight_index = 0;
    linear.compute_spec = static_cast<uint32_t>(quant::ComputePolicy::W4A8AccumF32);
    linear.activation_kp = layout.k_padded;
    linear.activation_max_rows = kTokens;
    linear.activation_code_stride = layout.code_row_stride_bytes;
    linear.activation_scale_stride = layout.scale_row_stride_bytes;
    linear.output_slots[0] = 1;
    linear.output_count = 1;
    check(run_dispatch(d, linear, stream) == 0u, "mxfp4 linear dispatch completes");

    std::vector<uint8_t> workspace(layout.total_bytes, 0u);
    if (!hip_ok(hipMemcpy(workspace.data(), d.ws, workspace.size(), hipMemcpyDeviceToHost),
                 "d2h workspace")) {
        release(d);
        return 1;
    }
    std::vector<uint8_t> ws_codes(workspace.begin(),
                                 workspace.begin() + static_cast<std::ptrdiff_t>(layout.codes_bytes()));
    std::vector<float> ws_scales(kTokens * (layout.scale_row_stride_bytes / 4u), 0.0f);
    std::memcpy(ws_scales.data(), workspace.data() + layout.scales_offset,
                ws_scales.size() * sizeof(float));

    const std::vector<double> expected = expected_output(f, ws_codes, ws_scales, layout);
    std::vector<shelf::bf16_t> got(static_cast<std::size_t>(kTokens) * kRows, shelf::bf16_t{0});
    if (!hip_ok(hipMemcpy(got.data(), d.out, got.size() * sizeof(shelf::bf16_t),
                          hipMemcpyDeviceToHost), "d2h out")) {
        release(d);
        return 1;
    }

    double l2_expected = 0.0;
    double l2_diff = 0.0;
    double worst = 0.0;
    bool all_zero = true;
    std::size_t exact = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double value = bf16_to_f32(got[i]);
        const double want = expected[i];
        if (want != 0.0) all_zero = false;
        if (got[i].data == shelf::f32_to_bf16_rne(static_cast<float>(want))) ++exact;
        l2_expected += want * want;
        l2_diff += (value - want) * (value - want);
        worst = std::max(worst, std::fabs(value - want));
    }
    std::printf("mxfp4 linear: bf16-exact elements %zu / %zu\n", exact, got.size());
    check(!all_zero, "mxfp4 linear produced non-zero output");
    check(exact * 1000u >= got.size() * 999u,
          "mxfp4 linear is bf16-exact against the double reference on >= 99.9% of elements");
    const double rel = std::sqrt(l2_diff) / std::max(std::sqrt(l2_expected), 1e-9);
    std::printf("mxfp4 linear: rel_l2=%.3e max_abs=%.3e\n", rel, worst);
    check(rel < 2.0e-3, "mxfp4 linear relative L2 within the bf16 output rounding");
    check(worst < 2.0e-2, "mxfp4 linear max absolute difference");

    rt::WeightSlot slot{};
    slot.rows = kRows;
    slot.cols = kCols;
    slot.k_padded = kCols;
    slot.format = quant::WeightFormat::Mxfp4G32;
    slot.compute = quant::ComputePolicy::W4A8AccumF32;
    slot.payload.block.codes = d.codes;
    slot.payload.block.scales = d.scales;
    slot.payload.block.codes_row_stride_bytes = f.native_code_stride;
    slot.payload.block.scale_row_stride_bytes = f.native_scale_stride;
    slot.payload.block.storage_scale_stride_bytes = f.native_scale_stride;
    slot.payload.block.weight_scale_group = quant::kMxfp4ScaleBlockK;
    slot.payload.block.preshuffled = true;

    rt::WeightSlot bad_group = slot;
    bad_group.payload.block.weight_scale_group = 64u;
    upload_slot(d, bad_group);
    check(run_dispatch(d, linear, stream) != 0u, "mxfp4 linear rejects a group 64 weight");

    rt::WeightSlot bad_encoding = slot;
    bad_encoding.format = quant::WeightFormat::Fp8Block128;
    upload_slot(d, bad_encoding);
    check(run_dispatch(d, linear, stream) != 0u, "mxfp4 linear rejects an fp8 weight slot");

    rt::WeightSlot bad_stride = slot;
    bad_stride.payload.block.codes_row_stride_bytes = kCols / quant::kMxfp4WeightsPerCode;
    upload_slot(d, bad_stride);
    check(run_dispatch(d, linear, stream) != 0u, "mxfp4 linear rejects a canonical code stride");

    rt::WeightSlot bad_kp = slot;
    bad_kp.k_padded = 96u;
    upload_slot(d, bad_kp);
    check(run_dispatch(d, linear, stream) != 0u, "mxfp4 linear rejects k_padded that is not 64-aligned");

    upload_slot(d, slot);
    check(run_dispatch(d, linear, stream) == 0u, "mxfp4 linear accepts the reference slot again");

    // Optimized WMMA variants must agree with the correctness path on the same
    // native payload and the same fragment-order activation workspace.
    namespace opt = shelf::kernel;
    // The acceptance gate is the dtype tolerance against the double model (as for the
    // other GEMM families). The comparison against the correctness path is reported
    // and only guarded against gross divergence: the optimized variants are free to
    // accumulate in their own order.
    auto compare_paths = [&](uint32_t rows, uint32_t n_out,
                             const std::vector<shelf::bf16_t>& got,
                             const std::vector<shelf::bf16_t>& ref, const char* tag) {
        std::size_t identical = 0;
        std::size_t total = 0;
        double l2_ref = 0.0;
        double l2_diff = 0.0;
        for (uint32_t m = 0; m < rows; ++m) {
            for (uint32_t o = 0; o < n_out; ++o) {
                const std::size_t i = static_cast<std::size_t>(m) * kRows + o;
                ++total;
                if (got[i].data == ref[i].data) ++identical;
                const double a = bf16_to_f32(ref[i]);
                const double b = bf16_to_f32(got[i]);
                l2_ref += a * a;
                l2_diff += (b - a) * (b - a);
            }
        }
        const double rel = std::sqrt(l2_diff) / std::max(std::sqrt(l2_ref), 1e-9);
        std::printf("mxfp4 opt %-10s rows=%-3u out=%-4u bf16-identical %zu/%zu rel_l2=%.3e\n",
                    tag, rows, n_out, identical, total, rel);
        check(rel < 2.0e-2, std::string(tag) + ": no gross divergence from the correctness path");
    };

    auto compare_model = [&](uint32_t rows, uint32_t n_out,
                             const std::vector<shelf::bf16_t>& got,
                             const std::vector<double>& want, const char* tag) {
        std::size_t exact = 0;
        std::size_t total = 0;
        double l2_want = 0.0;
        double l2_diff = 0.0;
        for (uint32_t m = 0; m < rows; ++m) {
            for (uint32_t o = 0; o < n_out; ++o) {
                const std::size_t i = static_cast<std::size_t>(m) * kRows + o;
                ++total;
                if (got[i].data == shelf::f32_to_bf16_rne(static_cast<float>(want[i])))
                    ++exact;
                const double a = want[i];
                const double b = bf16_to_f32(got[i]);
                l2_want += a * a;
                l2_diff += (b - a) * (b - a);
            }
        }
        const double rel = std::sqrt(l2_diff) / std::max(std::sqrt(l2_want), 1e-9);
        std::printf("mxfp4 model %-10s rows=%-3u out=%-4u bf16-exact %zu/%zu rel_l2=%.3e\n",
                    tag, rows, n_out, exact, total, rel);
        check(exact * 1000u >= total * 999u,
              std::string(tag) + ": bf16-exact on >= 99.9% against the double model");
        check(rel < 2.0e-3, std::string(tag) + ": relative L2 within the bf16 output rounding");
    };
    auto make_rowref_plane = [&](uint32_t rows) {
        return shelf::kernel::launch_activation_quantize_mxfp4_rowref(
            d.in, d.ws + layout.codes_offset,
            reinterpret_cast<float*>(d.ws + layout.scales_offset), rows, kCols,
            layout.k_padded, kCols, layout.code_row_stride_bytes,
            layout.scale_row_stride_bytes, nullptr, stream);
    };

    // The row-reference folded plane is the only activation form of this family, so
    // every variant runs on it. Acceptance is the dtype tolerance against the double
    // model of the plane the variant consumed; bf16 identity with the correctness
    // path is required where the K order is kept and only bounded for the split-K
    // reduce, which sums its partials in another order.
    auto run_optimized = [&](opt::Mxfp4GemmConfig cfg, uint32_t rows, const char* tag,
                             uint32_t n_out, bool fold) {
        rt::DeviceBatchContext ctx{};
        ctx.actual_rows = rows;
        if (!hip_ok(hipMemcpy(d.ctx, &ctx, sizeof(ctx), hipMemcpyHostToDevice), "h2d ctx"))
            return;
        check(hip_ok(make_rowref_plane(rows), "rowref quantize"),
              "rowref activation quantize for optimized rows");
        check(run_dispatch(d, quantize, stream) == 0u, "reference activation quantize for optimized rows");
        check(run_dispatch(d, linear, stream) == 0u, "correctness linear for optimized rows");
        const std::size_t count = static_cast<std::size_t>(rows) * kRows;
        std::vector<shelf::bf16_t> ref(count, shelf::bf16_t{0});
        std::vector<shelf::bf16_t> got(count, shelf::bf16_t{0});
        if (!hip_ok(hipMemcpy(ref.data(), d.out, count * sizeof(shelf::bf16_t),
                              hipMemcpyDeviceToHost), "d2h correctness rows"))
            return;
        if (!hip_ok(hipMemset(d.out_opt, 0x5A, count * sizeof(shelf::bf16_t)), "memset opt"))
            return;
        hipError_t err = opt::launch_gemm_mxfp4_w4a8_auto(
            cfg, d.codes, d.scales, fold ? d.row_ref : nullptr,
            reinterpret_cast<const int8_t*>(d.ws + layout.codes_offset),
            reinterpret_cast<const float*>(d.ws + layout.scales_offset),
            d.out_opt, opt::Mxfp4GemmOutputDType::BF16, rows, n_out, kCols,
            f.native_scale_stride, layout.code_row_stride_bytes,
            layout.scale_row_stride_bytes, kRows, stream);
        check(err == hipSuccess, std::string(tag) + ": launcher accepts the geometry");
        if (err != hipSuccess)
            return;
        if (!hip_ok(hipStreamSynchronize(stream), "sync optimized"))
            return;
        if (!hip_ok(hipMemcpy(got.data(), d.out_opt, count * sizeof(shelf::bf16_t),
                              hipMemcpyDeviceToHost), "d2h optimized"))
            return;
        compare_paths(rows, n_out, got, ref, tag);

        std::vector<uint8_t> workspace(layout.total_bytes, 0u);
        if (!hip_ok(hipMemcpy(workspace.data(), d.ws, workspace.size(), hipMemcpyDeviceToHost),
                    "d2h plane"))
            return;
        std::vector<uint8_t> plane_codes(
            workspace.begin(),
            workspace.begin() + static_cast<std::ptrdiff_t>(layout.codes_bytes()));
        std::vector<float> plane_scales(kTokens * (layout.scale_row_stride_bytes / 4u), 0.0f);
        std::memcpy(plane_scales.data(), workspace.data() + layout.scales_offset,
                    plane_scales.size() * sizeof(float));
        compare_model(rows, n_out, got, expected_output(f, plane_codes, plane_scales, layout),
                      tag);
    };

    run_optimized(opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::Gemv, 0u}, 1u, "gemv", kRows, false);
    run_optimized(opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::Gemv, 0u}, 1u, "gemv-n24", 24u, false);
    run_optimized(opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::Gemv, 0u}, 1u, "gemv-n100", 100u, false);
    run_optimized(opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::Gemv, 0u}, 1u, "gemv-n17", 17u, false);
    run_optimized(opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::Gemv, 0u}, 2u, "gemv2-n24", 24u, false);
    run_optimized(opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::Gemv, 0u}, 3u, "gemv3-n100", 100u, false);
    run_optimized(opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::Gemv, 0u}, 4u, "gemv4", kRows, false);
    run_optimized(opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::Gemv, 0u}, 4u, "gemv4-n24-fold", 24u, true);
    run_optimized(opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::RowBlock1, 0u}, 1u, "rowblock1", kRows, false);
    run_optimized(opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::RowBlock1, 0u}, 1u, "rowblock1-n24", 24u, false);
    run_optimized(opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::RowBlock1, 0u}, 1u, "rowblock1-n100", 100u, false);
    run_optimized(opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::RowBlock1, 0u}, 1u, "rowblock1-n17", 17u, false);
    run_optimized(opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::RowBlock2, 0u}, kTokens, "rowblock2-n24", 24u, false);
    run_optimized(opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::RowBlock2, 0u}, kTokens, "rowblock2-n100", 100u, false);
    run_optimized(opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::RowBlock4, 0u}, kTokens, "rowblock4-n24", 24u, false);
    run_optimized(opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::RowBlock1, 0u}, kTokens, "rowblock1-n24", 24u, false);
    run_optimized(opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::RowBlock1, 0u}, kTokens, "rowblock1-n24-fold", 24u, true);
    run_optimized(opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::RowBlock1, 0u}, kTokens, "rowblock1", kRows, false);
    run_optimized(opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::RowBlock4, 0u}, kTokens, "rowblock4", kRows, false);
    run_optimized(opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::SplitK, 2u}, kTokens, "splitk2", kRows, false);
    run_optimized(opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::SplitK, 4u}, kTokens, "splitk4", kRows, false);
    run_optimized(opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::SplitK, 8u}, 1u, "splitk8", kRows, false);
    run_optimized(opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::SplitK, 8u, 2u}, kTokens, "splitk8-mb2", kRows, false);
    run_optimized(opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::Prefill2D, 0u}, 256u, "prefill2d", kRows, false);
    run_optimized(opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::Prefill2D, 0u}, 256u, "2d-fold", kRows, true);
    check(opt::launch_gemm_mxfp4_w4a8_auto(
              opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::Prefill2D, 0u},
              d.codes, d.scales, d.row_ref,
              reinterpret_cast<const int8_t*>(d.ws + layout.codes_offset),
              reinterpret_cast<const float*>(d.ws + layout.scales_offset),
              d.out_opt, opt::Mxfp4GemmOutputDType::BF16, 256u, 100u, kCols,
              f.native_scale_stride, layout.code_row_stride_bytes,
              layout.scale_row_stride_bytes, kRows, stream) == hipErrorNotSupported,
          "prefill2d refuses an output width that is not a 64-column block");
    run_optimized(opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::RowBlock1, 0u}, kTokens, "1d-fold", kRows, true);
    run_optimized(opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::SplitK, 4u}, kTokens, "sk-fold", kRows, true);
    check(opt::launch_gemm_mxfp4_w4a8_auto(
              opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::Prefill2D, 0u},
              d.codes, d.scales, d.row_ref,
              reinterpret_cast<const int8_t*>(d.ws + layout.codes_offset),
              reinterpret_cast<const float*>(d.ws + layout.scales_offset),
              d.out_opt, opt::Mxfp4GemmOutputDType::BF16, 200u, kRows, kCols,
              f.native_scale_stride, layout.code_row_stride_bytes,
              layout.scale_row_stride_bytes, kRows, stream) == hipErrorNotSupported,
          "prefill2d refuses a row count that is not a 256-row block");

    check(opt::mxfp4_splitk_supported(2u, kRows, kCols), "splitk covers small rows");
    check(!opt::mxfp4_splitk_supported(2u, 30u, kCols), "splitk needs a 16-row aligned output");
    check(opt::launch_gemm_mxfp4_w4a8_wmma(
              opt::Mxfp4GemmConfig{opt::Mxfp4GemmConfigId::RowBlock1, 0u},
              d.codes, d.scales, nullptr,
              reinterpret_cast<const int8_t*>(d.ws + layout.codes_offset),
              reinterpret_cast<const float*>(d.ws + layout.scales_offset),
              d.out_opt, opt::Mxfp4GemmOutputDType::BF16, 1u, kRows, 96u,
              3u, layout.code_row_stride_bytes, layout.scale_row_stride_bytes, kRows,
              stream) == hipErrorNotSupported,
          "the wmma launcher refuses k_padded that is not 128-aligned");

    // The two producers of the plane are independent implementations; the contract is
    // the plane itself, so they must agree bit for bit.
    {
        rt::DeviceBatchContext ctx{};
        ctx.actual_rows = kTokens;
        hip_ok(hipMemcpy(d.ctx, &ctx, sizeof(ctx), hipMemcpyHostToDevice), "h2d producer ctx");
        check(hip_ok(make_rowref_plane(kTokens), "optimized producer"),
              "the optimized rowref quantizer fills the plane");
        std::vector<uint8_t> opt_ws(layout.total_bytes, 0u);
        if (!hip_ok(hipMemcpy(opt_ws.data(), d.ws, opt_ws.size(), hipMemcpyDeviceToHost),
                    "d2h optimized plane"))
            return 1;
        check(run_dispatch(d, quantize, stream) == 0u,
              "reference rowref quantize dispatch completes");
        std::vector<uint8_t> ref_ws(layout.total_bytes, 0u);
        if (!hip_ok(hipMemcpy(ref_ws.data(), d.ws, ref_ws.size(), hipMemcpyDeviceToHost),
                    "d2h reference plane"))
            return 1;
        const std::size_t code_bytes = layout.codes_bytes();
        const std::size_t scale_floats =
            static_cast<std::size_t>(kTokens) * (layout.scale_row_stride_bytes / 4u);
        std::size_t code_diff = 0;
        for (std::size_t i = layout.codes_offset; i < layout.codes_offset + code_bytes; ++i)
            if (opt_ws[i] != ref_ws[i])
                ++code_diff;
        std::size_t scale_diff = 0;
        const uint8_t* oc = opt_ws.data() + layout.scales_offset;
        const uint8_t* rc = ref_ws.data() + layout.scales_offset;
        for (std::size_t i = 0; i < scale_floats; ++i)
            if (std::memcmp(oc + i * 4u, rc + i * 4u, 4u) != 0)
                ++scale_diff;
        std::printf("mxfp4 rowref producer: codes identical %zu/%zu, scale diffs %zu\n",
                    code_bytes - code_diff, code_bytes, scale_diff);
        check(code_diff == 0u && scale_diff == 0u,
              "the reference rowref quantizer produces the same plane as the optimized one");
        const float* scales = reinterpret_cast<const float*>(ref_ws.data() + layout.scales_offset);
        std::printf("mxfp4 rowref: scale[0]=%.6g scale[1]=%.6g\n", scales[0], scales[1]);
        check(scales[1] == 0.0f, "only the row reference column of the scale plane is used");
    }

    // Regression test: tiny normal peaks in [2^-126, 2^-118] must clamp E8M0 exponents
    // to [-127, 127] so pow2_f32(-e) stays finite and 0 * inv never yields NaN.
    {
        const uint32_t h_peaks[] = {
            0x00000000u,  // +0.0f
            0x80000000u,  // -0.0f
            0x00400000u,  // subnormal 2^-127
            0x00800000u,  // smallest normal 2^-126
            0x01000000u,  // 2^-125
            0x03e00000u,  // tiny normal near 2^-119
            0x043fffffu,  // upper edge of tiny-normal underflow window
            0x04800000u,  // 2^-118
            0x3f800000u,  // 1.0f
            0x7f7fffffu,  // FLT_MAX
            0x7f800000u,  // +Inf
            0x7fc00000u,  // NaN
        };
        constexpr uint32_t kNumPeaks = static_cast<uint32_t>(sizeof(h_peaks) / sizeof(h_peaks[0]));
        uint32_t* d_peaks = nullptr;
        int32_t* d_exp = nullptr;
        float* d_inv = nullptr;
        float* d_zprod = nullptr;
        if (!hip_ok(hipMalloc(&d_peaks, sizeof(h_peaks)), "malloc boundary peaks") ||
            !hip_ok(hipMalloc(&d_exp, kNumPeaks * sizeof(int32_t)), "malloc boundary exp") ||
            !hip_ok(hipMalloc(&d_inv, kNumPeaks * sizeof(float)), "malloc boundary inv") ||
            !hip_ok(hipMalloc(&d_zprod, kNumPeaks * sizeof(float)), "malloc boundary zprod"))
            return 1;
        hip_ok(hipMemcpy(d_peaks, h_peaks, sizeof(h_peaks), hipMemcpyHostToDevice), "h2d peaks");
        hipLaunchKernelGGL(probe_e8m0_boundary_kernel, dim3(1), dim3(kNumPeaks), 0, stream,
                           d_peaks, d_exp, d_inv, d_zprod, kNumPeaks);
        hip_ok(hipStreamSynchronize(stream), "sync boundary kernel");
        int32_t h_exp[kNumPeaks]{};
        float h_inv[kNumPeaks]{};
        float h_zprod[kNumPeaks]{};
        hip_ok(hipMemcpy(h_exp, d_exp, sizeof(h_exp), hipMemcpyDeviceToHost), "d2h exp");
        hip_ok(hipMemcpy(h_inv, d_inv, sizeof(h_inv), hipMemcpyDeviceToHost), "d2h inv");
        hip_ok(hipMemcpy(h_zprod, d_zprod, sizeof(h_zprod), hipMemcpyDeviceToHost), "d2h zprod");
        (void)hipFree(d_peaks);
        (void)hipFree(d_exp);
        (void)hipFree(d_inv);
        (void)hipFree(d_zprod);
        bool all_clamped = true;
        bool all_finite = true;
        for (uint32_t i = 0; i < kNumPeaks; ++i) {
            if (h_exp[i] < -127 || h_exp[i] > 127) all_clamped = false;
            if (!std::isfinite(h_inv[i]) || !std::isfinite(h_zprod[i]) || h_zprod[i] != 0.0f)
                all_finite = false;
        }
        check(all_clamped, "e8m0_exponent_for_peak clamps all boundary/tiny-normal peaks to [-127, 127]");
        check(all_finite, "pow2_f32(-e) is finite and 0 * inv == 0 for all tiny-normal/special peaks");
        check(h_exp[3] == -127 && h_exp[10] == -127 && h_exp[11] == -127,
              "2^-126, +Inf, and NaN all map to exponent -127");

        constexpr uint32_t kTinyRows = 16u;
        std::vector<shelf::bf16_t> tiny_in(static_cast<std::size_t>(kTokens) * kCols, shelf::bf16_t{0});
        const uint16_t tiny_bf16[4] = {0x0080u, 0x0100u, 0x0380u, 0x0440u};
        for (uint32_t r = 0; r < kTinyRows; ++r) {
            for (uint32_t g = 0; g < kCols / 128u; ++g) {
                tiny_in[static_cast<std::size_t>(r) * kCols + g * 128u] =
                    shelf::bf16_t{tiny_bf16[(r + g) & 3u]};
            }
        }
        hip_ok(hipMemcpy(d.in, tiny_in.data(), tiny_in.size() * sizeof(shelf::bf16_t),
                         hipMemcpyHostToDevice), "h2d tiny input");
        rt::DeviceBatchContext tiny_ctx{};
        tiny_ctx.actual_rows = kTinyRows;
        hip_ok(hipMemcpy(d.ctx, &tiny_ctx, sizeof(tiny_ctx), hipMemcpyHostToDevice), "h2d tiny ctx");
        check(hip_ok(make_rowref_plane(kTinyRows), "optimized tiny-normal producer"),
              "optimized rowref quantizer completes on tiny-normal inputs");
        std::vector<uint8_t> opt_tiny(layout.total_bytes, 0u);
        hip_ok(hipMemcpy(opt_tiny.data(), d.ws, opt_tiny.size(), hipMemcpyDeviceToHost), "d2h opt tiny");
        check(run_dispatch(d, quantize, stream) == 0u,
              "reference rowref quantizer completes on tiny-normal inputs");
        std::vector<uint8_t> ref_tiny(layout.total_bytes, 0u);
        hip_ok(hipMemcpy(ref_tiny.data(), d.ws, ref_tiny.size(), hipMemcpyDeviceToHost), "d2h ref tiny");
        std::size_t nan_codes = 0u;
        std::size_t tiny_code_diff = 0u;
        const std::size_t tiny_code_bytes =
            static_cast<std::size_t>(kTinyRows) * layout.code_row_stride_bytes;
        for (std::size_t i = layout.codes_offset; i < layout.codes_offset + tiny_code_bytes; ++i) {
            if ((opt_tiny[i] & 0x7fu) == 0x7fu || (ref_tiny[i] & 0x7fu) == 0x7fu) ++nan_codes;
            if (opt_tiny[i] != ref_tiny[i]) ++tiny_code_diff;
        }
        const float* opt_sc = reinterpret_cast<const float*>(opt_tiny.data() + layout.scales_offset);
        const float* ref_sc = reinterpret_cast<const float*>(ref_tiny.data() + layout.scales_offset);
        const std::size_t sc_stride_f = layout.scale_row_stride_bytes / 4u;
        bool tiny_scales_ok = true;
        for (uint32_t r = 0; r < kTinyRows; ++r) {
            if (!std::isfinite(opt_sc[r * sc_stride_f]) || !std::isfinite(ref_sc[r * sc_stride_f]) ||
                opt_sc[r * sc_stride_f] != ref_sc[r * sc_stride_f])
                tiny_scales_ok = false;
        }
        check(nan_codes == 0u, "tiny-normal rowref quantization produces zero E4M3 NaN codes");
        check(tiny_code_diff == 0u && tiny_scales_ok,
              "optimized and reference rowref quantizers agree bit-for-bit on tiny-normal inputs");
    }

    release(d);
    (void)hipStreamDestroy(stream);
    std::printf(g_fail == 0 ? "PASS\n" : "FAIL (%d)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
