#include <shelf/core/gpu/gfx_arch.h>
#include <shelf/inference/execution/selectors/linear_selector.h>
#include <shelf/kernels/optimized/linear/bf16.h>
#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/types.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using shelf::kernel::Bf16GemmConfig;
using shelf::kernel::Bf16GemmConfigId;
using shelf::kernel::Bf16GemmOutputDType;

int passed = 0;
int failed = 0;

void check(bool cond, const char* name) {
    if (cond) {
        passed++;
    } else {
        failed++;
        std::printf("FAIL: %s\n", name);
    }
}

float bf16bits_f32(uint16_t bits) {
    const uint32_t ui = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &ui, 4);
    return f;
}

uint16_t f32_bf16(float f) {
    return __bfloat16_as_ushort(__float2bfloat16(f));
}

struct Problem {
    uint32_t rows = 0;
    uint32_t n = 0;
    uint32_t k = 0;
    uint32_t in_stride = 0;
    uint32_t out_stride = 0;
    std::vector<uint16_t> w;
    std::vector<uint16_t> x;
    std::vector<float> ref;
};

Problem make_problem(uint32_t rows, uint32_t n, uint32_t k, uint32_t in_stride,
                     uint32_t out_stride, uint32_t seed, bool with_ref = true) {
    Problem p;
    p.rows = rows;
    p.n = n;
    p.k = k;
    p.in_stride = in_stride;
    p.out_stride = out_stride;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> wd(-0.2f, 0.2f);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    p.w.resize(static_cast<size_t>(n) * k);
    p.x.assign(static_cast<size_t>(rows) * in_stride, 0);
    for (auto& v : p.w) v = f32_bf16(wd(rng));
    for (uint32_t m = 0; m < rows; ++m)
        for (uint32_t c = 0; c < k; ++c)
            p.x[static_cast<size_t>(m) * in_stride + c] = f32_bf16(xd(rng));
    if (!with_ref) return p;
    p.ref.assign(static_cast<size_t>(rows) * n, 0.0f);
    for (uint32_t m = 0; m < rows; ++m)
        for (uint32_t o = 0; o < n; ++o) {
            double acc = 0.0;
            for (uint32_t c = 0; c < k; ++c)
                acc += static_cast<double>(bf16bits_f32(p.w[static_cast<size_t>(o) * k + c])) *
                       bf16bits_f32(p.x[static_cast<size_t>(m) * in_stride + c]);
            p.ref[static_cast<size_t>(m) * n + o] = static_cast<float>(acc);
        }
    return p;
}

struct DeviceBuffers {
    void* w = nullptr;
    void* x = nullptr;
    void* out = nullptr;
    size_t out_bytes = 0;
};

bool upload(shelf::gpu::GpuArena& arena, const Problem& p, DeviceBuffers& d) {
    const size_t out_elems = static_cast<size_t>(p.rows) * p.out_stride;
    d.out_bytes = out_elems * 4u;
    auto wr = arena.allocate_aligned(p.w.size() * 2u, 16);
    auto xr = arena.allocate_aligned(p.x.size() * 2u, 16);
    auto outr = arena.allocate_aligned(d.out_bytes, 16);
    if (!wr.ok() || !xr.ok() || !outr.ok()) return false;
    d.w = wr.release().data();
    d.x = xr.release().data();
    d.out = outr.release().data();
    return hipMemcpy(d.w, p.w.data(), p.w.size() * 2u, hipMemcpyHostToDevice) == hipSuccess &&
           hipMemcpy(d.x, p.x.data(), p.x.size() * 2u, hipMemcpyHostToDevice) == hipSuccess;
}

hipError_t run(const Bf16GemmConfig& cfg, const Problem& p, const DeviceBuffers& d,
               Bf16GemmOutputDType dtype, hipStream_t stream) {
    if (hipMemset(d.out, 0, d.out_bytes) != hipSuccess) return hipErrorUnknown;
    const hipError_t err = shelf::kernel::launch_gemm_bf16(
        cfg, static_cast<const shelf::bf16_t*>(d.w), static_cast<const shelf::bf16_t*>(d.x),
        d.out, dtype, p.rows, p.n, p.k, p.in_stride, p.out_stride, stream);
    if (err != hipSuccess) return err;
    return hipStreamSynchronize(stream);
}

std::vector<float> read_f32(const Problem& p, const DeviceBuffers& d) {
    std::vector<float> got(static_cast<size_t>(p.rows) * p.out_stride, 0.0f);
    if (hipMemcpy(got.data(), d.out, d.out_bytes, hipMemcpyDeviceToHost) != hipSuccess)
        got.clear();
    return got;
}

bool close_f32(const Problem& p, const std::vector<float>& got) {
    if (got.empty()) return false;
    for (uint32_t m = 0; m < p.rows; ++m)
        for (uint32_t o = 0; o < p.n; ++o) {
            const float g = got[static_cast<size_t>(m) * p.out_stride + o];
            const float r = p.ref[static_cast<size_t>(m) * p.n + o];
            if (std::isnan(g) || std::isinf(g)) return false;
            if (std::fabs(g - r) > 2e-3f * std::max(1.0f, std::fabs(r))) return false;
        }
    return true;
}

bool close_bf16(const Problem& p, const DeviceBuffers& d) {
    std::vector<uint16_t> got(static_cast<size_t>(p.rows) * p.out_stride * 2u, 0);
    if (hipMemcpy(got.data(), d.out, static_cast<size_t>(p.rows) * p.out_stride * 2u,
                  hipMemcpyDeviceToHost) != hipSuccess)
        return false;
    for (uint32_t m = 0; m < p.rows; ++m)
        for (uint32_t o = 0; o < p.n; ++o) {
            const float g = bf16bits_f32(got[static_cast<size_t>(m) * p.out_stride + o]);
            const float r = p.ref[static_cast<size_t>(m) * p.n + o];
            if (!std::isfinite(g)) return false;
            if (std::fabs(g - r) > 1.5f * 0.00390625f * std::max(1.0f, std::fabs(r)) + 2e-3f)
                return false;
        }
    return true;
}

Bf16GemmConfig smallm(uint32_t out_tiles, uint32_t k_waves, uint32_t k_parts = 0u) {
    return Bf16GemmConfig{Bf16GemmConfigId::WmmaSmallM, 0u, static_cast<uint8_t>(out_tiles),
                          static_cast<uint8_t>(k_waves),
                          static_cast<uint8_t>(k_parts != 0u ? k_parts : k_waves)};
}

void accuracy_case(shelf::gpu::GpuArena& arena, hipStream_t stream, uint32_t rows, uint32_t n,
                   uint32_t k, uint32_t in_stride, uint32_t out_stride, uint32_t out_tiles,
                   uint32_t k_waves) {
    char label[160];
    std::snprintf(label, sizeof(label), "accuracy rows=%u n=%u k=%u in_stride=%u out_stride=%u ot=%u kw=%u",
                  rows, n, k, in_stride, out_stride, out_tiles, k_waves);
    const Problem p = make_problem(rows, n, k, in_stride, out_stride,
                                   0x5A11u + rows * 31u + n * 7u + k + out_tiles * 3u + k_waves);
    DeviceBuffers d;
    if (!upload(arena, p, d)) {
        check(false, label);
        return;
    }
    const Bf16GemmConfig cfg = smallm(out_tiles, k_waves);
    if (run(cfg, p, d, Bf16GemmOutputDType::F32, stream) != hipSuccess) {
        check(false, label);
        return;
    }
    const bool f32_ok = close_f32(p, read_f32(p, d));
    bool bf16_ok = false;
    if (run(cfg, p, d, Bf16GemmOutputDType::BF16, stream) == hipSuccess)
        bf16_ok = close_bf16(p, d);
    check(f32_ok && bf16_ok, label);
}

void row_invariance_case(shelf::gpu::GpuArena& arena, hipStream_t stream, uint32_t n,
                         uint32_t k, uint32_t out_tiles, uint32_t k_waves,
                         uint32_t max_rows = 64u) {
    char label[160];
    std::snprintf(label, sizeof(label), "row count invariance n=%u k=%u ot=%u kw=%u", n, k,
                  out_tiles, k_waves);
    const Problem full = make_problem(max_rows, n, k, k, n, 0xF00Du + n + k);
    DeviceBuffers dfull;
    if (!upload(arena, full, dfull)) {
        check(false, label);
        return;
    }
    const Bf16GemmConfig cfg = smallm(out_tiles, k_waves);
    if (run(cfg, full, dfull, Bf16GemmOutputDType::F32, stream) != hipSuccess) {
        check(false, label);
        return;
    }
    const std::vector<float> reference = read_f32(full, dfull);
    bool ok = !reference.empty();
    for (uint32_t rows : {17u, 20u, 32u, 33u, 48u, 63u, 64u, 65u, 96u, 127u}) {
        if (rows >= max_rows) continue;
        Problem part = full;
        part.rows = rows;
        part.x.resize(static_cast<size_t>(rows) * k);
        DeviceBuffers dpart;
        if (!upload(arena, part, dpart) ||
            run(cfg, part, dpart, Bf16GemmOutputDType::F32, stream) != hipSuccess) {
            ok = false;
            break;
        }
        const std::vector<float> got = read_f32(part, dpart);
        if (got.empty() ||
            std::memcmp(got.data(), reference.data(),
                        static_cast<size_t>(rows) * n * sizeof(float)) != 0)
            ok = false;
    }
    check(ok, label);
}

size_t count_mismatches(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    size_t bad = a.size() == b.size() ? 0u : a.size() + b.size();
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i)
        if (a[i] != b[i]) ++bad;
    return bad;
}

std::vector<uint16_t> read_prefix(const void* device, size_t elems, size_t elem_bytes) {
    std::vector<uint16_t> raw(elems * elem_bytes / 2u, 0);
    if (hipMemcpy(raw.data(), device, elems * elem_bytes, hipMemcpyDeviceToHost) != hipSuccess)
        raw.clear();
    return raw;
}

void selector_invariance_case(shelf::gpu::GpuArena& arena, hipStream_t stream, uint32_t n,
                              uint32_t k) {
    char label[160];
    std::snprintf(label, sizeof(label), "production selector row invariance n=%u k=%u", n, k);
    constexpr uint32_t kMaxRows = 128u;
    Problem problem = make_problem(kMaxRows, n, k, k, n, 0x5E1Eu + n + k, false);
    DeviceBuffers d;
    if (!upload(arena, problem, d)) {
        check(false, label);
        return;
    }
    const auto select = [&](uint32_t rows) {
        shelf::execution::Bf16GemmSelectorInput in;
        in.rows = rows;
        in.out_features = n;
        in.k = k;
        in.input_row_stride = k;
        in.weight_aligned16 = true;
        in.input_aligned16 = true;
        return shelf::execution::select_bf16_gemm_config(in);
    };
    const auto run_selected = [&](uint32_t rows, Bf16GemmOutputDType dtype,
                                  std::vector<uint16_t>& out) {
        const auto cfg = select(rows);
        if (!cfg.has_value() || cfg->id != Bf16GemmConfigId::WmmaSmallM) return false;
        problem.rows = rows;
        if (run(*cfg, problem, d, dtype, stream) != hipSuccess) return false;
        out = read_prefix(d.out, static_cast<size_t>(rows) * n,
                          dtype == Bf16GemmOutputDType::F32 ? 4u : 2u);
        return !out.empty();
    };
    std::vector<uint16_t> ref_f32;
    std::vector<uint16_t> ref_bf16;
    bool ok = run_selected(kMaxRows, Bf16GemmOutputDType::F32, ref_f32) &&
              run_selected(kMaxRows, Bf16GemmOutputDType::BF16, ref_bf16);
    size_t bad_f32 = 0;
    size_t bad_bf16 = 0;
    for (uint32_t rows = 17u; ok && rows < kMaxRows; ++rows) {
        std::vector<uint16_t> got_f32;
        std::vector<uint16_t> got_bf16;
        if (!run_selected(rows, Bf16GemmOutputDType::F32, got_f32) ||
            !run_selected(rows, Bf16GemmOutputDType::BF16, got_bf16)) {
            ok = false;
            break;
        }
        bad_f32 += count_mismatches(
            got_f32, std::vector<uint16_t>(ref_f32.begin(), ref_f32.begin() + got_f32.size()));
        bad_bf16 += count_mismatches(
            got_bf16,
            std::vector<uint16_t>(ref_bf16.begin(), ref_bf16.begin() + got_bf16.size()));
    }
    if (!ok || bad_f32 != 0u || bad_bf16 != 0u)
        std::printf("%s: f32 mismatches=%zu bf16 mismatches=%zu\n", label, bad_f32, bad_bf16);
    check(ok && bad_f32 == 0u && bad_bf16 == 0u, label);
}

void unsupported_case(shelf::gpu::GpuArena& arena, hipStream_t stream) {
    const Problem p = make_problem(20u, 64u, 128u, 128u, 64u, 0xBADu);
    DeviceBuffers d;
    check(upload(arena, p, d), "unsupported setup");
    Problem rows129 = p;
    rows129.rows = 129u;
    check(run(smallm(1u, 4u), rows129, d, Bf16GemmOutputDType::F32, stream) ==
              hipErrorNotSupported,
          "rows 129 is not supported");
    Problem rows80 = p;
    rows80.rows = 80u;
    check(run(smallm(2u, 2u), rows80, d, Bf16GemmOutputDType::F32, stream) ==
              hipErrorNotSupported,
          "out_tiles 2 with more than four row tiles is not supported");
    check(run(smallm(1u, 8u), rows80, d, Bf16GemmOutputDType::F32, stream) ==
              hipErrorNotSupported,
          "8 k waves with more than four row tiles is not supported");
    Problem rows16 = p;
    rows16.rows = 16u;
    check(run(smallm(1u, 4u), rows16, d, Bf16GemmOutputDType::F32, stream) == hipSuccess,
          "rows 16 runs a single row tile");
    Problem k_tail = p;
    k_tail.k = 72u;
    check(run(smallm(1u, 4u), k_tail, d, Bf16GemmOutputDType::F32, stream) == hipErrorNotSupported,
          "k not a multiple of 64 is not supported");
    Problem stride_tail = p;
    stride_tail.in_stride = 130u;
    check(run(smallm(1u, 4u), stride_tail, d, Bf16GemmOutputDType::F32, stream) ==
              hipErrorNotSupported,
          "input row stride not a multiple of 8 is not supported");
    check(run(smallm(3u, 4u), p, d, Bf16GemmOutputDType::F32, stream) == hipErrorNotSupported,
          "out_tiles 3 is not supported");
    check(run(smallm(4u, 8u), p, d, Bf16GemmOutputDType::F32, stream) == hipErrorNotSupported,
          "LDS reduction tiles above the limit are not supported");
}

}

int main() {
    std::printf("=== BF16 WMMA small-M GEMM Tests ===\n");
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
        std::printf("SKIP: no GPU available\n");
        return 77;
    }
    if (hipSetDevice(0) != hipSuccess) return 1;
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) return 1;
    auto arena_result = shelf::gpu::GpuArena::create(0, 1024ull * 1024ull * 1024ull);
    if (!arena_result.ok()) {
        std::printf("FAIL: arena create: %s\n", arena_result.status().message().c_str());
        return 1;
    }
    shelf::gpu::GpuArena arena = arena_result.release();

    const uint32_t rows_list[] = {1, 7, 8, 9, 15, 16, 17, 18, 24, 31, 32, 33, 47, 48, 49, 63, 64};
    for (uint32_t rows : rows_list) {
        accuracy_case(arena, stream, rows, 48u, 320u, 320u, 48u, 1u, 8u);
        accuracy_case(arena, stream, rows, 1030u, 640u, 640u, 1030u, 2u, 4u);
        accuracy_case(arena, stream, rows, 200u, 2560u, 2560u, 200u, 1u, 4u);
    }

    const uint32_t configs[][2] = {{1, 1}, {1, 2}, {1, 4}, {1, 8}, {2, 1}, {2, 2}, {2, 4},
                                   {4, 1}, {4, 2}};
    for (const auto& c : configs) {
        accuracy_case(arena, stream, 17u, 111u, 576u, 576u, 111u, c[0], c[1]);
        accuracy_case(arena, stream, 33u, 333u, 1024u, 1024u, 333u, c[0], c[1]);
        accuracy_case(arena, stream, 64u, 257u, 448u, 448u, 257u, c[0], c[1]);
    }

    const uint32_t wide_rows_list[] = {65, 72, 80, 96, 111, 112, 127, 128};
    for (uint32_t rows : wide_rows_list) {
        accuracy_case(arena, stream, rows, 48u, 320u, 320u, 48u, 1u, 4u);
        accuracy_case(arena, stream, rows, 1030u, 640u, 640u, 1030u, 1u, 4u);
        accuracy_case(arena, stream, rows, 257u, 448u, 448u, 257u, 1u, 2u);
    }
    row_invariance_case(arena, stream, 333u, 1024u, 1u, 4u, 128u);

    accuracy_case(arena, stream, 20u, 100u, 128u, 192u, 160u, 2u, 4u);
    accuracy_case(arena, stream, 40u, 4100u, 5120u, 5120u, 4100u, 2u, 4u);
    accuracy_case(arena, stream, 64u, 12u, 64u, 64u, 12u, 1u, 8u);

    row_invariance_case(arena, stream, 333u, 1024u, 1u, 4u);
    row_invariance_case(arena, stream, 1030u, 640u, 2u, 4u);
    row_invariance_case(arena, stream, 48u, 320u, 1u, 8u);

    const uint32_t selector_shapes[][2] = {{1024, 2560}, {1024, 5120}, {48, 5120},  {2560, 5120},
                                           {4096, 5120}, {5120, 6144}, {8192, 4096}, {12288, 5120}};
    for (const auto& sh : selector_shapes)
        selector_invariance_case(arena, stream, sh[0], sh[1]);

    unsupported_case(arena, stream);

    std::printf("passed=%d failed=%d\n", passed, failed);
    return failed == 0 ? 0 : 1;
}
