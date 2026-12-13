#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/memory/types.h>
#include <shelf/kernels/dflash2/feature_concat.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using shelf::bf16_t;
using shelf::f32_to_bf16_rne;

static int g_fail = 0;

static void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", msg.c_str());
    }
}

static float bf16_to_f32(bf16_t x) {
    const uint32_t u = static_cast<uint32_t>(x.data) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static bool alloc_bf16(
    shelf::gpu::GpuArena& arena,
    const std::vector<std::size_t>& shape,
    shelf::gpu::Tensor& out) {
    std::size_t count = 1;
    for (std::size_t d : shape) count *= d;
    auto view = arena.allocate_aligned(count * sizeof(bf16_t), 128);
    if (!view.ok()) return false;
    auto backing = view.release();
    std::vector<std::size_t> strides(shape.size());
    std::size_t stride = 1;
    for (std::size_t i = shape.size(); i-- > 0;) {
        strides[i] = stride;
        stride *= shape[i];
    }
    auto t = shelf::gpu::Tensor::create<bf16_t>(backing, shape, strides);
    if (!t.ok()) return false;
    out = t.release();
    return true;
}

static void fill_taps(
    std::vector<std::vector<bf16_t>>& taps,
    uint32_t rows,
    uint32_t features,
    uint32_t seed) {
    for (uint32_t t = 0; t < taps.size(); ++t) {
        taps[t].resize(static_cast<std::size_t>(rows) * features);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t f = 0; f < features; ++f) {
                const float v = static_cast<float>(
                    (static_cast<int32_t>((r * 131u + f * 7u + t * 977u + seed) % 2001u)) - 1000);
                taps[t][static_cast<std::size_t>(r) * features + f] =
                    bf16_t{f32_to_bf16_rne(v * 0.001f)};
            }
        }
    }
}

static int run_case(
    shelf::gpu::GpuArena& arena,
    hipStream_t stream,
    uint32_t rows,
    uint32_t features,
    uint32_t output_row_stride, uint32_t count = 5u) {
    const uint32_t out_features = count * features;
    std::vector<std::vector<bf16_t>> host_taps(count);
    fill_taps(host_taps, rows, features, rows * 17u + features);

    shelf::gpu::Tensor dev_taps[shelf::kernel::kDFlash2MaxTargetTaps];
    const bf16_t* ptrs[shelf::kernel::kDFlash2MaxTargetTaps]{};
    for (uint32_t t = 0; t < count; ++t) {
        if (!alloc_bf16(arena, {rows, features}, dev_taps[t])) {
            check(false, "tap alloc");
            return 1;
        }
        const hipError_t e = hipMemcpy(dev_taps[t].data<bf16_t>(), host_taps[t].data(),
                                       host_taps[t].size() * sizeof(bf16_t),
                                       hipMemcpyHostToDevice);
        check(e == hipSuccess, "tap upload");
        ptrs[t] = dev_taps[t].data<bf16_t>();
    }

    shelf::gpu::Tensor out;
    if (!alloc_bf16(arena, {rows, output_row_stride}, out)) {
        check(false, "out alloc");
        return 1;
    }
    std::vector<bf16_t> out_zero(static_cast<std::size_t>(rows) * output_row_stride,
                                 bf16_t{0});
    check(hipMemcpy(out.data<bf16_t>(), out_zero.data(),
                    out_zero.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess,
          "out init");

    const hipError_t err = shelf::kernel::launch_dflash2_feature_concat(
        ptrs, count, features, rows,
        out.data<bf16_t>(), output_row_stride, stream);
    check(err == hipSuccess, "concat launch");
    if (err != hipSuccess) return 1;
    check(hipStreamSynchronize(stream) == hipSuccess, "concat sync");

    std::vector<bf16_t> host_out(static_cast<std::size_t>(rows) * output_row_stride);
    check(hipMemcpy(host_out.data(), out.data<bf16_t>(),
                    host_out.size() * sizeof(bf16_t), hipMemcpyDeviceToHost) == hipSuccess,
          "out readback");

    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t t = 0; t < count; ++t) {
            for (uint32_t f = 0; f < features; ++f) {
                const bf16_t got =
                    host_out[static_cast<std::size_t>(r) * output_row_stride +
                             static_cast<std::size_t>(t) * features + f];
                const bf16_t want = host_taps[t][static_cast<std::size_t>(r) * features + f];
                if (got.data != want.data) {
                    check(false, "concat mismatch rows=" + std::to_string(rows) +
                                     " features=" + std::to_string(features) + " row=" +
                                     std::to_string(r) + " tap=" + std::to_string(t) +
                                     " f=" + std::to_string(f));
                    return 1;
                }
            }
        }
        for (uint32_t f = out_features; f < output_row_stride; ++f) {
            check(host_out[static_cast<std::size_t>(r) * output_row_stride + f].data == 0u,
                  "padding untouched");
        }
    }
    for (const bf16_t v : host_out) {
        const float fv = bf16_to_f32(v);
        check(fv == fv && fv < 1.0e30f && fv > -1.0e30f, "finite");
    }
    return 0;
}

int main() {
    auto arena_result = shelf::gpu::GpuArena::create(0, 256ull * 1024ull * 1024ull);
    if (!arena_result.ok()) {
        std::printf("SKIP: arena (%s)\n", arena_result.status().message().c_str());
        return 77;
    }
    shelf::gpu::GpuArena arena = arena_result.release();
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) {
        std::printf("FAIL hipStreamCreate\n");
        return 1;
    }

    run_case(arena, stream, 1u, 5120u, 25600u);
    run_case(arena, stream, 2u, 5120u, 25600u);
    run_case(arena, stream, 8u, 5120u, 25600u);
    run_case(arena, stream, 32u, 5120u, 25600u);
    run_case(arena, stream, 1u, 8u, 40u);
    run_case(arena, stream, 3u, 12u, 60u);
    run_case(arena, stream, 8u, 4u, 20u);
    run_case(arena, stream, 8u, 2048u, 16387u, 8u);

    {
        const uint32_t total_src_rows = 12u;
        const uint32_t tap_features = 16u;
        const uint32_t tap_count = 5u;
        const std::vector<uint32_t> src_rows = {0u, 3u, 4u, 7u, 11u};
        const uint32_t out_rows = static_cast<uint32_t>(src_rows.size());
        const uint32_t out_stride = tap_count * tap_features;
        std::vector<shelf::gpu::Tensor> tap_tensors(tap_count);
        std::vector<std::vector<bf16_t>> host_taps(tap_count);
        std::vector<const bf16_t*> tap_ptrs(tap_count, nullptr);
        for (uint32_t t = 0u; t < tap_count; ++t) {
            check(alloc_bf16(arena, {total_src_rows, tap_features}, tap_tensors[t]), "gather tap alloc");
            host_taps[t].resize(total_src_rows * tap_features);
            for (uint32_t r = 0u; r < total_src_rows; ++r) {
                for (uint32_t f = 0u; f < tap_features; ++f) {
                    host_taps[t][r * tap_features + f] = bf16_t{f32_to_bf16_rne(
                        static_cast<float>(t * 100u + r * 7u + f) * 0.125f)};
                }
            }
            check(hipMemcpy(tap_tensors[t].data<bf16_t>(), host_taps[t].data(),
                            host_taps[t].size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess,
                  "gather tap upload");
            tap_ptrs[t] = tap_tensors[t].data<bf16_t>();
        }
        shelf::gpu::Tensor out_tensor;
        check(alloc_bf16(arena, {out_rows, out_stride}, out_tensor), "gather out alloc");
        check(shelf::kernel::launch_dflash2_feature_concat_gather(
                  tap_ptrs.data(), tap_count, tap_features, src_rows.data(), out_rows,
                  out_tensor.data<bf16_t>(), out_stride, stream) == hipSuccess,
              "launch_dflash2_feature_concat_gather");
        check(hipStreamSynchronize(stream) == hipSuccess, "gather sync");
        std::vector<bf16_t> got(out_rows * out_stride);
        check(hipMemcpy(got.data(), out_tensor.data<bf16_t>(),
                        got.size() * sizeof(bf16_t), hipMemcpyDeviceToHost) == hipSuccess,
              "gather d2h");
        bool ok = true;
        for (uint32_t i = 0u; i < out_rows; ++i) {
            const uint32_t sr = src_rows[i];
            for (uint32_t t = 0u; t < tap_count; ++t) {
                for (uint32_t f = 0u; f < tap_features; ++f) {
                    const bf16_t want = host_taps[t][sr * tap_features + f];
                    if (got[i * out_stride + t * tap_features + f].data != want.data) ok = false;
                }
            }
        }
        check(ok, "feature_concat_gather exact match");
    }

    {
        const uint32_t hidden = 32u;
        const uint32_t total_rows = 10u;
        std::vector<shelf::kernel::DFlash2RequestDescriptor> descs(3u);
        descs[0] = {};
        descs[0].row_begin = 0u;
        descs[0].block_rows = 4u;
        descs[0].num_drafts = 3u;
        descs[1] = {};
        descs[1].row_begin = 4u;
        descs[1].block_rows = 2u;
        descs[1].num_drafts = 1u;
        descs[2] = {};
        descs[2].row_begin = 6u;
        descs[2].block_rows = 4u;
        descs[2].num_drafts = 3u;
        const uint32_t compact_rows = total_rows - static_cast<uint32_t>(descs.size());
        shelf::gpu::Tensor in_t, out_t;
        check(alloc_bf16(arena, {total_rows, hidden}, in_t), "compact in alloc");
        check(alloc_bf16(arena, {compact_rows, hidden}, out_t), "compact out alloc");
        auto desc_view = arena.allocate_aligned(
            descs.size() * sizeof(shelf::kernel::DFlash2RequestDescriptor), 128);
        check(desc_view.ok(), "compact desc alloc");
        auto desc_backing = desc_view.release();
        auto* d_descs = static_cast<shelf::kernel::DFlash2RequestDescriptor*>(desc_backing.data());
        check(hipMemcpy(d_descs, descs.data(),
                        descs.size() * sizeof(shelf::kernel::DFlash2RequestDescriptor),
                        hipMemcpyHostToDevice) == hipSuccess, "compact desc h2d");
        std::vector<bf16_t> h_in(total_rows * hidden);
        for (uint32_t r = 0u; r < total_rows; ++r) {
            for (uint32_t h = 0u; h < hidden; ++h) {
                h_in[r * hidden + h] = bf16_t{f32_to_bf16_rne(static_cast<float>(r * 31u + h) * 0.25f)};
            }
        }
        check(hipMemcpy(in_t.data<bf16_t>(), h_in.data(),
                        h_in.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess,
              "compact in h2d");
        check(shelf::kernel::launch_dflash2_compact_draft_hidden_bf16(
                  in_t.data<bf16_t>(), out_t.data<bf16_t>(), d_descs,
                  static_cast<uint32_t>(descs.size()), 3u, hidden, stream) == hipSuccess,
              "launch_dflash2_compact_draft_hidden_bf16");
        check(hipStreamSynchronize(stream) == hipSuccess, "compact sync");
        std::vector<bf16_t> h_out(compact_rows * hidden);
        check(hipMemcpy(h_out.data(), out_t.data<bf16_t>(),
                        h_out.size() * sizeof(bf16_t), hipMemcpyDeviceToHost) == hipSuccess,
              "compact d2h");
        bool ok = true;
        for (uint32_t i = 0u; i < descs.size(); ++i) {
            const uint32_t dst_base = descs[i].row_begin - i;
            for (uint32_t d = 0u; d < descs[i].block_rows - 1u; ++d) {
                const uint32_t src_row = descs[i].row_begin + 1u + d;
                const uint32_t dst_row = dst_base + d;
                for (uint32_t h = 0u; h < hidden; ++h) {
                    if (h_out[dst_row * hidden + h].data != h_in[src_row * hidden + h].data) ok = false;
                }
            }
        }
        check(ok, "compact_draft_hidden_bf16 exact match");
    }

    shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));
    const shelf::Status shutdown = arena.shutdown();
    check(shutdown.ok(), "arena shutdown: " + shutdown.message());

    std::printf("test_dflash2_feature_concat: failed=%d\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
