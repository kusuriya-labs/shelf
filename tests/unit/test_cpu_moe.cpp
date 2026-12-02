#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <random>
#include <shelf/core/memory/types.h>
#include <shelf/inference/execution/cpu_moe.h>
#include <shelf/kernels/cpu/moe.h>
#include <shelf/kernels/fused/exl3/decode.h>
#include <shelf/kernels/fused/moe/combine.h>
#include <shelf/kernels/optimized/elementwise.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <vector>

namespace {
using namespace shelf::cpu_moe;
namespace exl3 = shelf::quantization::exl3;
using U16 = std::vector<uint16_t>;
float unpack(uint16_t x) { return std::bit_cast<float>(uint32_t(x) << 16); }
float half(uint16_t x) { return float(std::bit_cast<_Float16>(x)); }
void rotate(float* a) {
    for (int width = 1; width < 128; width *= 2)
        for (int i = 0; i < 128; ++i)
            if ((i & width) == 0) {
                float b = a[i + width];
                a[i + width] = a[i] - b;
                a[i] += b;
            }
}

struct Plane {
    unsigned n, k, bits;
    U16 canonical, tiles, suh, svh;
    Plane(unsigned n, unsigned k, unsigned bits, std::mt19937& rng)
        : n(n), k(k), bits(bits), canonical(n * k * bits / 16), tiles(canonical.size()), suh(k), svh(n) {
        for (auto& x : canonical)
            x = rng();
        for (auto& x : suh)
            x = std::bit_cast<uint16_t>(_Float16(rng() % 2 ? 1 : -1));
        for (auto& x : svh)
            x = std::bit_cast<uint16_t>(_Float16((int(rng() % 33) - 16) / 128.f));
        exl3::exl3_tiles_to_nmajor(canonical.data(), k / 16, n / 16, bits, tiles.data(), 1);
    }
    Matrix view() const { return {tiles.data(), suh.data(), svh.data(), n, k, bits}; }
    U16 reference(const U16& input, unsigned rows) const {
        std::vector<int8_t> q(n * k);
        exl3::exl3_decode_int8(canonical.data(), k / 16, n / 16, bits, q.data(), 1);
        U16 output(rows * n);
        for (unsigned r = 0; r < rows; ++r) {
            std::vector<float> y(n);
            for (unsigned j = 0; j < k; j += 128) {
                float a[128], peak = 0;
                for (unsigned t = 0; t < 128; ++t)
                    a[t] = unpack(input[r * k + j + t]) * half(suh[j + t]);
                rotate(a);
                for (float& v : a) {
                    v *= 0.08838834764831845f;
                    peak = std::max(peak, std::abs(v));
                }
                float scale = peak / 127.f, inv = peak ? 1.f / scale : 0.f;
                for (float& v : a)
                    v = std::nearbyint(v * inv);
                for (unsigned i = 0; i < n; ++i) {
                    int dot = 0;
                    for (unsigned t = 0; t < 128; ++t)
                        dot += int(a[t]) * int(q[i * k + j + t]);
                    y[i] = std::fma(float(dot), scale, y[i]);
                }
            }
            for (unsigned i = 0; i < n; i += 128)
                rotate(y.data() + i);
            for (unsigned i = 0; i < n; ++i)
                output[r * n + i] = shelf::f32_to_bf16_rne(
                    y[i] * (exl3::kExl3Int8GridStep * 0.08838834764831845f) * half(svh[i]));
        }
        return output;
    }
};

struct GpuBuffers {
    std::vector<void*> buffers;
    template <class T> T* copy(const std::vector<T>& host) {
        T* dev = nullptr;
        if (hipMalloc(&dev, host.size() * sizeof(T)) != hipSuccess)
            return nullptr;
        buffers.push_back(dev);
        if (hipMemcpy(dev, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice) != hipSuccess)
            return nullptr;
        return dev;
    }
    ~GpuBuffers() {
        for (auto p : buffers)
            hipFree(p);
    }
};

bool gpu_project(const Plane& p, const U16& x, unsigned rows, U16& y) {
    GpuBuffers mem;
    shelf::kernel::Exl3GroupedArgs args;
    args.trellis = mem.copy(p.canonical);
    args.suh = mem.copy(p.suh);
    args.svh = mem.copy(p.svh);
    args.input = mem.copy(x);
    y.resize(rows * p.n);
    args.output = mem.copy(y);
    args.input_row_stride = p.k;
    args.output_row_stride = p.n;
    args.k = p.k;
    args.out_features = p.n;
    args.ka = p.bits;
    args.group_expert = mem.copy(std::vector<uint32_t>{0});
    args.group_rows = mem.copy(std::vector<uint32_t>{rows});
    args.group_count = mem.copy(std::vector<uint32_t>{1});
    args.group_capacity = 1;
    return shelf::kernel::launch_gemm_exl3_int8_grouped(args, nullptr) == hipSuccess &&
           hipMemcpy(y.data(), args.output, y.size() * 2, hipMemcpyDeviceToHost) == hipSuccess;
}

bool check_route_transfer(const Plane& gate, const Plane& up, const Plane& down, const U16& x,
                          const U16& expected, unsigned rows) {
    GpuBuffers mem;
    std::vector<int32_t> ids(2 * rows);
    std::vector<float> weights(2 * rows);
    for (unsigned r = 0; r < rows; ++r) {
        ids[2 * r] = 0;
        ids[2 * r + 1] = 1;
        weights[2 * r] = 0.25f;
        weights[2 * r + 1] = 0.75f;
    }
    auto slot = [](const Plane& plane) {
        shelf::runtime::WeightSlot w;
        w.codes = plane.tiles.data();
        w.exl3_suh = plane.suh.data();
        w.exl3_svh = plane.svh.data();
        w.rows = plane.n;
        w.cols = plane.k;
        w.exl3_ka = plane.bits;
        w.experts = 1;
        return w;
    };
    auto* device_input = mem.copy(x);
    auto* device_ids = mem.copy(ids);
    auto* device_weights = mem.copy(weights);
    shelf::execution::CpuMoe engine(4);
    if (!engine.initialize(gate.k).ok())
        return false;
    for (unsigned cold : {0u, 1u}) {
        std::vector<int32_t> locations(2, 0);
        locations[cold] = -1;
        auto* map = mem.copy(locations);
        if (!map || !device_input || !device_ids || !device_weights ||
            !engine.begin(rows, 2, 2, gate.k, device_input, gate.k, device_ids, device_weights, map, nullptr)
                 .ok())
            return false;
        engine.submit(slot(gate), slot(up), slot(down));
        if (!engine.finish(nullptr).ok())
            return false;
        for (size_t i = 0; i < expected.size(); ++i)
            if (engine.output()[i] != weights[cold] * unpack(expected[i]))
                return false;
    }
    return engine.shutdown().ok();
}

// The GPU combine reads the CPU output through the mapped host pointer. Every round rewrites
// that buffer with new weights, so a stale GPU cache line shows up as a mismatch.
bool check_combine_rounds(const Plane& gate, const Plane& up, const Plane& down, const U16& x,
                          unsigned rows) {
    constexpr unsigned rounds = 64;
    const unsigned h = gate.k;
    GpuBuffers mem;
    std::vector<int32_t> ids(2 * rows), rows_of(2 * rows);
    std::vector<float> weights(size_t(rounds) * 2 * rows);
    for (unsigned r = 0; r < rows; ++r) {
        ids[2 * r] = 0;
        ids[2 * r + 1] = 1;
        rows_of[2 * r] = int32_t(r);
        rows_of[2 * r + 1] = int32_t(r);
        for (unsigned i = 0; i < rounds; ++i) {
            weights[(size_t(i) * rows + r) * 2] = 0.5f;
            weights[(size_t(i) * rows + r) * 2 + 1] = float(i + 1) / rounds;
        }
    }
    auto slot = [](const Plane& plane) {
        shelf::runtime::WeightSlot w;
        w.codes = plane.tiles.data();
        w.exl3_suh = plane.suh.data();
        w.exl3_svh = plane.svh.data();
        w.rows = plane.n;
        w.cols = plane.k;
        w.exl3_ka = plane.bits;
        w.experts = 1;
        return w;
    };
    auto* device_input = mem.copy(x);
    auto* device_ids = mem.copy(ids);
    auto* device_rows = mem.copy(rows_of);
    auto* device_weights = mem.copy(weights);
    auto* map = mem.copy(std::vector<int32_t>{0, -1});
    auto* hot = mem.copy(U16(size_t(rows) * h, 0));
    auto* out = mem.copy(U16(size_t(rounds) * rows * h, 0));
    if (!device_input || !device_ids || !device_rows || !device_weights || !map || !hot || !out)
        return false;
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess)
        return false;
    shelf::execution::CpuMoe engine(4);
    bool ok = engine.initialize(h).ok();
    std::vector<uint16_t> expected(size_t(rounds) * rows * h);
    for (unsigned i = 0; ok && i < rounds; ++i) {
        const float* w = device_weights + size_t(i) * 2 * rows;
        ok = engine.begin(rows, 2, 2, h, device_input, h, device_ids, w, map, stream).ok();
        if (!ok)
            break;
        engine.submit(slot(gate), slot(up), slot(down));
        ok = engine.finish(stream).ok() &&
             shelf::kernel::launch_moe_combine(
                 reinterpret_cast<shelf::bf16_t*>(out + size_t(i) * rows * h),
                 reinterpret_cast<const shelf::bf16_t*>(hot), w, device_rows, nullptr, nullptr, rows, 2,
                 h, h, h, 0, true, stream, false, engine.output(), device_ids, map) == hipSuccess;
        for (size_t j = 0; ok && j < size_t(rows) * h; ++j)
            expected[size_t(i) * rows * h + j] = shelf::f32_to_bf16_rne(engine.output()[j]);
    }
    U16 actual(expected.size());
    ok = ok && hipStreamSynchronize(stream) == hipSuccess &&
         hipMemcpy(actual.data(), out, actual.size() * 2, hipMemcpyDeviceToHost) == hipSuccess;
    unsigned diff = 0;
    for (size_t j = 0; ok && j < actual.size(); ++j)
        diff += actual[j] != expected[j];
    std::printf("combine %ubit B=%u rounds=%u mismatches=%u/%zu\n", gate.bits, rows, rounds, diff,
                actual.size());
    ok = engine.shutdown().ok() && ok;
    (void)hipStreamDestroy(stream);
    return ok && diff == 0;
}

bool run(bool gpu, unsigned bits, unsigned rows) {
    std::mt19937 rng(1984 + bits + rows);
    Plane gate(128, 256, bits, rng), up(128, 256, bits, rng), down(256, 128, bits, rng);
    U16 x(rows * 256), g, u, y;
    for (auto& a : x)
        a = shelf::f32_to_bf16_rne((int(rng() % 513) - 256) / 128.f);
    auto projection = [&](const Plane& p, const U16& in, U16& out) {
        if (gpu)
            return gpu_project(p, in, rows, out);
        out = p.reference(in, rows);
        return true;
    };
    if (!projection(gate, x, g) || !projection(up, x, u))
        return false;
    for (size_t j = 0; j < g.size(); ++j)
        g[j] = shelf::f32_to_bf16_rne((unpack(g[j]) / (1.f + std::exp(-unpack(g[j])))) * unpack(u[j]));
    if (!projection(down, g, y))
        return false;
    std::vector<Route> routes;
    for (unsigned i = 0; i < rows; ++i)
        routes.push_back({0, i, 1.f});
    std::vector<float> output(x.size());
    Engine engine(4);
    if (!engine
             .run({gate.view(), up.view(), down.view()}, 1, routes.data(), rows, x.data(), rows,
                  output.data())
             .ok())
        return false;
    unsigned diff = 0;
    for (size_t i = 0; i < y.size(); ++i)
        if (output[i] != unpack(y[i]))
            ++diff;
    std::printf("%s %ubit B=%u mismatches=%u/%zu\n", gpu ? "GPU" : "scalar", bits, rows, diff, y.size());
    return diff == 0 && (!gpu || (check_route_transfer(gate, up, down, x, y, rows) &&
                                  check_combine_rounds(gate, up, down, x, rows)));
}
}
int main(int argc, char**) {
    bool ok = true;
    for (unsigned bits : {3u, 4u})
        for (unsigned rows : {1u, 8u})
            ok = run(argc > 1, bits, rows) && ok;
    return ok ? 0 : 1;
}
