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
            (void)hipFree(p);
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
    const unsigned tile = shelf::kernel::kExl3W16A16RowTile;
    const unsigned groups = (rows + tile - 1) / tile;
    std::vector<uint32_t> group_rows(groups, tile);
    group_rows.back() = rows - (groups - 1) * tile;
    args.group_expert = mem.copy(std::vector<uint32_t>(groups, 0));
    args.group_rows = mem.copy(group_rows);
    args.group_count = mem.copy(std::vector<uint32_t>{groups});
    args.group_capacity = groups;
    return shelf::kernel::launch_gemm_exl3_int8_grouped(args, nullptr) == hipSuccess &&
           hipMemcpy(y.data(), args.output, y.size() * 2, hipMemcpyDeviceToHost) == hipSuccess;
}

shelf::runtime::WeightSlot weight_slot(const Plane& plane, const U16& tiles, const U16& suh, const U16& svh,
                                      unsigned experts) {
    shelf::runtime::WeightSlot w;
    w.codes = tiles.data();
    w.exl3_suh = suh.data();
    w.exl3_svh = svh.data();
    w.rows = plane.n;
    w.cols = plane.k;
    w.exl3_ka = plane.bits;
    w.experts = experts;
    return w;
}

shelf::runtime::WeightSlot weight_slot(const Plane& plane) {
    return weight_slot(plane, plane.tiles, plane.suh, plane.svh, 1);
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
    auto* device_input = mem.copy(x);
    auto* device_ids = mem.copy(ids);
    auto* device_weights = mem.copy(weights);
    shelf::execution::CpuMoe engine(4);
    if (!engine.initialize(gate.k).ok())
        return false;
    auto job = engine.job(weight_slot(gate), weight_slot(up), weight_slot(down));
    if (!job.ok())
        return false;
    for (unsigned cold : {0u, 1u}) {
        std::vector<int32_t> locations(2, 0);
        locations[cold] = -1;
        auto* map = mem.copy(locations);
        if (!map || !device_input || !device_ids || !device_weights ||
            !engine.publish(job.value(), false, rows, 2, 2, gate.k, device_input, gate.k, device_ids,
                            device_weights, map, nullptr)
                 .ok() ||
            !engine.wait(nullptr).ok() || hipStreamSynchronize(nullptr) != hipSuccess)
            return false;
        for (size_t i = 0; i < expected.size(); ++i)
            if (engine.output()[i] != weights[cold] * unpack(expected[i]))
                return false;
    }
    // 層の途中（publish 後、wait 投入前）で失敗しても次の要求のバッファを保護する。
    auto* invalid_ids = mem.copy(std::vector<int32_t>(2 * rows, 2));
    auto* empty_map = mem.copy(std::vector<int32_t>{0, 1});
    if (!engine.publish(job.value(), false, rows, 2, 2, gate.k, device_input, gate.k, device_ids,
                        device_weights, empty_map, nullptr).ok() || !engine.drain(nullptr).ok() ||
        !std::all_of(engine.output(), engine.output() + expected.size(), [](float x) { return x == 0.f; }))
        return false;
    hipStream_t stream = nullptr;
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    auto* map = mem.copy(std::vector<int32_t>{0, -1});
    if (hipStreamCreate(&stream) != hipSuccess) return false;
    bool ok = hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) == hipSuccess;
    for (auto* routes : {invalid_ids, device_ids}) {
        ok = ok && engine.publish(job.value(), true, rows, 2, 2, gate.k, device_input, gate.k, routes,
                                  device_weights, map, stream).ok() && engine.wait(stream).ok();
    }
    ok = hipStreamEndCapture(stream, &graph) == hipSuccess && ok;
    ok = ok && hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess &&
         hipGraphLaunch(exec, stream) == hipSuccess && hipStreamSynchronize(stream) == hipSuccess &&
         !engine.status().ok() &&
         std::all_of(engine.output(), engine.output() + expected.size(), [](float x) { return x == 0.f; });
    ok = engine.shutdown().code() == shelf::Status::Code::invalid_state && ok;
    if (exec) ok = hipGraphExecDestroy(exec) == hipSuccess && ok;
    if (graph) ok = hipGraphDestroy(graph) == hipSuccess && ok;
    return hipStreamDestroy(stream) == hipSuccess && ok;
}

// split モード: ルート数の多いホスト expert を GPU へ回し、CPU は残りだけを計算する。
// GPU 担当のグループ行数は残り、CPU 担当は 0 になり、combine 用スロット表は GPU 担当を 0 にする。
bool check_split(const Plane& gate, const Plane& up, const Plane& down, const U16& x, const U16& expected,
                 unsigned rows) {
    GpuBuffers mem;
    auto twice = [](const U16& v) {
        U16 out(v);
        out.insert(out.end(), v.begin(), v.end());
        return out;
    };
    const U16 gt = twice(gate.tiles), gs = twice(gate.suh), gv = twice(gate.svh);
    const U16 ut = twice(up.tiles), us = twice(up.suh), uv = twice(up.svh);
    const U16 dt = twice(down.tiles), ds = twice(down.suh), dv = twice(down.svh);
    std::vector<int32_t> ids(2 * rows);
    std::vector<float> weights(2 * rows);
    for (unsigned r = 0; r < rows; ++r) {
        ids[2 * r] = 0;
        ids[2 * r + 1] = 1;
        weights[2 * r] = 0.25f;
        weights[2 * r + 1] = 0.75f;
    }
    auto* device_input = mem.copy(x);
    auto* device_ids = mem.copy(ids);
    auto* device_weights = mem.copy(weights);
    auto* map = mem.copy(std::vector<int32_t>{-1, -2});
    auto* miss_slot = mem.copy(std::vector<uint32_t>{0, 1});
    auto* miss_rows = mem.copy(std::vector<uint32_t>{rows, rows});
    auto* miss_count = mem.copy(std::vector<uint32_t>{2});
    if (!device_input || !device_ids || !device_weights || !map || !miss_slot || !miss_rows || !miss_count)
        return false;
    shelf::execution::CpuMoe engine(4);
    engine.set_split_policy(0.5f, 1);
    if (!engine.initialize(gate.k).ok())
        return false;
    auto job = engine.job(weight_slot(gate, gt, gs, gv, 2), weight_slot(up, ut, us, uv, 2),
                          weight_slot(down, dt, ds, dv, 2));
    if (!job.ok() ||
        !engine.publish(job.value(), true, rows, 2, 2, gate.k, device_input, gate.k, device_ids,
                        device_weights, map, nullptr)
             .ok() ||
        !engine.split(miss_slot, miss_rows, miss_count, map, 2, nullptr).ok() || !engine.wait(nullptr).ok() ||
        hipStreamSynchronize(nullptr) != hipSuccess)
        return false;
    std::vector<uint32_t> rows_after(2);
    std::vector<int32_t> slots_after(2);
    if (hipMemcpy(rows_after.data(), miss_rows, 8, hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(slots_after.data(), engine.split_slots(), 8, hipMemcpyDeviceToHost) != hipSuccess)
        return false;
    unsigned diff = 0;
    for (size_t i = 0; i < expected.size(); ++i)
        diff += engine.output()[i] != 0.75f * unpack(expected[i]);
    std::printf("split %ubit B=%u rows=[%u,%u] slots=[%d,%d] mismatches=%u/%zu\n", gate.bits, rows,
                rows_after[0], rows_after[1], slots_after[0], slots_after[1], diff, expected.size());
    if (diff || rows_after[0] != rows || rows_after[1] || slots_after[0] || slots_after[1] != -2)
        return false;
    for (unsigned all_gpu : {0u, 1u}) {
        engine.set_split_policy(float(all_gpu), 1);
        std::fill(rows_after.begin(), rows_after.end(), rows);
        if (hipMemcpy(miss_rows, rows_after.data(), 8, hipMemcpyHostToDevice) != hipSuccess ||
            !engine.publish(job.value(), true, rows, 2, 2, gate.k, device_input, gate.k, device_ids,
                            device_weights, map, nullptr).ok() ||
            !engine.split(miss_slot, miss_rows, miss_count, map, 2, nullptr).ok() ||
            !engine.wait(nullptr).ok() || hipStreamSynchronize(nullptr) != hipSuccess ||
            hipMemcpy(rows_after.data(), miss_rows, 8, hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(slots_after.data(), engine.split_slots(), 8, hipMemcpyDeviceToHost) != hipSuccess)
            return false;
        for (size_t i = 0; i < expected.size(); ++i)
            if (engine.output()[i] != (all_gpu ? 0.f : unpack(expected[i]))) return false;
        for (int e = 0; e < 2; ++e)
            if (rows_after[e] != (all_gpu ? rows : 0) || slots_after[e] != (all_gpu ? 0 : -1-e))
                return false;
    }
    return engine.shutdown().ok();
}

// The GPU combine reads the CPU output through the mapped host pointer. Every round rewrites
// that buffer with new weights, so a stale GPU cache line shows up as a mismatch.
bool check_combine_rounds(const Plane& gate, const Plane& up, const Plane& down, const U16& x,
                          const U16& reference, unsigned rows) {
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
    auto job = engine.job(weight_slot(gate), weight_slot(up), weight_slot(down));
    ok = ok && job.ok();
    std::vector<uint16_t> expected(size_t(rounds) * rows * h);
    ok = ok && hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) == hipSuccess;
    for (unsigned i = 0; ok && i < rounds; ++i) {
        const float* w = device_weights + size_t(i) * 2 * rows;
        ok = engine.publish(job.value(), false, rows, 2, 2, h, device_input, h, device_ids, w, map, stream)
                 .ok();
        if (!ok)
            break;
        ok = engine.wait(stream).ok() &&
             shelf::kernel::launch_moe_combine(
                 reinterpret_cast<shelf::bf16_t*>(out + size_t(i) * rows * h),
                 reinterpret_cast<const shelf::bf16_t*>(hot), w, device_rows, nullptr, nullptr, rows, 2,
                 h, h, h, 0, true, stream, false, engine.output(), device_ids, map) == hipSuccess;
        for (size_t j = 0; ok && j < size_t(rows) * h; ++j)
            expected[size_t(i) * rows * h + j] = shelf::f32_to_bf16_rne(unpack(reference[j]) * (float(i + 1) / rounds));
    }
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    ok = hipStreamEndCapture(stream, &graph) == hipSuccess && ok;
    if (ok) ok = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess;
    U16 actual(expected.size());
    unsigned diff = 0;
    for (unsigned replay = 0; ok && replay < 2; ++replay) {
        if (replay == 1) {
            for (auto& weight : weights) weight = -weight;
            ok = hipMemcpy(device_weights, weights.data(), weights.size() * sizeof(float),
                           hipMemcpyHostToDevice) == hipSuccess;
        }
        ok = ok && hipGraphLaunch(exec, stream) == hipSuccess && hipStreamSynchronize(stream) == hipSuccess &&
             hipMemcpy(actual.data(), out, actual.size() * 2, hipMemcpyDeviceToHost) == hipSuccess;
        for (size_t j = 0; ok && j < actual.size(); ++j) {
            const float value = unpack(expected[j]);
            diff += unpack(actual[j]) != (replay == 0 ? value : -value);
        }
    }
    // 最後の再生は呼び出し側で同期せず、shutdown がワーカーを維持したまま完了させる。
    ok = ok && hipGraphLaunch(exec, stream) == hipSuccess;
    std::printf("combine %ubit B=%u rounds=%u mismatches=%u/%zu\n", gate.bits, rows, rounds, diff,
                actual.size());
    ok = engine.shutdown().ok() && ok;
    if (exec) ok = hipGraphExecDestroy(exec) == hipSuccess && ok;
    if (graph) ok = hipGraphDestroy(graph) == hipSuccess && ok;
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
    return diff == 0 && (!gpu || rows > 37 || (check_route_transfer(gate, up, down, x, y, rows) &&
                                  check_split(gate, up, down, x, y, rows) &&
                                  check_combine_rounds(gate, up, down, x, y, rows)));
}
}
int main(int argc, char**) {
    bool ok = true;
    for (unsigned bits : {3u, 4u})
        for (unsigned rows : {1u, 2u, 3u, 7u, 8u, 16u, 37u, 127u, 128u, 129u, 512u, 2048u})
            ok = run(argc > 1, bits, rows) && ok;
    return ok ? 0 : 1;
}
