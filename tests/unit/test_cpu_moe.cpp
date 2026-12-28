#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <random>
#include <shelf/core/memory/types.h>
#include <shelf/inference/execution/cpu_moe.h>
#include <shelf/inference/execution/moe_dispatch.h>
#include <shelf/kernels/cpu/moe.h>
#include <shelf/kernels/fused/exl3/decode.h>
#include <shelf/kernels/fused/exl3/grouped.h>
#include <shelf/kernels/fused/moe/combine.h>
#include <shelf/kernels/optimized/elementwise.h>
#include <shelf/models/hy4_flash/kernels/linear.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/weights/pinned_host_arena.h>
#include <cstdlib>
#include <cstring>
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
    U16 reference(const U16& input, unsigned rows, bool hy4 = false) const {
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
                    v = std::nearbyint(hy4 && scale ? v / scale : v * inv);
                for (unsigned i = 0; i < n; ++i) {
                    int dot = 0;
                    for (unsigned t = 0; t < 128; ++t)
                        dot += int(a[t]) * int(q[i * k + j + t]);
                    y[i] = std::fma(float(dot), scale, y[i]);
                }
            }
            if (hy4)
                for (float& v : y)
                    v *= exl3::kExl3Int8GridStep;
            for (unsigned i = 0; i < n; i += 128)
                rotate(y.data() + i);
            for (unsigned i = 0; i < n; ++i)
                output[r * n + i] = shelf::f32_to_bf16_rne(
                    y[i] * (hy4 ? 0.08838834764831845f : exl3::kExl3Int8GridStep * 0.08838834764831845f) * half(svh[i]));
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
    shelf::runtime::WeightSlot w{};
    w.format = shelf::quantization::WeightFormat::Exl3Mul24;
    w.compute = shelf::quantization::ComputePolicy::Int8AccumI32;
    w.payload.exl3.codes = tiles.data();
    w.payload.exl3.suh = suh.data();
    w.payload.exl3.svh = svh.data();
    w.rows = plane.n;
    w.cols = plane.k;
    w.payload.exl3.ka = plane.bits;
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

bool check_hy4_swiglu(bool gpu, unsigned bits, unsigned rows) {
    std::mt19937 rng(4042 + bits + rows);
    Plane gate(1536, 1536, bits, rng), up(1536, 1536, bits, rng), down(1536, 1536, bits, rng);
    for (auto& s : gate.svh)
        s = std::bit_cast<uint16_t>(_Float16(half(s) * 16.f));
    for (auto& s : up.svh)
        s = std::bit_cast<uint16_t>(_Float16(half(s) * 16.f));
    U16 x(rows * 1536), g, u, y;
    for (auto& a : x)
        a = shelf::f32_to_bf16_rne((int(rng() % 513) - 256) / 64.f);
    if (gpu) {
        GpuBuffers mem;
        std::vector<Hy4ExpertProjection> planes;
        for (const Plane* p : {&gate, &up, &down})
            planes.push_back({mem.copy(p->suh), mem.copy(p->svh),
                              reinterpret_cast<const uint32_t*>(mem.copy(p->canonical)), bits, 1536, 1536});
        std::vector<Hy4Route> picks(rows);
        std::vector<Hy4ExpertBatch> batches;
        for (unsigned r = 0; r < rows; ++r) {
            picks[r] = {int(r), 0, 1.f};
            if (r % 16 == 0)
                batches.push_back({int(r), int(std::min(16u, rows - r))});
        }
        y.resize(x.size());
        auto* dev_y = mem.copy(y);
        auto* codes = mem.copy(std::vector<int8_t>(x.size() * 2));
        auto* scales = mem.copy(std::vector<float>(size_t(rows) * 24));
        auto* partial = mem.copy(std::vector<float>(x.size() * 2));
        if (shelf_hy4_expert_decode(mem.copy(x), mem.copy(planes), mem.copy(picks),
                                    mem.copy(std::vector<int>{int(rows)}), rows, 1536, codes, scales,
                                    partial, dev_y, nullptr, mem.copy(batches),
                                    mem.copy(std::vector<int>{int(batches.size())}), rows > 6, false) != hipSuccess ||
            hipMemcpy(y.data(), dev_y, y.size() * sizeof(uint16_t), hipMemcpyDeviceToHost) != hipSuccess)
            return false;
    } else {
        g = gate.reference(x, rows, true);
        u = up.reference(x, rows, true);
        bool hit_limit = false;
        for (size_t j = 0; j < g.size(); ++j) {
            const float gf = unpack(g[j]);
            const float uf = unpack(u[j]);
            hit_limit |= gf > 10.f || std::abs(uf) > 10.f;
            const float gc = std::min(gf, 10.f);
            const float uc = std::clamp(uf, -10.f, 10.f);
            const float silu = unpack(shelf::f32_to_bf16_rne(gc / (1.f + std::exp(-gc))));
            g[j] = shelf::f32_to_bf16_rne(silu * uc);
        }
        if (!hit_limit)
            return false;
        y = down.reference(g, rows, true);
    }
    std::vector<Route> routes;
    for (unsigned i = 0; i < rows; ++i)
        routes.push_back({0, i, 3.998f / 16.f});
    std::vector<float> output(x.size());
    Engine engine(4);
    if (!engine
             .run({gate.view(), up.view(), down.view()}, 1, routes.data(), rows, x.data(), rows,
                  output.data(), 10.f)
             .ok())
        return false;
    unsigned diff = 0;
    for (size_t i = 0; i < y.size(); ++i)
        if (output[i] != (3.998f / 16.f) * unpack(y[i]))
            ++diff;
    std::printf("Hy4 %s %ubit B=%u mismatches=%u/%zu\n", gpu ? "GPU" : "scalar", bits, rows, diff,
                y.size());
    if (diff != 0)
        return false;
    if (!gpu || rows > 37)
        return true;
    GpuBuffers mem;
    const unsigned top_k = 16;
    const unsigned experts = 512;
    const unsigned hot = 511;
    const unsigned cold = 1;
    std::vector<int32_t> owners(experts, 0);
    owners[hot] = -1;
    std::vector<int32_t> ids(rows * top_k);
    std::vector<float> weights(rows * top_k, 3.998f / 16.f);
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned k = 0; k < top_k; ++k)
            ids[r * top_k + k] = k == top_k - 1 ? int32_t(hot) : int32_t(k);
    auto* dev_in = mem.copy(x);
    auto* dev_ids = mem.copy(ids);
    auto* dev_w = mem.copy(weights);
    auto* dev_owners = mem.copy(owners);
    shelf::execution::CpuMoe runtime(4);
    runtime.set_split_policy(1.f, 32);
    if (!runtime.initialize(1536, rows, top_k).ok())
        return false;
    auto job = runtime.job({gate.view(), up.view(), down.view()}, cold, 10.f);
    if (!job.ok())
        return false;
    const bool split_mode = rows > shelf::execution::CpuMoe::decode_rows;
    if (!dev_in || !dev_ids || !dev_w || !dev_owners ||
        !runtime.publish(job.value(), split_mode, rows, top_k, experts, 1536, dev_in, 1536, dev_ids,
                         dev_w, dev_owners, nullptr)
             .ok())
        return false;
    if (split_mode) {
        if (!runtime.split(dev_owners, experts, nullptr).ok())
            return false;
        std::vector<int32_t> split_host(experts);
        if (hipMemcpyDtoH(split_host.data(),
                          const_cast<int32_t*>(runtime.split_slots()),
                          experts * sizeof(int32_t)) != hipSuccess)
            return false;
        if (split_host[hot] != 0 || split_host[0] != 0)
            return false;
    }
    if (!runtime.wait(nullptr).ok() || hipStreamSynchronize(nullptr) != hipSuccess ||
        !runtime.drain(nullptr).ok() || !runtime.status().ok())
        return false;
    unsigned bell_diff = 0;
    if (!split_mode) {
        for (size_t i = 0; i < y.size(); ++i)
            bell_diff += runtime.weighted_picks()[((i / 1536) * top_k + top_k - 1) * 1536 + i % 1536] !=
                         shelf::f32_to_bf16_rne((3.998f / 16.f) * unpack(y[i]));
    }
    return runtime.shutdown().ok() && bell_diff == 0;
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
bool check_hy4_prefill_nmajor() {
    std::mt19937 rng(777);
    const unsigned rows = 64, experts = 4, capacity = rows * 2, width = 1536;
    std::vector<Plane> gs, us, ds;
    for (unsigned e = 0; e < experts; ++e) {
        gs.emplace_back(width, width, 4u, rng);
        us.emplace_back(width, width, 4u, rng);
        ds.emplace_back(width, width, 4u, rng);
    }
    U16 latent(rows * width);
    for (auto& v : latent) v = shelf::f32_to_bf16_rne((int(rng() % 257) - 128) / 128.f);
    std::vector<Hy4Route> routes;
    std::vector<Hy4ExpertBatch> batches;
    for (unsigned e = 0; e < experts; ++e) {
        int first = int(routes.size());
        int cnt = rows / 2;
        for (int i = 0; i < cnt; ++i) routes.push_back({(int(e) * 7 + i) % int(rows), int(e), 1.0f});
        batches.push_back({first, cnt});
    }
    const int total = int(routes.size()), nb = int(batches.size());
    GpuBuffers mem;
    auto upload_mats = [&](bool nm) {
        std::vector<Hy4ExpertProjection> host_m(experts * 3);
        for (unsigned e = 0; e < experts; ++e) {
            const Plane* ps[3] = {&gs[e], &us[e], &ds[e]};
            for (int k = 0; k < 3; ++k) {
                host_m[e * 3 + k] = {mem.copy(ps[k]->suh), mem.copy(ps[k]->svh),
                                     reinterpret_cast<const uint32_t*>(mem.copy(nm ? ps[k]->tiles : ps[k]->canonical)),
                                     4u, int(width), int(width)};
            }
        }
        return mem.copy(host_m);
    };
    auto* dev_lat = mem.copy(latent);
    auto* dev_r = mem.copy(routes);
    auto* dev_b = mem.copy(batches);
    auto* dev_cnt = mem.copy(std::vector<int>{total});
    auto* dev_nb = mem.copy(std::vector<int>{nb});
    auto* dev_mk = upload_mats(false);
    auto* dev_mn = upload_mats(true);
    int8_t* codes = nullptr;
    float* scales = nullptr;
    float* partial = nullptr;
    uint16_t *out_k = nullptr, *out_n = nullptr;
    if (hipMalloc(&codes, size_t(capacity) * 2 * width) != hipSuccess ||
        hipMalloc(&scales, size_t(capacity) * 2 * 12 * sizeof(float)) != hipSuccess ||
        hipMalloc(&partial, size_t(capacity) * 2 * width * sizeof(float)) != hipSuccess ||
        hipMalloc(&out_k, size_t(capacity) * width * 2) != hipSuccess ||
        hipMalloc(&out_n, size_t(capacity) * width * 2) != hipSuccess)
        return false;
    bool ok = shelf_hy4_expert_decode(dev_lat, dev_mk, dev_r, dev_cnt, capacity, width, codes, scales, partial,
                                      out_k, nullptr, dev_b, dev_nb, true, false) == hipSuccess &&
              shelf_hy4_expert_decode(dev_lat, dev_mn, dev_r, dev_cnt, capacity, width, codes, scales, partial,
                                      out_n, nullptr, dev_b, dev_nb, true, true) == hipSuccess &&
              hipStreamSynchronize(nullptr) == hipSuccess;
    U16 hk(total * width), hn(total * width);
    ok = ok && hipMemcpy(hk.data(), out_k, hk.size() * 2, hipMemcpyDeviceToHost) == hipSuccess &&
         hipMemcpy(hn.data(), out_n, hn.size() * 2, hipMemcpyDeviceToHost) == hipSuccess;
    unsigned diff = 0;
    for (size_t i = 0; ok && i < hk.size(); ++i)
        diff += (hk[i] != hn[i]);
    std::printf("Hy4 prefill kmajor vs nmajor mismatches=%u/%zu\n", diff, hk.size());
    (void)hipFree(codes);
    (void)hipFree(scales);
    (void)hipFree(partial);
    (void)hipFree(out_k);
    (void)hipFree(out_n);
    return ok && diff == 0;
}

bool check_hy4_combine() {
    constexpr int rows = 3, width = 1536, top_k = 16;
    std::vector<int> ids(rows * top_k), owners(rows * top_k), offsets{0}, inverse(rows * top_k, -1);
    std::vector<Hy4Route> routes;
    U16 cold(rows * top_k * width, 0x7fc0), hot, expected(rows * width);
    for (int row = 0; row < rows; ++row) {
        for (int k = 0; k < top_k; ++k) {
            int pick = row * top_k + k;
            ids[pick] = pick;
            const bool on_cpu = row == 0 || (row == 2 && k % 3 == 1);
            owners[pick] = on_cpu ? -1 : 0;
            const float weight = (k + 1) / 34.f;
            if (!on_cpu) {
                inverse[pick] = int(routes.size());
                routes.push_back({row, pick, weight});
            }
            for (int c = 0; c < width; ++c) {
                const auto value = shelf::f32_to_bf16_rne(((c + 17 * k) % 43 - 21) / 3.f);
                const auto term = shelf::f32_to_bf16_rne(weight * unpack(value));
                if (on_cpu)
                    cold[pick * width + c] = term;
                else
                    hot.push_back(value);
                auto& sum = expected[row * width + c];
                sum = shelf::f32_to_bf16_rne(unpack(sum) + unpack(term));
            }
        }
        offsets.push_back(int(routes.size()));
    }
    GpuBuffers mem;
    auto* values = mem.copy(hot);
    auto* terms = mem.copy(cold);
    auto* out = mem.copy(U16(expected.size()));
    auto* dev_routes = mem.copy(routes);
    auto* dev_offsets = mem.copy(offsets);
    auto* dev_ids = mem.copy(ids);
    auto* dev_owners = mem.copy(owners);
    auto check = [&](const int* starts, const int* indices) {
        U16 actual(expected.size());
        return shelf_hy4_combine_cpu(values, dev_routes, terms, starts, indices, dev_ids, dev_owners,
                                     out, rows, nullptr) == hipSuccess &&
               hipMemcpy(actual.data(), out, actual.size() * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess &&
               actual == expected;
    };
    if (!check(dev_offsets, nullptr))
        return false;
    std::reverse(routes.begin(), routes.end());
    U16 grouped(hot.size());
    std::vector<int> undo(routes.size());
    for (size_t j = 0; j < routes.size(); ++j) {
        undo[j] = int(routes.size() - 1 - j);
        std::copy_n(hot.data() + j * width, width, grouped.data() + undo[j] * width);
    }
    for (int& j : inverse)
        if (j >= 0) j = undo[j];
    values = mem.copy(grouped);
    dev_routes = mem.copy(routes);
    return check(dev_offsets, mem.copy(undo)) && check(nullptr, mem.copy(inverse));
}

bool check_hy4_multi_expert_split() {
    std::mt19937 rng(9001);
    const unsigned rows = 512, experts = 12, top_k = 4, width = 1536;
    const unsigned hot = 4, cold = experts - hot;
    std::vector<Plane> gs, us, ds;
    for (unsigned e = 0; e < experts; ++e) {
        gs.emplace_back(width, width, 4u, rng);
        us.emplace_back(width, width, 4u, rng);
        ds.emplace_back(width, width, 4u, rng);
        for (auto& s : gs.back().svh)
            s = std::bit_cast<uint16_t>(_Float16(half(s) * 4.f));
        for (auto& s : us.back().svh)
            s = std::bit_cast<uint16_t>(_Float16(half(s) * 4.f));
    }
    U16 latent(rows * width);
    for (auto& v : latent)
        v = shelf::f32_to_bf16_rne((int(rng() % 257) - 128) / 128.f);

    // 非一様なルート分布（1 行・少数行・32 行超のバッチが混在する状態）を作る。
    std::vector<Hy4Route> picks;
    std::vector<Route> all_routes, cpu_only_routes;
    for (unsigned r = 0; r < rows; ++r) {
        int chosen[top_k];
        for (unsigned k = 0; k < top_k; ++k) {
            int e = int((r % 3 == 0 && k == 0) ? 4 : (r * 5 + k * 3 + (rng() % 3)) % experts);
            while (std::find(chosen, chosen + k, e) != chosen + k)
                e = (e + 1) % int(experts);
            chosen[k] = e;
            float w = (k + 1) * (3.998f / 10.f);
            picks.push_back({int(r), e, w});
            all_routes.push_back({unsigned(e), r, w});
            if (e >= int(hot))
                cpu_only_routes.push_back({unsigned(e - hot), r, w});
        }
    }
    auto sort_routes = [](std::vector<Route>& vec) {
        std::sort(vec.begin(), vec.end(), [](const Route& a, const Route& b) {
            return a.expert != b.expert ? a.expert < b.expert : a.token < b.token;
        });
    };
    sort_routes(all_routes);
    sort_routes(cpu_only_routes);

    // 1) CPU Engine で全 12 expert を実行した基準出力（exact Hy4 SwiGLU limit 10.f）
    std::vector<U16> all_tiles(3), all_suh(3), all_svh(3);
    for (unsigned e = 0; e < experts; ++e) {
        const Plane* ps[3] = {&gs[e], &us[e], &ds[e]};
        for (int k = 0; k < 3; ++k) {
            all_tiles[k].insert(all_tiles[k].end(), ps[k]->tiles.begin(), ps[k]->tiles.end());
            all_suh[k].insert(all_suh[k].end(), ps[k]->suh.begin(), ps[k]->suh.end());
            all_svh[k].insert(all_svh[k].end(), ps[k]->svh.begin(), ps[k]->svh.end());
        }
    }
    auto make_mat = [&](int k, unsigned offset_experts) -> Matrix {
        return {all_tiles[k].data() + size_t(offset_experts) * width * width * 4 / 16,
                all_suh[k].data() + size_t(offset_experts) * width,
                all_svh[k].data() + size_t(offset_experts) * width, width, width, 4u};
    };
    Engine engine(64);
    std::vector<float> ref_f32(rows * width);
    if (!engine.run({make_mat(0, 0), make_mat(1, 0), make_mat(2, 0)}, experts, all_routes.data(),
                    all_routes.size(), latent.data(), rows, ref_f32.data(), 10.f)
             .ok())
        return false;

    // 2) cold のみ CPU、hot のみ GPU で合成した場合と一致するか検証する。
    std::vector<float> cold_f32(rows * width), hot_cpu_f32(rows * width);
    std::vector<Route> hot_only_routes;
    for (const auto& ar : all_routes)
        if (ar.expert < hot)
            hot_only_routes.push_back(ar);
    if (!engine.run({make_mat(0, hot), make_mat(1, hot), make_mat(2, hot)}, cold, cpu_only_routes.data(),
                    cpu_only_routes.size(), latent.data(), rows, cold_f32.data(), 10.f)
             .ok() ||
        !engine.run({make_mat(0, 0), make_mat(1, 0), make_mat(2, 0)}, hot, hot_only_routes.data(),
                    hot_only_routes.size(), latent.data(), rows, hot_cpu_f32.data(), 10.f)
             .ok())
        return false;
    std::vector<Hy4Route> gpu_routes;
    std::vector<Hy4ExpertBatch> gpu_batches, gpu_batches_dec;
    for (unsigned e = 0; e < hot; ++e) {
        int first = int(gpu_routes.size());
        for (const auto& ar : all_routes)
            if (ar.expert == e)
                gpu_routes.push_back({int(ar.token), int(e), ar.weight});
        int cnt = int(gpu_routes.size()) - first;
        for (int i = 0; i < cnt; i += 32)
            gpu_batches.push_back({first + i, std::min(32, cnt - i)});
        for (int i = 0; i < cnt; i += 16)
            gpu_batches_dec.push_back({first + i, std::min(16, cnt - i)});
    }
    GpuBuffers mem;
    auto upload = [&](bool nm) {
        std::vector<Hy4ExpertProjection> host_m(hot * 3);
        for (unsigned e = 0; e < hot; ++e) {
            const Plane* ps[3] = {&gs[e], &us[e], &ds[e]};
            for (int k = 0; k < 3; ++k)
                host_m[e * 3 + k] = {mem.copy(ps[k]->suh), mem.copy(ps[k]->svh),
                                     reinterpret_cast<const uint32_t*>(mem.copy(nm ? ps[k]->tiles : ps[k]->canonical)),
                                     4u, int(width), int(width)};
        }
        return mem.copy(host_m);
    };
    const int cap = rows * top_k;
    int8_t* codes = nullptr;
    float* scales = nullptr;
    float* partial = nullptr;
    uint16_t* gpu_vals = nullptr;
    uint16_t* gpu_vals_km = nullptr;
    uint16_t* gpu_vals_dec = nullptr;
    if (hipMalloc(&codes, size_t(cap) * 2 * width) != hipSuccess ||
        hipMalloc(&scales, size_t(cap) * 2 * 12 * sizeof(float)) != hipSuccess ||
        hipMalloc(&partial, size_t(cap) * 2 * width * sizeof(float)) != hipSuccess ||
        hipMalloc(&gpu_vals, size_t(cap) * width * 2) != hipSuccess ||
        hipMalloc(&gpu_vals_km, size_t(cap) * width * 2) != hipSuccess ||
        hipMalloc(&gpu_vals_dec, size_t(cap) * width * 2) != hipSuccess)
        return false;
    auto* dev_lat = mem.copy(latent);
    auto* dev_mn = upload(true);
    auto* dev_mk = upload(false);
    auto* dev_r = mem.copy(gpu_routes);
    auto* dev_b = mem.copy(gpu_batches);
    auto* dev_b_dec = mem.copy(gpu_batches_dec);
    auto* dev_cnt = mem.copy(std::vector<int>{int(gpu_routes.size())});
    auto* dev_nb = mem.copy(std::vector<int>{int(gpu_batches.size())});
    auto* dev_nb_dec = mem.copy(std::vector<int>{int(gpu_batches_dec.size())});
    bool ok = shelf_hy4_expert_decode(dev_lat, dev_mn, dev_r, dev_cnt, cap, width, codes, scales, partial,
                                      gpu_vals, nullptr, dev_b, dev_nb, true, true) == hipSuccess &&
              shelf_hy4_expert_decode(dev_lat, dev_mk, dev_r, dev_cnt, cap, width, codes, scales, partial,
                                      gpu_vals_km, nullptr, dev_b, dev_nb, true, false) == hipSuccess &&
              shelf_hy4_expert_decode(dev_lat, dev_mk, dev_r, dev_cnt, cap, width, codes, scales, partial,
                                      gpu_vals_dec, nullptr, dev_b_dec, dev_nb_dec, false, false) == hipSuccess &&
              hipStreamSynchronize(nullptr) == hipSuccess;
    U16 h_vals(gpu_routes.size() * width), h_km(gpu_routes.size() * width), h_dec(gpu_routes.size() * width);
    ok = ok && hipMemcpy(h_vals.data(), gpu_vals, h_vals.size() * 2, hipMemcpyDeviceToHost) == hipSuccess &&
         hipMemcpy(h_km.data(), gpu_vals_km, h_km.size() * 2, hipMemcpyDeviceToHost) == hipSuccess &&
         hipMemcpy(h_dec.data(), gpu_vals_dec, h_dec.size() * 2, hipMemcpyDeviceToHost) == hipSuccess;
    (void)hipFree(codes);
    (void)hipFree(scales);
    (void)hipFree(partial);
    (void)hipFree(gpu_vals);
    (void)hipFree(gpu_vals_km);
    (void)hipFree(gpu_vals_dec);
    if (!ok)
        return false;
    size_t nm_vs_km = 0, km_vs_dec = 0;
    for (size_t i = 0; i < h_vals.size(); ++i) {
        nm_vs_km += (h_vals[i] != h_km[i]);
        km_vs_dec += (h_km[i] != h_dec[i]);
    }
    std::vector<float> comb_f32(rows * width, 0.f);
    for (size_t idx = 0; idx < gpu_routes.size(); ++idx) {
        const unsigned r = gpu_routes[idx].row;
        const float w = gpu_routes[idx].weight;
        for (unsigned c = 0; c < width; ++c)
            comb_f32[size_t(r) * width + c] += w * unpack(h_vals[idx * width + c]);
    }
    double max_err = 0.0, ss_ref = 0.0, ss_err = 0.0, cpu_split_err = 0.0;
    for (size_t i = 0; i < ref_f32.size(); ++i) {
        cpu_split_err = std::max(cpu_split_err, std::abs(double(hot_cpu_f32[i] + cold_f32[i]) - double(ref_f32[i])));
        const float combined = comb_f32[i] + cold_f32[i];
        const double d = std::abs(double(combined) - double(ref_f32[i]));
        max_err = std::max(max_err, d);
        ss_ref += double(ref_f32[i]) * ref_f32[i];
        ss_err += d * d;
    }
    const double rel_l2 = std::sqrt(ss_err / std::max(ss_ref, 1e-12));
    std::printf("Hy4 multi-expert split B=%u E=%u nm_vs_km=%zu km_vs_dec=%zu cpu_split_err=%.6g max_err=%.6g rel_l2=%.6g\n",
                rows, experts, nm_vs_km, km_vs_dec, cpu_split_err, max_err, rel_l2);
    return nm_vs_km == 0 && km_vs_dec == 0 && cpu_split_err < 1e-3 && rel_l2 < 5e-3;
}

bool check_gpu_host_weight_slot_mapping() {
    std::mt19937 rng(7301);
    constexpr unsigned rows = 64, n = 256, k = 1024, bits = 4;
    Plane plane(n, k, bits, rng);
    U16 input(rows * k);
    for (auto& value : input)
        value = shelf::f32_to_bf16_rne((int(rng() % 257) - 128) / 128.f);
    U16 expected;
    if (!gpu_project(plane, input, rows, expected)) return false;

    shelf::weights::PinnedHostArena arena;
    void* codes = nullptr;
    void* suh = nullptr;
    void* svh = nullptr;
    auto allocate = [&](const U16& values, void*& pointer) {
        return arena.allocate(values.size() * sizeof(uint16_t), &pointer, true).ok();
    };
    if (!allocate(plane.canonical, codes) || !allocate(plane.suh, suh) ||
        !allocate(plane.svh, svh))
        return false;
    std::memcpy(codes, plane.canonical.data(), plane.canonical.size() * sizeof(uint16_t));
    std::memcpy(suh, plane.suh.data(), plane.suh.size() * sizeof(uint16_t));
    std::memcpy(svh, plane.svh.data(), plane.svh.size() * sizeof(uint16_t));

    shelf::runtime::WeightSlot source = weight_slot(plane);
    source.residency = shelf::weights::ResidencyKind::CpuHostOnly;
    source.payload.exl3.codes = codes;
    source.payload.exl3.suh = suh;
    source.payload.exl3.svh = svh;
    source.payload.exl3.codes_batch_stride_bytes = plane.canonical.size() * sizeof(uint16_t);
    source.payload.exl3.suh_batch_stride_bytes = k * sizeof(uint16_t);
    source.payload.exl3.svh_batch_stride_bytes = n * sizeof(uint16_t);
    shelf::runtime::WeightSlot mapped;
    if (shelf::execution::make_gpu_weight_slot_for_launch(source, mapped) != hipSuccess ||
        source.payload.exl3.codes != codes || source.payload.exl3.suh != suh ||
        source.payload.exl3.svh != svh || mapped.payload.exl3.codes == nullptr ||
        mapped.payload.exl3.suh == nullptr || mapped.payload.exl3.svh == nullptr)
        return false;
    hipPointerAttribute_t attribute{};
    if (hipPointerGetAttributes(&attribute, mapped.payload.exl3.suh) != hipSuccess ||
        (attribute.type != hipMemoryTypeDevice && attribute.type != hipMemoryTypeHost) ||
        (attribute.devicePointer != mapped.payload.exl3.suh &&
         attribute.hostPointer != mapped.payload.exl3.suh))
        return false;

    GpuBuffers mem;
    auto* device_input = mem.copy(input);
    auto* device_output = mem.copy(U16(rows * n, 0));
    auto* device_codes = mem.copy(std::vector<uint8_t>(rows * k, 0));
    auto* device_scales = mem.copy(std::vector<float>(rows * (k / 128), 0));
    const unsigned tile = shelf::kernel::kExl3W16A16RowTile;
    const unsigned groups = (rows + tile - 1) / tile;
    std::vector<uint32_t> group_rows(groups, tile);
    group_rows.back() = rows - (groups - 1) * tile;
    auto* device_expert = mem.copy(std::vector<uint32_t>(groups, 0));
    auto* device_rows = mem.copy(group_rows);
    auto* device_count = mem.copy(std::vector<uint32_t>{groups});
    if (!device_input || !device_output || !device_codes || !device_scales ||
        !device_expert || !device_rows || !device_count)
        return false;
    if (shelf::kernel::launch_exl3_grouped_activate(
            device_input, mapped.payload.exl3.suh, device_codes, device_scales,
            device_expert, device_rows, device_count, nullptr, nullptr, rows, k, k,
            k * sizeof(uint16_t), nullptr) != hipSuccess)
        return false;

    shelf::kernel::Exl3GroupedArgs args;
    args.trellis = mapped.payload.exl3.codes;
    args.suh = mapped.payload.exl3.suh;
    args.svh = mapped.payload.exl3.svh;
    args.input = device_input;
    args.output = device_output;
    args.input_row_stride = k;
    args.output_row_stride = n;
    args.k = k;
    args.out_features = n;
    args.ka = bits;
    args.trellis_batch_stride = plane.canonical.size() * sizeof(uint16_t);
    args.suh_batch_stride = k * sizeof(uint16_t);
    args.svh_batch_stride = n * sizeof(uint16_t);
    args.group_expert = device_expert;
    args.group_rows = device_rows;
    args.group_count = device_count;
    args.group_capacity = groups;
    args.pre_rotated_codes = device_codes;
    args.pre_rotated_scales = device_scales;
    if (shelf::kernel::launch_gemm_exl3_int8_grouped(args, nullptr) != hipSuccess ||
        hipStreamSynchronize(nullptr) != hipSuccess)
        return false;
    U16 actual(rows * n);
    return hipMemcpy(actual.data(), device_output, actual.size() * sizeof(uint16_t),
                     hipMemcpyDeviceToHost) == hipSuccess && actual == expected;
}


bool check_two_matrix_rate7_isa_exact() {
    // NemoChonk-Nano dimensions: LD=768, H_local=2048, w1 rate_x2=6 (3.0bpw), w2 rate_x2=7 (3.5bpw)
    const unsigned h = 768, f = 2048, experts = 3, tokens = 4;
    auto fill_rand_u16 = [](size_t n, uint64_t seed) {
        std::vector<uint16_t> v(n);
        uint64_t s = seed;
        for (size_t i = 0; i < n; ++i) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            v[i] = uint16_t(s >> 48);
        }
        return v;
    };
    auto fill_sign_fp16 = [](size_t n, uint64_t seed) {
        std::vector<uint16_t> v(n);
        uint64_t s = seed;
        for (size_t i = 0; i < n; ++i) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            v[i] = ((s >> 63) ? 0xbc00u : 0x3c00u); // -1.0 or +1.0 fp16
        }
        return v;
    };
    const size_t w1_tiles_per = size_t(f) * h * 6 / 32;
    const size_t w2_tiles_per = size_t(h) * f * 7 / 32;
    auto w1_tiles = fill_rand_u16(experts * w1_tiles_per, 101);
    auto w2_tiles = fill_rand_u16(experts * w2_tiles_per, 202);
    auto w1_suh = fill_sign_fp16(experts * h, 303);
    auto w1_svh = fill_sign_fp16(experts * f, 404);
    auto w2_suh = fill_sign_fp16(experts * f, 505);
    auto w2_svh = fill_sign_fp16(experts * h, 606);
    std::vector<uint16_t> input(tokens * h);
    for (size_t i = 0; i < input.size(); ++i) {
        float val = float(int(i % 19) - 9) * 0.05f;
        uint32_t bits = std::bit_cast<uint32_t>(val);
        input[i] = uint16_t(bits >> 16);
    }
    shelf::cpu_moe::Matrix mw1{w1_tiles.data(), w1_suh.data(), w1_svh.data(), f, h, 3, 6};
    shelf::cpu_moe::Matrix mw2{w2_tiles.data(), w2_suh.data(), w2_svh.data(), h, f, 4, 7};
    std::vector<shelf::cpu_moe::Route> routes = {
        {0, 0, 0.35f, 0}, {0, 1, 0.25f, 0}, {0, 2, 0.15f, 0},
        {1, 0, 0.40f, 1}, {1, 3, 0.50f, 0},
        {2, 0, 0.25f, 2}, {2, 1, 0.75f, 1}, {2, 2, 0.85f, 1}, {2, 3, 0.50f, 1}
    };
    const char* saved = std::getenv("SHELF_CPU_MOE_ISA");
    std::string saved_str = saved ? saved : "";
    setenv("SHELF_CPU_MOE_ISA", "avx2", 1);
    shelf::cpu_moe::Engine eng_avx2(4, {0, 1, 2, 3});
    eng_avx2.warm_up();
    std::vector<float> out_avx2(tokens * h, 0.f);
    if (!eng_avx2.run_two_matrix(mw1, mw2, experts, routes.data(), routes.size(), input.data(), tokens, out_avx2.data(), 7.f).ok())
        return false;

    setenv("SHELF_CPU_MOE_ISA", "avx512", 1);
    shelf::cpu_moe::Engine eng_avx512(4, {8, 9, 10, 11});
    eng_avx512.warm_up();
    std::vector<float> out_avx512(tokens * h, 0.f), out_avx512_r2(tokens * h, 0.f);
    if (!eng_avx512.run_two_matrix(mw1, mw2, experts, routes.data(), routes.size(), input.data(), tokens, out_avx512.data(), 7.f).ok())
        return false;
    if (!eng_avx512.run_two_matrix(mw1, mw2, experts, routes.data(), routes.size(), input.data(), tokens, out_avx512_r2.data(), 7.f).ok())
        return false;

    if (saved) setenv("SHELF_CPU_MOE_ISA", saved_str.c_str(), 1); else unsetenv("SHELF_CPU_MOE_ISA");
    size_t mis_isa = 0, mis_det = 0;
    for (size_t i = 0; i < out_avx2.size(); ++i) {
        if (std::bit_cast<uint32_t>(out_avx2[i]) != std::bit_cast<uint32_t>(out_avx512[i])) ++mis_isa;
        if (std::bit_cast<uint32_t>(out_avx512[i]) != std::bit_cast<uint32_t>(out_avx512_r2[i])) ++mis_det;
    }
    std::printf("two_matrix rate6+rate7 isa(%s vs %s) mismatches=%zu/%zu det_mismatches=%zu/%zu\n",
                eng_avx512.isa_name(), eng_avx2.isa_name(), mis_isa, out_avx2.size(), mis_det, out_avx2.size());
    return mis_isa == 0 && mis_det == 0;
}

bool check_resolve_decode_split_mode() {
    using namespace shelf::cpu_moe;
    auto check = [](const char* label, DecodeSplitConfig c, int exp_mode, bool exp_warn, const char* exp_reason) -> bool {
        auto d = resolve_decode_split_mode(c);
        if (d.mode != exp_mode || d.warn_env != exp_warn || std::strcmp(d.reason, exp_reason) != 0) {
            std::printf("FAIL resolve_decode_split_mode(%s): got mode=%d warn=%d reason=%s, want mode=%d warn=%d reason=%s\n",
                        label, d.mode, d.warn_env ? 1 : 0, d.reason, exp_mode, exp_warn ? 1 : 0, exp_reason);
            return false;
        }
        return true;
    };
    bool ok = true;
    ok = check("explicit_cpu_overrides_all", {"cpu", "avx2", false, 4, false, true}, 0, false, "explicit_cpu") && ok;
    ok = check("explicit_0", {"0", nullptr, false, 4, false, true}, 0, false, "explicit_cpu") && ok;
    ok = check("explicit_gpu", {"gpu", "avx512", true, 16, true, false}, 1, false, "explicit_gpu") && ok;
    ok = check("explicit_1", {"1", nullptr, true, 16, true, false}, 1, false, "explicit_gpu") && ok;
    ok = check("auto_unset_avx512_16c", {nullptr, nullptr, true, 16, true, false}, 0, false, "auto_cpu_avx512") && ok;
    ok = check("auto_empty_avx512_12c", {"", nullptr, true, 12, true, false}, 0, false, "auto_cpu_avx512") && ok;
    ok = check("auto_str_avx512_16c", {"auto", "avx512", true, 16, true, false}, 0, false, "auto_cpu_avx512") && ok;
    ok = check("auto_low_phys_8c_on_warn", {nullptr, nullptr, true, 8, true, false}, 0, true, "auto_cpu_avx512_warn") && ok;
    ok = check("auto_low_phys_4c_on_warn", {"auto", nullptr, true, 4, true, false}, 0, true, "auto_cpu_avx512_warn") && ok;
    ok = check("auto_topo_unknown_on_warn", {"auto", nullptr, true, 16, false, false}, 0, true, "auto_cpu_avx512_warn") && ok;
    ok = check("auto_isa_avx2", {nullptr, "avx2", true, 16, true, false}, 1, false, "auto_gpu_isa_forced_avx2") && ok;
    ok = check("auto_no_avx512", {"auto", nullptr, false, 16, true, false}, 1, false, "auto_gpu_no_avx512") && ok;
    ok = check("auto_contention", {nullptr, nullptr, true, 16, true, true}, 1, false, "auto_gpu_contention_guard") && ok;
    ok = check("invalid_env", {"bogus", nullptr, true, 16, true, false}, 1, false, "invalid_env_fallback_gpu") && ok;
    const auto topo = detect_cpu_topology();
    if (topo.allowed_cpus.empty() || topo.physical_cores.empty()) {
        std::printf("FAIL detect_cpu_topology: empty\n");
        ok = false;
    }
    std::printf("resolve_decode_split_mode unit tests (14 cases + topology phys=%zu l3=%zu): %s\n",
                topo.physical_cores.size(), topo.l3_domains.size(), ok ? "PASS" : "FAIL");
    return ok;
}

int main(int argc, char**) {
    const bool gpu = argc > 1;
    if (gpu) {
        if (setenv("HSA_USERPTR_FOR_PAGED_MEM", "0", 0) != 0 ||
            setenv("HSA_USE_SVM", "0", 0) != 0)
            return 1;
    }
    bool ok = check_resolve_decode_split_mode() && check_two_matrix_rate7_isa_exact();
    for (unsigned bits : {3u, 4u})
        for (unsigned rows : {1u, 2u, 3u, 7u, 8u, 16u, 37u, 127u, 128u, 129u, 512u, 2048u})
            ok = run(gpu, bits, rows) && ok;
    for (unsigned rows : {1u, 6u, 8u, 37u, 512u})
        ok = check_hy4_swiglu(gpu, 4u, rows) && ok;
    if (gpu)
        ok = check_hy4_combine() && check_hy4_prefill_nmajor() && check_hy4_multi_expert_split() &&
             check_gpu_host_weight_slot_mapping() && ok;
    return ok ? 0 : 1;
}
