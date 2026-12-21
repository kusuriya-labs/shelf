#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/memory/types.h>
#include <shelf/kernels/dflash2/kv_ring.h>
#include <shelf/runtime/dflash2/dflash2_config.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <algorithm>

using shelf::bf16_t;
using shelf::f32_to_bf16_rne;

static int g_fail = 0;

static void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", msg.c_str());
    }
}

static bool alloc_bf16(
    shelf::gpu::GpuArena& arena, const std::vector<std::size_t>& shape, shelf::gpu::Tensor& out) {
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

static bf16_t value_k(uint32_t position, uint32_t feature) {
    const uint32_t raw = (position * 131u + feature * 17u) % 4096u;
    return bf16_t{f32_to_bf16_rne(static_cast<float>(raw) * 0.001f - 2.0f)};
}

static bf16_t value_v(uint32_t position, uint32_t feature) {
    const uint32_t raw = (position * 29u + feature * 97u + 13u) % 4096u;
    return bf16_t{f32_to_bf16_rne(static_cast<float>(raw) * 0.0005f - 1.0f)};
}

static std::vector<bf16_t> make_src(
    uint32_t rows, uint32_t position_start, uint32_t kv_features, bool is_k) {
    std::vector<bf16_t> out(static_cast<std::size_t>(rows) * kv_features);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t d = 0; d < kv_features; ++d) {
            out[static_cast<std::size_t>(r) * kv_features + d] =
                is_k ? value_k(position_start + r, d) : value_v(position_start + r, d);
        }
    }
    return out;
}

struct Ring {
    shelf::gpu::Tensor k;
    shelf::gpu::Tensor v;
    std::vector<bf16_t> host_k;
    std::vector<bf16_t> host_v;
    uint32_t capacity = 0;
    uint32_t kv_features = 0;
    uint32_t length = 0;
    uint32_t next_position = 0;

    uint32_t start() const { return next_position - length; }
};

static void append(
    Ring& ring,
    shelf::gpu::GpuArena& arena,
    hipStream_t stream,
    const std::vector<bf16_t>& k_src,
    const std::vector<bf16_t>& v_src,
    uint32_t rows,
    uint32_t position_start) {
    const uint32_t capacity = ring.capacity;
    const uint32_t skip = rows > capacity ? rows - capacity : 0u;
    const uint32_t effective_rows = rows > capacity ? capacity : rows;
    const uint32_t effective_position = position_start + skip;

    shelf::gpu::Tensor dk;
    shelf::gpu::Tensor dv;
    check(alloc_bf16(arena, {rows, ring.kv_features}, dk), "src k alloc");
    check(alloc_bf16(arena, {rows, ring.kv_features}, dv), "src v alloc");
    check(hipMemcpy(dk.data<bf16_t>(), k_src.data(), k_src.size() * sizeof(bf16_t),
                    hipMemcpyHostToDevice) == hipSuccess,
          "k upload");
    check(hipMemcpy(dv.data<bf16_t>(), v_src.data(), v_src.size() * sizeof(bf16_t),
                    hipMemcpyHostToDevice) == hipSuccess,
          "v upload");

    const hipError_t err = shelf::kernel::launch_dflash2_kv_ring_append_bf16(
        dk.data<bf16_t>() + static_cast<std::size_t>(skip) * ring.kv_features,
        dv.data<bf16_t>() + static_cast<std::size_t>(skip) * ring.kv_features,
        ring.k.data<bf16_t>(), ring.v.data<bf16_t>(), effective_rows, ring.kv_features,
        capacity, effective_position, stream);
    check(err == hipSuccess, "append launch");
    check(hipStreamSynchronize(stream) == hipSuccess, "append sync");

    const std::size_t total = static_cast<std::size_t>(capacity) * ring.kv_features;
    ring.host_k.resize(total);
    ring.host_v.resize(total);
    check(hipMemcpy(ring.host_k.data(), ring.k.data<bf16_t>(), total * sizeof(bf16_t),
                    hipMemcpyDeviceToHost) == hipSuccess,
          "k read");
    check(hipMemcpy(ring.host_v.data(), ring.v.data<bf16_t>(), total * sizeof(bf16_t),
                    hipMemcpyDeviceToHost) == hipSuccess,
          "v read");

    const uint64_t new_length = static_cast<uint64_t>(ring.length) + rows;
    ring.length = new_length > capacity ? capacity : static_cast<uint32_t>(new_length);
    ring.next_position = position_start + rows;
}

static void verify_retained(const Ring& ring, const std::string& tag) {
    for (uint32_t i = 0; i < ring.length; ++i) {
        const uint32_t position = ring.start() + i;
        const uint32_t slot = position % ring.capacity;
        for (uint32_t d = 0; d < ring.kv_features; ++d) {
            const std::size_t idx = static_cast<std::size_t>(slot) * ring.kv_features + d;
            if (ring.host_k[idx].data != value_k(position, d).data ||
                ring.host_v[idx].data != value_v(position, d).data) {
                check(false, tag + " mismatch at logical " + std::to_string(i) +
                                 " position " + std::to_string(position));
                return;
            }
        }
    }
}

static void run_suite(
    shelf::gpu::GpuArena& arena,
    hipStream_t stream,
    uint32_t capacity,
    uint32_t kv_features) {
    const std::string base =
        "cap" + std::to_string(capacity) + "kv" + std::to_string(kv_features);

    Ring ring;
    ring.capacity = capacity;
    ring.kv_features = kv_features;
    check(alloc_bf16(arena, {capacity, kv_features}, ring.k), base + " k alloc");
    check(alloc_bf16(arena, {capacity, kv_features}, ring.v), base + " v alloc");

    append(ring, arena, stream, make_src(4u, 0u, kv_features, true),
           make_src(4u, 0u, kv_features, false), 4u, 0u);
    check(ring.length == std::min<uint32_t>(capacity, 4u) && ring.next_position == 4u,
          base + " A metadata");
    verify_retained(ring, base + " A");

    const uint32_t after_a = ring.length;
    append(ring, arena, stream, make_src(4u, 4u, kv_features, true),
           make_src(4u, 4u, kv_features, false), 4u, 4u);
    check(ring.length == std::min<uint32_t>(capacity, after_a + 4u) &&
              ring.next_position == 8u,
          base + " B metadata");
    verify_retained(ring, base + " B");

    const uint32_t after_b = ring.length;
    append(ring, arena, stream, make_src(1u, 8u, kv_features, true),
           make_src(1u, 8u, kv_features, false), 1u, 8u);
    check(ring.length == std::min<uint32_t>(capacity, after_b + 1u) &&
              ring.next_position == 9u && ring.start() == 9u - ring.length,
          base + " C metadata");
    verify_retained(ring, base + " C");

    const uint32_t after_c = ring.length;
    append(ring, arena, stream, make_src(4u, 9u, kv_features, true),
           make_src(4u, 9u, kv_features, false), 4u, 9u);
    check(ring.length == std::min<uint32_t>(capacity, after_c + 4u) &&
              ring.next_position == 13u && ring.start() == 13u - ring.length,
          base + " D metadata");
    verify_retained(ring, base + " D");

    ring.length = 0;
    ring.next_position = 100u;
    append(ring, arena, stream, make_src(3u, 100u, kv_features, true),
           make_src(3u, 100u, kv_features, false), 3u, 100u);
    check(ring.length == 3u && ring.next_position == 103u, base + " E metadata");
    verify_retained(ring, base + " E");

    Ring big;
    big.capacity = capacity;
    big.kv_features = kv_features;
    check(alloc_bf16(arena, {capacity, kv_features}, big.k), base + " big k alloc");
    check(alloc_bf16(arena, {capacity, kv_features}, big.v), base + " big v alloc");
    append(big, arena, stream, make_src(20u, 0u, kv_features, true),
           make_src(20u, 0u, kv_features, false), 20u, 0u);
    check(big.length == std::min<uint32_t>(capacity, 20u) && big.next_position == 20u &&
              big.start() == 20u - big.length,
          base + " overflow metadata");
    verify_retained(big, base + " overflow");
}

static void check_prefix_window(shelf::gpu::GpuArena& arena, hipStream_t stream) {
    shelf::runtime::DFlash2Config config;
    config.sliding_window = 8u;
    config.prefix_tail_rows = 3u;
    Ring ring;
    ring.capacity = static_cast<uint32_t>(config.ring_capacity());
    ring.kv_features = 4u;
    check(alloc_bf16(arena, {ring.capacity, ring.kv_features}, ring.k), "prefix K");
    check(alloc_bf16(arena, {ring.capacity, ring.kv_features}, ring.v), "prefix V");
    append(ring, arena, stream, make_src(16u, 0u, 4u, true), make_src(16u, 0u, 4u, false),
           16u, 0u);
    append(ring, arena, stream, make_src(3u, 16u, 4u, true), make_src(3u, 16u, 4u, false),
           3u, 16u);
    ring.next_position = 16u;
    ring.length = static_cast<uint32_t>(config.sliding_window);
    verify_retained(ring, "restored prefix window");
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

    run_suite(arena, stream, 8u, 16u);
    run_suite(arena, stream, 3u, 4u);
    run_suite(arena, stream, 2048u, 8u);
    check_prefix_window(arena, stream);

    {
        const uint32_t capacity = 8u;
        const uint32_t kv_features = 8u;
        const uint32_t total_rows = 7u;
        shelf::gpu::Tensor k_src, v_src, k_ring0, v_ring0, k_ring1, v_ring1;
        check(alloc_bf16(arena, {total_rows, kv_features}, k_src), "batch k_src");
        check(alloc_bf16(arena, {total_rows, kv_features}, v_src), "batch v_src");
        check(alloc_bf16(arena, {capacity, kv_features}, k_ring0), "batch k_ring0");
        check(alloc_bf16(arena, {capacity, kv_features}, v_ring0), "batch v_ring0");
        check(alloc_bf16(arena, {capacity, kv_features}, k_ring1), "batch k_ring1");
        check(alloc_bf16(arena, {capacity, kv_features}, v_ring1), "batch v_ring1");
        const auto hk = make_src(total_rows, 10u, kv_features, true);
        const auto hv = make_src(total_rows, 10u, kv_features, false);
        check(hipMemcpy(k_src.data<bf16_t>(), hk.data(), hk.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess, "batch hk");
        check(hipMemcpy(v_src.data<bf16_t>(), hv.data(), hv.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess, "batch hv");
        const std::vector<shelf::kernel::DFlash2KvRingAppendEntry> entries = {
            {k_ring0.data<bf16_t>(), v_ring0.data<bf16_t>(), 0u, 3u, 6u},
            {k_ring1.data<bf16_t>(), v_ring1.data<bf16_t>(), 3u, 4u, 2u},
        };
        check(shelf::kernel::launch_dflash2_kv_ring_append_batch_bf16(
                  k_src.data<bf16_t>(), v_src.data<bf16_t>(), entries.data(),
                  static_cast<uint32_t>(entries.size()), 4u, kv_features, capacity, 0u, stream) == hipSuccess,
              "launch_dflash2_kv_ring_append_batch_bf16");
        check(hipStreamSynchronize(stream) == hipSuccess, "batch ring sync");
        std::vector<bf16_t> out_k0(capacity * kv_features), out_v1(capacity * kv_features);
        check(hipMemcpy(out_k0.data(), k_ring0.data<bf16_t>(), out_k0.size() * sizeof(bf16_t), hipMemcpyDeviceToHost) == hipSuccess, "batch d2h k0");
        check(hipMemcpy(out_v1.data(), v_ring1.data<bf16_t>(), out_v1.size() * sizeof(bf16_t), hipMemcpyDeviceToHost) == hipSuccess, "batch d2h v1");
        bool ok = true;
        for (uint32_t r = 0u; r < 3u; ++r) {
            const uint32_t slot = (6u + r) % capacity;
            for (uint32_t f = 0u; f < kv_features; ++f) {
                if (out_k0[slot * kv_features + f].data != hk[r * kv_features + f].data) ok = false;
            }
        }
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t slot = (2u + r) % capacity;
            for (uint32_t f = 0u; f < kv_features; ++f) {
                if (out_v1[slot * kv_features + f].data != hv[(3u + r) * kv_features + f].data) ok = false;
            }
        }
        check(ok, "kv_ring_append_batch_bf16 exact match");
        const shelf::kernel::DFlash2KvRingAppendEntry overflow{
            k_ring0.data<bf16_t>(), v_ring0.data<bf16_t>(), 0u, total_rows, 5u};
        check(shelf::kernel::launch_dflash2_kv_ring_append_batch_bf16(
                  k_src.data<bf16_t>(), v_src.data<bf16_t>(), &overflow,
                  1u, total_rows, kv_features, 3u, 0u, stream) == hipSuccess &&
              hipStreamSynchronize(stream) == hipSuccess, "oversized ring append");
        check(hipMemcpy(out_k0.data(), k_ring0.data(), out_k0.size() * sizeof(bf16_t),
                        hipMemcpyDeviceToHost) == hipSuccess, "overflow read");
        for (uint32_t r = total_rows - 3u; r < total_rows; ++r) {
            for (uint32_t f = 0u; f < kv_features; ++f) {
                check(out_k0[((5u + r) % 3u) * kv_features + f].data ==
                      hk[r * kv_features + f].data, "overflow retains last rows");
            }
        }
    }

    shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));
    const shelf::Status shutdown = arena.shutdown();
    check(shutdown.ok(), "arena shutdown: " + shutdown.message());

    std::printf("test_dflash2_kv_ring: failed=%d\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
