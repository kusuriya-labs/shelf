#include <shelf/core/gpu/scoped_device.h>
#include <shelf/core/memory/arena.h>
#include <shelf/inference/execution/spec_decode_context.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/ple_conv_state_pool.h>
#include <shelf/inference/state/qsa_state_pool.h>
#include <shelf/inference/state/state_pool.h>

#include <cstdio>
#include <cstring>
#include <hip/hip_runtime.h>
#include <memory>
#include <vector>

namespace {

int failed = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++failed;
    }
}

void test_state_view_table() {
    shelf::kernel::StateViewTable table{};
    int a = 1;
    double b = 2.0;
    float c = 3.0f;
    char d = 'x';
    table.bind_device_view(shelf::state::kStateIdKvCache, &a);
    table.bind_device_view(shelf::state::kStateIdGdn, &b);
    table.bind_spec_history_view(shelf::state::kStateIdQsaKey, &c);
    table.bind_prefix_capture_view(shelf::state::kStateIdPleConv, &d);
    expect(table.count == shelf::state::kStateIdPleConv + 1u, "table count updated");
    expect(table.device_view_as<int>(shelf::state::kStateIdKvCache) == &a, "kv view pointer");
    expect(table.device_view_as<double>(shelf::state::kStateIdGdn) == &b, "gdn view pointer");
    expect(table.spec_history_as<float>(shelf::state::kStateIdQsaKey) == &c, "spec history pointer");
    expect(table.prefix_capture_as<char>(shelf::state::kStateIdPleConv) == &d, "prefix capture pointer");
    expect(table.device_view_as<int>(99u) == nullptr, "out-of-range view returns null");
    expect(table.spec_history_as<float>(99u) == nullptr, "out-of-range spec history returns null");
    expect(table.prefix_capture_as<char>(99u) == nullptr, "out-of-range prefix capture returns null");
}

void test_state_pool_set_gpu() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        return;
    }
    auto dev = shelf::gpu::ScopedDevice::create(0);
    expect(dev.ok(), "ScopedDevice::create");
    if (!dev.ok()) return;

    auto arena_res = shelf::gpu::GpuArena::create(0, 64ull * 1024ull * 1024ull);
    expect(arena_res.ok(), "GpuArena::create");
    if (!arena_res.ok()) return;
    auto arena = arena_res.release();

    hipStream_t stream = nullptr;
    expect(hipStreamCreate(&stream) == hipSuccess, "hipStreamCreate");

    auto gdn_layout = shelf::state::GdnStatePoolLayout::make(2u, 16u, 4u, 2u, 8u, 8u);
    auto gdn_res = shelf::state::GdnStatePool::create(arena, 4u, gdn_layout);
    expect(gdn_res.ok(), "GdnStatePool::create");
    auto qsa_layout = shelf::state::QsaKeyStatePoolLayout::make(2u, 16u, 4u, 8u);
    auto qsa_res = shelf::state::QsaKeyStatePool::create(arena, 4u, qsa_layout);
    expect(qsa_res.ok(), "QsaKeyStatePool::create");
    auto ple_layout = shelf::state::PleConvStatePoolLayout::make(2u, 16u);
    auto ple_res = shelf::state::PleConvStatePool::create(arena, 4u, ple_layout);
    expect(ple_res.ok(), "PleConvStatePool::create");
    auto kv_res = shelf::state::PagedKVPool::create(arena, 8u, 16u, 2u, 2u, 16u);
    expect(kv_res.ok(), "PagedKVPool::create");

    if (gdn_res.ok() && qsa_res.ok() && ple_res.ok() && kv_res.ok()) {
        auto gdn = gdn_res.release();
        auto qsa = qsa_res.release();
        auto ple = ple_res.release();
        auto kv = kv_res.release();

        shelf::state::StatePoolSet set;
        expect(set.add_pool(shelf::state::wrap_paged_kv_pool(kv)).ok(), "add kv pool");
        expect(set.add_pool(shelf::state::wrap_gdn_state_pool(gdn)).ok(), "add gdn pool");
        expect(set.add_pool(shelf::state::wrap_qsa_state_pool(qsa)).ok(), "add qsa pool");
        expect(set.add_pool(shelf::state::wrap_ple_conv_state_pool(ple)).ok(), "add ple pool");

        expect(set.all_pools().size() == 4u, "4 pools registered");
        expect(set.find(shelf::state::kStateIdGdn) != nullptr, "find gdn");
        expect(set.find(shelf::state::kStateIdQsaKey) != nullptr, "find qsa");
        expect(set.find(shelf::state::kStateIdPleConv) != nullptr, "find ple");

        shelf::kernel::StateViewTable vt{};
        set.populate_device_views(vt);
        expect(vt.device_view_as<shelf::state::GdnStatePoolDeviceView>(
                   shelf::state::kStateIdGdn) != nullptr, "vt gdn view");
        expect(vt.device_view_as<shelf::state::QsaKeyStatePoolDeviceView>(
                   shelf::state::kStateIdQsaKey) != nullptr, "vt qsa view");
        expect(vt.device_view_as<shelf::state::PleConvStatePoolDeviceView>(
                   shelf::state::kStateIdPleConv) != nullptr, "vt ple view");

        expect(set.initialize_all(0u, stream).ok(), "initialize_all slot 0");
        expect(set.initialize_all(1u, stream).ok(), "initialize_all slot 1");

        const std::size_t ckpt_bytes = set.checkpoint_bundle_bytes();
        expect(ckpt_bytes > 0u, "checkpoint_bundle_bytes > 0");
        void* host_buf = nullptr;
        expect(hipHostMalloc(&host_buf, ckpt_bytes, hipHostMallocDefault) == hipSuccess, "hipHostMalloc");
        if (host_buf != nullptr) {
            auto bundle = set.make_checkpoint_layout(static_cast<std::byte*>(host_buf));
            expect(bundle.total_bytes == ckpt_bytes, "bundle total_bytes matches");
            expect(set.capture_all_checkpoints(0u, bundle, stream).ok(), "capture_all_checkpoints");
            expect(set.restore_all_checkpoints(1u, bundle, stream).ok(), "restore_all_checkpoints");
            expect(hipStreamSynchronize(stream) == hipSuccess, "sync after checkpoint");
            (void)hipHostFree(host_buf);
        }

        auto clones = set.create_capture_clone_set(arena, 2u);
        expect(clones.ok(), "create_capture_clone_set");
        if (clones.ok()) {
            auto clone_set = clones.release();
            expect(clone_set.all_pools().size() == 3u, "3 fixed-slot recurrent clones");
            clone_set.populate_prefix_capture_views(vt);
            expect(vt.prefix_capture_as<shelf::state::GdnStatePoolDeviceView>(
                       shelf::state::kStateIdGdn) != nullptr, "vt prefix capture gdn");
            expect(vt.prefix_capture_as<shelf::state::QsaKeyStatePoolDeviceView>(
                       shelf::state::kStateIdQsaKey) != nullptr, "vt prefix capture qsa");
            expect(vt.prefix_capture_as<shelf::state::PleConvStatePoolDeviceView>(
                       shelf::state::kStateIdPleConv) != nullptr, "vt prefix capture ple");
            expect(clone_set.copy_all_slots(0u, set, 0u, stream).ok(), "copy_all_slots");
            expect(hipStreamSynchronize(stream) == hipSuccess, "sync after copy");
            expect(clone_set.shutdown().ok(), "clone_set shutdown");
        }

        auto hist = set.create_spec_histories(arena, 4u);
        expect(hist.ok(), "create_spec_histories");
        if (hist.ok()) {
            auto hist_set = hist.release();
            expect(hist_set.all().size() == 3u, "3 spec histories");
            hist_set.populate_spec_history_views(vt);
            expect(vt.spec_history_as<shelf::execution::GdnSpecHistoryDeviceView>(
                       shelf::state::kStateIdGdn) != nullptr, "vt spec history gdn");
            expect(vt.spec_history_as<shelf::execution::QsaSpecHistoryDeviceView>(
                       shelf::state::kStateIdQsaKey) != nullptr, "vt spec history qsa");
            expect(vt.spec_history_as<shelf::execution::PleConvSpecHistoryDeviceView>(
                       shelf::state::kStateIdPleConv) != nullptr, "vt spec history ple");
            expect(hist_set.restore_all(1u, 0u, stream).ok(), "restore_all spec history");
            expect(hipStreamSynchronize(stream) == hipSuccess, "sync after spec restore");
            expect(hist_set.shutdown().ok(), "hist_set shutdown");
        }

        expect(set.release_all(0u, stream).ok(), "release_all slot 0");
        expect(set.release_all(1u, stream).ok(), "release_all slot 1");
        expect(set.shutdown().ok(), "set shutdown");
    }

    (void)hipStreamDestroy(stream);
    (void)arena.shutdown();
}

}

int main() {
    test_state_view_table();
    test_state_pool_set_gpu();
    if (failed != 0) {
        std::fprintf(stderr, "test_state_pool: %d failures\n", failed);
        return 1;
    }
    std::printf("test_state_pool: PASS\n");
    return 0;
}
