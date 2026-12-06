#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/gpu/scoped_device.h>
#include <shelf/core/memory/types.h>
#include <shelf/runtime/tp/tp_transports.h>

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using shelf::Status;
using shelf::runtime::HostMediatedTpTransport;
using shelf::runtime::TpSumInvocation;
using shelf::runtime::TpSumTarget;
using shelf::runtime::TpTransport;
using shelf::runtime::ValueDType;
using shelf::runtime::create_tp_transport;

static int g_fail = 0;
static unsigned fail_record = 0, fail_wait = 0;
extern "C" hipError_t __real_hipEventRecord(hipEvent_t, hipStream_t);
extern "C" hipError_t __wrap_hipEventRecord(hipEvent_t event, hipStream_t stream) {
    if (fail_record && --fail_record == 0) return hipErrorInvalidValue;
    return __real_hipEventRecord(event, stream);
}
extern "C" hipError_t __real_hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned);
extern "C" hipError_t __wrap_hipStreamWaitEvent(hipStream_t stream, hipEvent_t event, unsigned flags) {
    if (fail_wait && --fail_wait == 0) return hipErrorInvalidValue;
    return __real_hipStreamWaitEvent(stream, event, flags);
}

static bool track_graph_slots = false;
static uint32_t* graph_slots = nullptr;
static bool fail_graph_alloc = false;
static unsigned fail_graph_mapping = 0;
extern "C" hipError_t __real_hipHostMalloc(void**, size_t, unsigned);
extern "C" hipError_t __wrap_hipHostMalloc(void** ptr, size_t bytes, unsigned flags) {
    if (fail_graph_alloc && (flags & hipHostMallocCoherent) && (flags & hipHostMallocMapped)) {
        fail_graph_alloc = false;
        return hipErrorOutOfMemory;
    }
    const auto error = __real_hipHostMalloc(ptr, bytes, flags);
    if (error == hipSuccess && track_graph_slots && (flags & hipHostMallocCoherent) &&
        (flags & hipHostMallocMapped))
        graph_slots = static_cast<uint32_t*>(*ptr);
    return error;
}
extern "C" hipError_t __real_hipHostGetDevicePointer(void**, void*, unsigned);
extern "C" hipError_t __wrap_hipHostGetDevicePointer(void** dst, void* src, unsigned flags) {
    if (fail_graph_mapping && --fail_graph_mapping == 0u) return hipErrorInvalidValue;
    return __real_hipHostGetDevicePointer(dst, src, flags);
}

static float bf16_to_f32_host(std::uint16_t v) {
    const std::uint32_t u = static_cast<std::uint32_t>(v) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static void fail(const std::string& msg) {
    g_fail++;
    std::printf("FAIL %s\n", msg.c_str());
}

static void check(bool cond, const std::string& msg) {
    if (!cond) fail(msg);
}

static std::vector<std::uint8_t> make_reference(const std::vector<std::uint8_t>& a,
                                                const std::vector<std::uint8_t>& b,
                                                ValueDType dtype) {
    std::vector<std::uint8_t> out(a.size());
    if (dtype == ValueDType::F32) {
        auto* d = reinterpret_cast<float*>(out.data());
        const auto* pa = reinterpret_cast<const float*>(a.data());
        const auto* pb = reinterpret_cast<const float*>(b.data());
        for (std::size_t i = 0; i < a.size() / 4; ++i) d[i] = pa[i] + pb[i];
        return out;
    }
    auto* d = reinterpret_cast<std::uint16_t*>(out.data());
    const auto* pa = reinterpret_cast<const std::uint16_t*>(a.data());
    const auto* pb = reinterpret_cast<const std::uint16_t*>(b.data());
    for (std::size_t i = 0; i < a.size() / 2; ++i) {
        float fa;
        float fb;
        const std::uint32_t ua = static_cast<std::uint32_t>(pa[i]) << 16;
        const std::uint32_t ub = static_cast<std::uint32_t>(pb[i]) << 16;
        std::memcpy(&fa, &ua, sizeof(fa));
        std::memcpy(&fb, &ub, sizeof(fb));
        d[i] = shelf::f32_to_bf16_rne(fa + fb);
    }
    return out;
}

static bool make_pair(int device, void*& buffer, hipStream_t& stream, hipEvent_t& ready,
                      std::size_t bytes) {
    auto scope = shelf::gpu::ScopedDevice::create(device);
    if (!scope.ok()) {
        fail("device scope " + std::to_string(device));
        return false;
    }
    if (hipStreamCreate(&stream) != hipSuccess) {
        fail("hipStreamCreate");
        return false;
    }
    if (hipEventCreate(&ready) != hipSuccess) {
        fail("hipEventCreate");
        return false;
    }
    if (hipMalloc(&buffer, bytes) != hipSuccess) {
        fail("hipMalloc");
        return false;
    }
    return true;
}

static void destroy_pair(int device, void*& buffer, hipStream_t& stream,
                         hipEvent_t& ready) {
    auto scope = shelf::gpu::ScopedDevice::create(device);
    if (!scope.ok()) return;
    if (buffer != nullptr) shelf::gpu::discard_cleanup_result(hipFree(buffer));
    if (ready != nullptr) shelf::gpu::discard_cleanup_result(hipEventDestroy(ready));
    if (stream != nullptr) shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));
    buffer = nullptr;
    ready = nullptr;
    stream = nullptr;
}

static void run_case(TpTransport* transport, void* buffer_a, hipStream_t stream_a,
                     hipEvent_t ready_a, void* buffer_b, hipStream_t stream_b,
                     hipEvent_t ready_b, std::uint64_t rows, std::uint32_t features,
                     ValueDType dtype, const std::string& tag, std::uint32_t row_stride = 0,
                     bool graph_sum = false) {
    const std::size_t elem = dtype == ValueDType::F32 ? 4u : 2u;
    const std::size_t stride = row_stride == 0 ? features : row_stride;
    const std::size_t bytes = static_cast<std::size_t>(rows) * stride * elem;

    std::vector<std::uint8_t> host_a(bytes);
    std::vector<std::uint8_t> host_b(bytes);
    if (dtype == ValueDType::F32) {
        auto* fa = reinterpret_cast<float*>(host_a.data());
        auto* fb = reinterpret_cast<float*>(host_b.data());
        for (std::uint64_t i = 0; i < rows * stride; ++i) {
            fa[i] = static_cast<float>((i * 17u) % 251u) * 0.05f - 6.0f;
            fb[i] = static_cast<float>((i * 29u) % 241u) * 0.05f - 6.0f;
        }
    } else {
        auto* ba = reinterpret_cast<std::uint16_t*>(host_a.data());
        auto* bb = reinterpret_cast<std::uint16_t*>(host_b.data());
        for (std::uint64_t i = 0; i < rows * stride; ++i) {
            const float va =
                static_cast<float>((i * 37u + 11u) % 1009u) * (1.0f / 64.0f) - 8.0f;
            const float vb =
                static_cast<float>((i * 53u + 7u) % 997u) * (1.0f / 64.0f) - 8.0f;
            ba[i] = shelf::f32_to_bf16_rne(va);
            bb[i] = shelf::f32_to_bf16_rne(vb);
        }
    }

    {
        auto scope = shelf::gpu::ScopedDevice::create(0);
        if (!scope.ok()) { fail("upload scope 0"); return; }
        if (hipMemcpy(buffer_a, host_a.data(), bytes, hipMemcpyHostToDevice) != hipSuccess) {
            fail("upload a");
            return;
        }
        if (hipEventRecord(ready_a, stream_a) != hipSuccess) fail("record ready a");
    }
    {
        auto scope = shelf::gpu::ScopedDevice::create(1);
        if (!scope.ok()) { fail("upload scope 1"); return; }
        if (hipMemcpy(buffer_b, host_b.data(), bytes, hipMemcpyHostToDevice) != hipSuccess) {
            fail("upload b");
            return;
        }
        if (hipEventRecord(ready_b, stream_b) != hipSuccess) fail("record ready b");
    }

    TpSumTarget target_a;
    target_a.ptr = buffer_a;
    target_a.rows = rows;
    target_a.row_stride = stride;
    target_a.feature_count = features;
    target_a.dtype = dtype;
    TpSumTarget target_b = target_a;
    target_b.ptr = buffer_b;

    std::vector<TpSumTarget> targets{target_a, target_b};
    std::vector<hipStream_t> streams{stream_a, stream_b};
    std::vector<hipEvent_t> ready{ready_a, ready_b};
    TpSumInvocation invocation{targets, streams, ready};

    const std::string case_tag = tag + " rows=" + std::to_string(rows) +
                                 " features=" + std::to_string(features) +
                                 " stride=" + std::to_string(stride);
    Status st = Status::make_ok();
    if (graph_sum) {
        for (int r = 0; r < 2 && st.ok(); ++r)
            st = transport->record_graph_sum(r, 0u, 0u, targets[r], streams[r], false);
        if (!st.ok()) transport->abort_graph_waits();
    } else {
        st = transport->sum_hidden(invocation);
    }
    check(st.ok(), case_tag + " sum_hidden: " + st.message());
    if (!st.ok()) return;

    {
        auto scope = shelf::gpu::ScopedDevice::create(0);
        if (scope.ok() && hipStreamSynchronize(stream_a) != hipSuccess) fail("sync a");
    }
    {
        auto scope = shelf::gpu::ScopedDevice::create(1);
        if (scope.ok() && hipStreamSynchronize(stream_b) != hipSuccess) fail("sync b");
    }

    const std::vector<std::uint8_t> reference = make_reference(host_a, host_b, dtype);
    std::vector<std::uint8_t> got_a(bytes);
    std::vector<std::uint8_t> got_b(bytes);
    {
        auto scope = shelf::gpu::ScopedDevice::create(0);
        if (scope.ok() && hipMemcpy(got_a.data(), buffer_a, bytes,
                                    hipMemcpyDeviceToHost) != hipSuccess)
            fail("download a");
    }
    {
        auto scope = shelf::gpu::ScopedDevice::create(1);
        if (scope.ok() && hipMemcpy(got_b.data(), buffer_b, bytes,
                                    hipMemcpyDeviceToHost) != hipSuccess)
            fail("download b");
    }
    check(got_a == reference, case_tag + " rank0 result matches CPU reference");
    check(got_b == reference, case_tag + " rank1 result matches CPU reference");
    check(got_a == got_b, case_tag + " ranks are identical after broadcast");
}

static void run_case_signal(TpTransport* transport, void* buffer_a, hipStream_t stream_a,
                           void* buffer_b, hipStream_t stream_b, std::uint64_t rows,
                           std::uint32_t features, int iters) {
    const std::size_t bytes = static_cast<std::size_t>(rows) * features * 2u;
    std::vector<std::uint8_t> host_a(bytes);
    std::vector<std::uint8_t> host_b(bytes);
    auto* ba = reinterpret_cast<std::uint16_t*>(host_a.data());
    auto* bb = reinterpret_cast<std::uint16_t*>(host_b.data());
    for (std::size_t i = 0; i < rows * features; ++i) {
        const float va = static_cast<float>((i * 37u + 11u) % 1009u) * (1.0f / 64.0f) - 8.0f;
        const float vb = static_cast<float>((i * 53u + 7u) % 997u) * (1.0f / 64.0f) - 8.0f;
        ba[i] = shelf::f32_to_bf16_rne(va);
        bb[i] = shelf::f32_to_bf16_rne(vb);
    }
    const std::vector<std::uint8_t> reference = make_reference(host_a, host_b, ValueDType::BF16);
    TpSumTarget target_a;
    target_a.ptr = buffer_a;
    target_a.rows = rows;
    target_a.row_stride = features;
    target_a.feature_count = features;
    target_a.dtype = ValueDType::BF16;
    TpSumTarget target_b = target_a;
    target_b.ptr = buffer_b;
    std::vector<std::uint16_t> got(bytes / 2);
    for (int it = 0; it < iters; ++it) {
        {
            auto scope = shelf::gpu::ScopedDevice::create(0);
            if (!scope.ok() || hipMemcpy(buffer_a, host_a.data(), bytes,
                                         hipMemcpyHostToDevice) != hipSuccess) {
                fail("signal upload a");
                return;
            }
        }
        {
            auto scope = shelf::gpu::ScopedDevice::create(1);
            if (!scope.ok() || hipMemcpy(buffer_b, host_b.data(), bytes,
                                         hipMemcpyHostToDevice) != hipSuccess) {
                fail("signal upload b");
                return;
            }
        }
        std::vector<TpSumTarget> targets{target_a, target_b};
        std::vector<hipStream_t> streams{stream_a, stream_b};
        const std::vector<hipEvent_t> ready(2);
        if (it == 0) {
            for (auto* fault : {&fail_record, &fail_wait}) {
                *fault = 2;
                Status st = transport->sum_hidden({targets, streams, ready, true});
                check(!st.ok() && *fault == 0, "report peer submission failure");
                for (int r = 0; r < 2; ++r) {
                    auto device = shelf::gpu::ScopedDevice::create(r);
                    const auto& input = r ? host_b : host_a;
                    check(device.ok() && hipStreamSynchronize(streams[r]) == hipSuccess &&
                          hipMemcpy(got.data(), targets[r].ptr, bytes, hipMemcpyDeviceToHost) == hipSuccess &&
                          std::memcmp(got.data(), input.data(), bytes) == 0,
                          "failed collective drains without consuming peer data");
                }
            }
        }
        Status st = transport->sum_hidden({targets, streams, ready});
        if (!st.ok()) { fail("signal collective: " + st.message()); return; }
        transport->advance_barrier(0);
        transport->advance_barrier(1);
        {
            auto scope = shelf::gpu::ScopedDevice::create(0);
            if (scope.ok() && hipStreamSynchronize(stream_a) != hipSuccess) fail("signal sync a");
        }
        {
            auto scope = shelf::gpu::ScopedDevice::create(1);
            if (scope.ok() && hipStreamSynchronize(stream_b) != hipSuccess) fail("signal sync b");
        }
        {
            auto scope = shelf::gpu::ScopedDevice::create(0);
            if (scope.ok() && hipMemcpy(got.data(), buffer_a, bytes,
                                        hipMemcpyDeviceToHost) != hipSuccess) {
                fail("signal download a");
                return;
            }
        }
        if (std::memcmp(got.data(), reference.data(), bytes) != 0) {
            fail("signal rank0 mismatch at iter " + std::to_string(it));
            return;
        }
        {
            auto scope = shelf::gpu::ScopedDevice::create(1);
            if (scope.ok() && hipMemcpy(got.data(), buffer_b, bytes,
                                        hipMemcpyDeviceToHost) != hipSuccess) {
                fail("signal download b");
                return;
            }
        }
        if (std::memcmp(got.data(), reference.data(), bytes) != 0) {
            fail("signal rank1 mismatch at iter " + std::to_string(it));
            return;
        }
    }
}

static void run_link_fallback_case(const std::vector<int>& devices, void* buffer_a,
                                   hipStream_t stream_a, hipEvent_t ready_a, void* buffer_b,
                                   hipStream_t stream_b, hipEvent_t ready_b) {
    using shelf::runtime::TpPeerLinkMap;
    TpPeerLinkMap links(2, std::vector<std::uint8_t>(2, 1u));
    links[0][0] = 0u;
    links[1][1] = 0u;
    links[1][0] = 0u;
    check(shelf::runtime::tp_peer_link_map_disabled(links) == 1u,
          "link fallback map has one disabled direction");
    auto selection = create_tp_transport(devices,
                                         shelf::runtime::TpCombineBackend::StreamSignal, links);
    check(selection.ok(), "create_tp_transport with directional fallback");
    if (!selection.ok()) return;
    TpTransport* transport = selection.value().transport.get();
    check(std::string(transport->name()) == "hip-p2p",
          "partial link failure keeps the peer transport");
    check(!transport->stream_signal_ready(),
          "stream signal is disabled when a link needs host staging");
    const Status verify = transport->verify();
    check(verify.ok(), "directional fallback transport verifies: " + verify.message());
    if (!verify.ok()) return;
    check(transport->reserve(2048ull * 5120u * 4u).ok(), "directional fallback reserve");
    run_case(transport, buffer_a, stream_a, ready_a, buffer_b, stream_b, ready_b, 32,
             5120u, ValueDType::BF16, "directional-fallback");
    run_case(transport, buffer_a, stream_a, ready_a, buffer_b, stream_b, ready_b, 9,
             5120u, ValueDType::F32, "directional-fallback");
}

int main() {
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count < 2) {
        std::printf("SKIP: tp transport oracle requires 2 GPUs\n");
        return 77;
    }

    const std::vector<int> devices{0, 1};
    auto selection = create_tp_transport(devices, shelf::runtime::TpCombineBackend::StreamSignal);
    check(selection.ok(), "create_tp_transport");
    if (!selection.ok()) {
        std::printf(g_fail == 0 ? "PASS\n" : "FAIL (%d)\n", g_fail);
        return g_fail == 0 ? 0 : 1;
    }

    TpTransport* transport = selection.value().transport.get();
    std::printf("transport under test: %s (peer_access_available=%d)\n",
                transport->name(), selection.value().peer_access_available ? 1 : 0);

    constexpr std::uint64_t kMaxRows = 2048;
    constexpr std::uint32_t kFeatures = 5120;
    constexpr std::size_t kMaxBytes = kMaxRows * kFeatures * 4;

    void* buffer_a = nullptr;
    void* buffer_b = nullptr;
    hipStream_t stream_a = nullptr;
    hipStream_t stream_b = nullptr;
    hipEvent_t ready_a = nullptr;
    hipEvent_t ready_b = nullptr;
    if (!make_pair(0, buffer_a, stream_a, ready_a, kMaxBytes)) return 1;
    if (!make_pair(1, buffer_b, stream_b, ready_b, kMaxBytes)) return 1;

    track_graph_slots = true;
    const Status verify_status = transport->verify();
    track_graph_slots = false;
    const bool peer_usable = verify_status.ok();
    if (peer_usable) {
        const Status reserve_status = transport->reserve(kMaxBytes);
        check(reserve_status.ok(), "reserve tp inbox: " + reserve_status.message());
    }
    if (!peer_usable) {
        std::printf(
            "[tp] peer transport self-test failed (%s); using host-mediated "
            "reference transport\n",
            verify_status.message().c_str());
    }

    if (peer_usable) {
        for (std::uint64_t rows : {1ull, 2ull, 4ull, 8ull, 16ull, 32ull, 64ull, 128ull,
                                   256ull, 512ull, 1024ull, 2048ull}) {
            run_case(transport, buffer_a, stream_a, ready_a, buffer_b, stream_b, ready_b,
                     rows, kFeatures, ValueDType::BF16, transport->name());
        }
        run_case(transport, buffer_a, stream_a, ready_a, buffer_b, stream_b, ready_b, 1,
                 kFeatures, ValueDType::F32, transport->name());
        run_case(transport, buffer_a, stream_a, ready_a, buffer_b, stream_b, ready_b, 137,
                 kFeatures, ValueDType::F32, transport->name());
        run_case(transport, buffer_a, stream_a, ready_a, buffer_b, stream_b, ready_b, 64,
                 kFeatures, ValueDType::BF16, transport->name(), kFeatures + 16);
        if (transport->stream_signal_ready()) {
            run_case_signal(transport, buffer_a, stream_a, buffer_b, stream_b, 8,
                            kFeatures, 100);
        }
    }

    run_link_fallback_case(devices, buffer_a, stream_a, ready_a, buffer_b, stream_b, ready_b);

    HostMediatedTpTransport host_transport(devices);
    check(host_transport.reserve(kMaxBytes).ok(), "reserve host transport staging");
    for (std::uint64_t rows : {1ull, 7ull, 64ull, 513ull, 1024ull, 2048ull}) {
        run_case(&host_transport, buffer_a, stream_a, ready_a, buffer_b, stream_b,
                 ready_b, rows, kFeatures, ValueDType::BF16, "host-mediated");
    }
    run_case(&host_transport, buffer_a, stream_a, ready_a, buffer_b, stream_b, ready_b,
             9, kFeatures, ValueDType::F32, "host-mediated");
    run_case(&host_transport, buffer_a, stream_a, ready_a, buffer_b, stream_b, ready_b,
             17, kFeatures, ValueDType::BF16, "host-mediated padded", kFeatures + 64);

    if (transport->supports_graph_capture()) {
        for (bool partial_mapping : {false, true}) {
            auto peer = shelf::runtime::HipPeerTpTransport::create(
                devices, shelf::runtime::TpCombineBackend::StreamSignal);
            check(peer.ok(), "create peer transport for graph allocation failure");
            if (!peer.ok()) continue;
            fail_graph_alloc = !partial_mapping;
            fail_graph_mapping = partial_mapping ? 2u : 0u;
            const Status fallback = peer.value()->verify();
            check(!fail_graph_alloc && fail_graph_mapping == 0u, "graph fault was injected");
            check(fallback.ok() && !peer.value()->supports_graph_capture(),
                  "failed graph allocation preserves split transport");
            if (fallback.ok())
                run_case(peer.value().get(), buffer_a, stream_a, ready_a, buffer_b, stream_b,
                         ready_b, 1u, 5120u, ValueDType::BF16, "graph allocation fallback");
        }
        check(graph_slots != nullptr, "mapped graph signal slots are available");
        if (graph_slots != nullptr) {
            for (unsigned rank = 0u; rank < 2u; ++rank)
                std::atomic_ref<uint32_t>(graph_slots[rank]).store(UINT32_MAX - 1u, std::memory_order_release);
        }
        for (unsigned repeat = 0; repeat < 3u; ++repeat) {
            run_case(transport, static_cast<uint16_t*>(buffer_a) + 1u, stream_a, ready_a,
                     static_cast<uint16_t*>(buffer_b) + 1u, stream_b, ready_b,
                     13u + repeat, 5119u, ValueDType::BF16, "graph unaligned", 0u, true);
            if (graph_slots != nullptr) {
                for (unsigned rank = 0u; rank < 2u; ++rank)
                    check(std::atomic_ref<uint32_t>(graph_slots[rank]).load(std::memory_order_acquire) ==
                              UINT32_MAX + repeat, "graph epoch advances through rollover");
            }
        }
        check(transport->record_graph_barrier(0, 1u, stream_a).ok(), "enqueue one rank");
        transport->abort_graph_waits();
        auto scope = shelf::gpu::ScopedDevice::create(0);
        check(scope.ok() && hipStreamSynchronize(stream_a) == hipSuccess, "abort releases GPU wait");
    }

    destroy_pair(0, buffer_a, stream_a, ready_a);
    destroy_pair(1, buffer_b, stream_b, ready_b);

    std::printf(g_fail == 0 ? "PASS\n" : "FAIL (%d)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
