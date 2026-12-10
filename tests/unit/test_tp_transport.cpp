#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/gpu/scoped_device.h>
#include <shelf/core/memory/types.h>
#include <shelf/runtime/tp/tp_barrier_group.h>
#include <shelf/runtime/tp/tp_transports.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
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

static void run_hier_4gpu_case(uint64_t kRows, uint32_t kHidden) {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count < 4) return;
    const std::vector<int> devs{0, 1, 2, 3};
    auto sel_hier = create_tp_transport(devs);
    if (!sel_hier.ok() || !sel_hier.value().peer_access_available) {
        std::printf("four-rank peer access unavailable\n");
        return;
    }
    TpTransport* t_hier = sel_hier.value().transport.get();
    const auto verified = t_hier->verify();
    check(verified.ok(), "four-rank peer transport verification");
    if (!verified.ok()) return;

    constexpr std::uint32_t kHc = 4u;
    const std::uint32_t kWidth = kHidden * kHc;
    const std::size_t kCombineBytes = kRows * kHidden * 2u;
    const std::size_t kWidthBytes = kRows * kWidth * 2u;
    const std::size_t kInjBytes = kRows * kHc * 2u;
    const std::size_t kWeightBytes = kWidth * 2u;
    check(t_hier->reserve(kCombineBytes).ok(), "hier4 reserve");

    void* d_comb[4]{};
    void* d_raw[4]{};
    void* d_inj[4]{};
    void* d_out[4]{};
    void* d_nout[4]{};
    void* d_nw[4]{};
    hipStream_t st[4]{};
    hipEvent_t ev[4]{};
    for (int r = 0; r < 4; ++r) {
        auto sc = shelf::gpu::ScopedDevice::create(r);
        check(sc.ok(), "hier4 scope");
        check(hipStreamCreate(&st[r]) == hipSuccess, "hier4 stream");
        check(hipEventCreate(&ev[r]) == hipSuccess, "hier4 event");
        check(hipMalloc(&d_comb[r], kCombineBytes) == hipSuccess, "hier4 comb");
        check(hipMalloc(&d_raw[r], kWidthBytes) == hipSuccess, "hier4 raw");
        check(hipMalloc(&d_inj[r], kInjBytes) == hipSuccess, "hier4 inj");
        check(hipMalloc(&d_out[r], kWidthBytes) == hipSuccess, "hier4 out");
        check(hipMalloc(&d_nout[r], kWidthBytes) == hipSuccess, "hier4 nout");
        check(hipMalloc(&d_nw[r], kWeightBytes) == hipSuccess, "hier4 nw");
    }

    std::vector<std::uint16_t> h_comb[4];
    for (int r = 0; r < 4; ++r) {
        h_comb[r].resize(kRows * kHidden);
        for (std::size_t i = 0; i < h_comb[r].size(); ++i) {
            const float v = static_cast<float>(((i * (19u + r * 7u) + r * 31u) % 997u)) * (1.0f / 256.0f) - 2.0f;
            h_comb[r][i] = shelf::f32_to_bf16_rne(v);
        }
    }
    const float cancellation[4] = {0x1p30f, 1.0f, -0x1p30f, 1.0f};
    for (unsigned r = 0; r < 4; ++r) h_comb[r][0] = shelf::f32_to_bf16_rne(cancellation[r]);
    std::vector<std::uint16_t> h_raw(kRows * kWidth);
    std::vector<std::uint16_t> h_inj(kRows * kHc);
    std::vector<std::uint16_t> h_nw(kWidth);
    for (std::size_t i = 0; i < h_raw.size(); ++i)
        h_raw[i] = shelf::f32_to_bf16_rne(static_cast<float>((i * 23u) % 509u) * (1.0f / 256.0f) - 1.0f);
    for (std::size_t i = 0; i < h_inj.size(); ++i)
        h_inj[i] = shelf::f32_to_bf16_rne(0.25f + 0.1f * static_cast<float>(i % kHc));
    for (std::size_t i = 0; i < h_nw.size(); ++i)
        h_nw[i] = shelf::f32_to_bf16_rne(0.05f * static_cast<float>(static_cast<int>(i % 17u) - 8));

    std::printf("four-rank combine rows=%llu hidden=%u\n", static_cast<unsigned long long>(kRows), kHidden);
    auto run_mode = [&](shelf::runtime::TpCombineFusion fusion, const char* tag, bool mixed = false) {
        for (int r = 0; r < 4; ++r) {
            auto sc = shelf::gpu::ScopedDevice::create(r);
            (void)hipMemcpy(d_comb[r], h_comb[r].data(), kCombineBytes, hipMemcpyHostToDevice);
            (void)hipMemcpy(d_raw[r], h_raw.data(), kWidthBytes, hipMemcpyHostToDevice);
            (void)hipMemcpy(d_inj[r], h_inj.data(), kInjBytes, hipMemcpyHostToDevice);
            (void)hipMemcpy(d_nw[r], h_nw.data(), kWeightBytes, hipMemcpyHostToDevice);
            (void)hipMemset(d_out[r], 0, kWidthBytes);
            (void)hipMemset(d_nout[r], 0, kWidthBytes);
            (void)hipEventRecord(ev[r], st[r]);
        }
        std::vector<TpSumTarget> targets(4);
        std::vector<hipStream_t> streams(st, st + 4);
        std::vector<hipEvent_t> ready(ev, ev + 4);
        for (int r = 0; r < 4; ++r) {
            targets[r].ptr = d_comb[r];
            targets[r].rows = kRows;
            targets[r].row_stride = kHidden;
            targets[r].feature_count = kHidden;
            targets[r].dtype = ValueDType::BF16;
            targets[r].fusion = fusion;
            if (fusion == shelf::runtime::TpCombineFusion::ResidualAdd) {
                targets[r].residual = d_raw[r];
                targets[r].fusion_output = d_out[r];
                targets[r].residual_row_stride = kHidden;
                targets[r].output_row_stride = kHidden;
            } else if (fusion == shelf::runtime::TpCombineFusion::HyperApply ||
                       fusion == shelf::runtime::TpCombineFusion::HyperApplyRmsNorm) {
                targets[r].residual = d_raw[r];
                targets[r].injection = d_inj[r];
                targets[r].fusion_output = d_out[r];
                targets[r].hidden = kHidden;
                targets[r].hc = kHc;
                targets[r].residual_row_stride = kWidth;
                targets[r].injection_row_stride = kHc;
                targets[r].output_row_stride = kWidth;
                if (fusion == shelf::runtime::TpCombineFusion::HyperApplyRmsNorm) {
                    targets[r].norm_weight = d_nw[r];
                    targets[r].norm_output = d_nout[r];
                    targets[r].norm_output_row_stride = kWidth;
                    targets[r].norm_eps = 1e-6f;
                }
            }
        }
        if (mixed) targets.back().fusion = shelf::runtime::TpCombineFusion::HyperApply;
        TpSumInvocation inv{targets, streams, ready};
        check(t_hier->sum_hidden(inv).ok(), std::string("hier4 sum_hidden ") + tag);
        for (int r = 0; r < 4; ++r) {
            auto sc = shelf::gpu::ScopedDevice::create(r);
            check(hipStreamSynchronize(st[r]) == hipSuccess, "four-rank combine sync");
        }

        const std::size_t check_elems =
            (fusion == shelf::runtime::TpCombineFusion::HyperApply ||
             fusion == shelf::runtime::TpCombineFusion::HyperApplyRmsNorm)
                ? (kRows * kWidth)
                : (kRows * kHidden);
        std::vector<std::uint16_t> got[4];
        for (int r = 0; r < 4; ++r) {
            auto sc = shelf::gpu::ScopedDevice::create(r);
            got[r].resize(check_elems);
            void* src = (fusion == shelf::runtime::TpCombineFusion::None) ? d_comb[r] : d_out[r];
            (void)hipMemcpy(got[r].data(), src, check_elems * 2u, hipMemcpyDeviceToHost);
        }
        for (int r = 1; r < 4; ++r) {
            check(got[r] == got[0], std::string("hier4 rank parity ") + tag);
        }
        float max_err = 0.0f;
        for (std::uint64_t row = 0; row < kRows; ++row) {
            for (std::uint32_t col = 0; col < kHidden; ++col) {
                const std::size_t idx = row * kHidden + col;
                const float sum4 = bf16_to_f32_host(h_comb[0][idx]) + bf16_to_f32_host(h_comb[1][idx]) +
                                   bf16_to_f32_host(h_comb[2][idx]) + bf16_to_f32_host(h_comb[3][idx]);
                const float sum4_bf = bf16_to_f32_host(shelf::f32_to_bf16_rne(sum4));
                if (fusion == shelf::runtime::TpCombineFusion::None) {
                    max_err = std::fmax(max_err, std::fabs(bf16_to_f32_host(got[0][idx]) - sum4_bf));
                } else if (fusion == shelf::runtime::TpCombineFusion::ResidualAdd) {
                    const float want = bf16_to_f32_host(shelf::f32_to_bf16_rne(sum4 + bf16_to_f32_host(h_raw[idx])));
                    max_err = std::fmax(max_err, std::fabs(bf16_to_f32_host(got[0][idx]) - want));
                } else {
                    for (std::uint32_t h = 0; h < kHc; ++h) {
                        const std::size_t wi = row * kWidth + h * kHidden + col;
                        const float want = bf16_to_f32_host(shelf::f32_to_bf16_rne(
                            bf16_to_f32_host(h_raw[wi]) + sum4 * bf16_to_f32_host(h_inj[row * kHc + h])));
                        max_err = std::fmax(max_err, std::fabs(bf16_to_f32_host(got[0][wi]) - want));
                    }
                }
            }
        }
        check(max_err == 0.0f, std::string("hier4 numerical parity ") + tag);
        if (fusion == shelf::runtime::TpCombineFusion::HyperApplyRmsNorm) {
            std::vector<std::uint16_t> ngot[4];
            for (int r = 0; r < 4; ++r) {
                auto sc = shelf::gpu::ScopedDevice::create(r);
                ngot[r].resize(kRows * kWidth);
                (void)hipMemcpy(ngot[r].data(), d_nout[r], kWidthBytes, hipMemcpyDeviceToHost);
            }
            for (int r = 1; r < 4; ++r) {
                if (mixed && r == 3) {
                    check(std::all_of(ngot[r].begin(), ngot[r].end(), [](uint16_t v) { return v == 0; }),
                          "rank without norm leaves its norm output untouched");
                } else {
                    check(ngot[r] == ngot[0], "hier4 rmsnorm rank parity");
                }
            }
        }
    };

    run_mode(shelf::runtime::TpCombineFusion::None, "none");
    run_mode(shelf::runtime::TpCombineFusion::HyperApplyRmsNorm, "mixed fusion", true);
    run_mode(shelf::runtime::TpCombineFusion::ResidualAdd, "residual");
    run_mode(shelf::runtime::TpCombineFusion::HyperApply, "hyper");
    run_mode(shelf::runtime::TpCombineFusion::HyperApplyRmsNorm, "hyper_rmsnorm");

    if ((kRows & 3u) == 0u) {
        {
            bool declined[4]{};
            std::thread workers[4];
            for (int r = 0; r < 4; ++r) {
                workers[r] = std::thread([&, r] {
                    TpSumTarget target{};
                    target.ptr = r == 3 ? static_cast<uint16_t*>(d_comb[r]) + 1u : d_comb[r];
                    target.rows = kRows;
                    target.row_stride = kHidden;
                    target.feature_count = kHidden;
                    auto result = t_hier->try_direct_sum(r, target, st[r], false);
                    declined[r] = result.ok() && !result.value();
                });
            }
            for (auto& worker : workers) worker.join();
            for (bool result : declined) check(result, "all ranks decline asymmetric direct sum");
        }
        auto run_direct_round = [&](shelf::runtime::TpCombineFusion fusion, const char* tag, bool fallback_after) {
            std::vector<TpSumTarget> targets(4);
            for (int r = 0; r < 4; ++r) {
                auto sc = shelf::gpu::ScopedDevice::create(r);
                (void)hipMemcpy(d_comb[r], h_comb[r].data(), kCombineBytes, hipMemcpyHostToDevice);
                (void)hipMemcpy(d_raw[r], h_raw.data(), kWidthBytes, hipMemcpyHostToDevice);
                (void)hipMemcpy(d_inj[r], h_inj.data(), kInjBytes, hipMemcpyHostToDevice);
                (void)hipMemcpy(d_nw[r], h_nw.data(), kWeightBytes, hipMemcpyHostToDevice);
                (void)hipMemset(d_out[r], 0, kWidthBytes);
                (void)hipMemset(d_nout[r], 0, kWidthBytes);
                targets[r].ptr = d_comb[r];
                targets[r].rows = kRows;
                targets[r].row_stride = kHidden;
                targets[r].feature_count = kHidden;
                targets[r].dtype = ValueDType::BF16;
                targets[r].fusion = fusion;
                if (fusion == shelf::runtime::TpCombineFusion::ResidualAdd) {
                    targets[r].residual = d_raw[r];
                    targets[r].fusion_output = d_out[r];
                    targets[r].residual_row_stride = kHidden;
                    targets[r].output_row_stride = kHidden;
                } else if (fusion == shelf::runtime::TpCombineFusion::HyperApply ||
                           fusion == shelf::runtime::TpCombineFusion::HyperApplyRmsNorm) {
                    targets[r].residual = d_raw[r];
                    targets[r].injection = d_inj[r];
                    targets[r].fusion_output = d_out[r];
                    targets[r].hidden = kHidden;
                    targets[r].hc = kHc;
                    targets[r].residual_row_stride = kWidth;
                    targets[r].injection_row_stride = kHc;
                    targets[r].output_row_stride = kWidth;
                    if (fusion == shelf::runtime::TpCombineFusion::HyperApplyRmsNorm) {
                        targets[r].norm_weight = d_nw[r];
                        targets[r].norm_output = d_nout[r];
                        targets[r].norm_output_row_stride = kWidth;
                        targets[r].norm_eps = 1e-6f;
                    }
                }
            }
            bool direct_ok[4]{false, false, false, false};
            std::thread workers[4];
            for (int r = 0; r < 4; ++r) {
                workers[r] = std::thread([&, r]() {
                    auto sc = shelf::gpu::ScopedDevice::create(r);
                    auto res = t_hier->try_direct_sum(r, targets[r], st[r], false);
                    direct_ok[r] = res.ok() && res.value();
                });
            }
            for (int r = 0; r < 4; ++r) workers[r].join();
            for (int r = 0; r < 4; ++r) {
                check(direct_ok[r], std::string("hier4 try_direct_sum ") + tag);
                auto sc = shelf::gpu::ScopedDevice::create(r);
                check(hipStreamSynchronize(st[r]) == hipSuccess, "hier4 direct sync");
            }
            const std::size_t check_elems =
                (fusion == shelf::runtime::TpCombineFusion::HyperApply ||
                 fusion == shelf::runtime::TpCombineFusion::HyperApplyRmsNorm)
                    ? (kRows * kWidth)
                    : (kRows * kHidden);
            std::vector<std::uint16_t> got[4];
            for (int r = 0; r < 4; ++r) {
                auto sc = shelf::gpu::ScopedDevice::create(r);
                got[r].resize(check_elems);
                void* src = (fusion == shelf::runtime::TpCombineFusion::None) ? d_comb[r] : d_out[r];
                (void)hipMemcpy(got[r].data(), src, check_elems * 2u, hipMemcpyDeviceToHost);
            }
            for (int r = 1; r < 4; ++r)
                check(got[r] == got[0], std::string("hier4 direct rank parity ") + tag);
            float max_err = 0.0f;
            for (std::uint64_t row = 0; row < kRows; ++row) {
                for (std::uint32_t col = 0; col < kHidden; ++col) {
                    const std::size_t idx = row * kHidden + col;
                    const float sum4 = bf16_to_f32_host(h_comb[0][idx]) +
                                       bf16_to_f32_host(h_comb[1][idx]) +
                                       bf16_to_f32_host(h_comb[2][idx]) +
                                       bf16_to_f32_host(h_comb[3][idx]);
                    if (fusion == shelf::runtime::TpCombineFusion::None) {
                        const float want = bf16_to_f32_host(shelf::f32_to_bf16_rne(sum4));
                        max_err = std::fmax(max_err, std::fabs(bf16_to_f32_host(got[0][idx]) - want));
                    } else if (fusion == shelf::runtime::TpCombineFusion::ResidualAdd) {
                        const float want = bf16_to_f32_host(
                            shelf::f32_to_bf16_rne(bf16_to_f32_host(h_raw[idx]) + sum4));
                        max_err = std::fmax(max_err, std::fabs(bf16_to_f32_host(got[0][idx]) - want));
                    } else {
                        for (std::uint32_t h = 0; h < kHc; ++h) {
                            const std::size_t widx = row * kWidth + h * kHidden + col;
                            const float inj = bf16_to_f32_host(h_inj[row * kHc + h]);
                            const float want = bf16_to_f32_host(
                                shelf::f32_to_bf16_rne(bf16_to_f32_host(h_raw[widx]) + sum4 * inj));
                            max_err = std::fmax(max_err, std::fabs(bf16_to_f32_host(got[0][widx]) - want));
                        }
                    }
                }
            }
            check(max_err == 0.0f, std::string("hier4 direct exact ") + tag);
            if (fallback_after) run_mode(shelf::runtime::TpCombineFusion::None, "fallback-after-direct");
        };
        run_direct_round(shelf::runtime::TpCombineFusion::None, "direct-none", false);
        run_direct_round(shelf::runtime::TpCombineFusion::ResidualAdd, "direct-residual", true);
        run_direct_round(shelf::runtime::TpCombineFusion::HyperApply, "direct-hyper", false);
        run_direct_round(shelf::runtime::TpCombineFusion::HyperApplyRmsNorm, "direct-hyper-rmsnorm", false);
    }

    if (kRows == 48u) {
        shelf::runtime::TpBarrierGroup group(4, devs, t_hier);
        check(group.initialize().ok(), "initialize partial launch failure test");
        std::thread workers[4];
        bool failed[4]{};
        for (int r = 0; r < 4; ++r) {
            workers[r] = std::thread([&, r] {
                TpSumTarget target{};
                target.ptr = d_comb[r];
                target.rows = kRows;
                target.row_stride = kHidden;
                target.feature_count = kHidden;
                target.fusion = shelf::runtime::TpCombineFusion::ResidualAdd;
                target.residual = d_raw[r];
                target.fusion_output = r >= 2 ? static_cast<uint16_t*>(d_raw[r]) + 1u : d_out[r];
                target.residual_row_stride = kHidden;
                target.output_row_stride = kHidden;
                auto result = group.try_direct_sum(r, target, st[r], false);
                failed[r] = !result.ok();
            });
        }
        for (auto& worker : workers) worker.join();
        check(failed[2] && failed[3] && group.aborted(), "partial launch failure aborts group");
        for (int r = 0; r < 4; ++r) {
            auto scope = shelf::gpu::ScopedDevice::create(r);
            check(scope.ok() && hipStreamSynchronize(st[r]) == hipSuccess, "drain aborted rank");
        }
        check(group.shutdown().ok(), "shutdown aborted group");
    }

    for (int r = 0; r < 4; ++r) {
        auto sc = shelf::gpu::ScopedDevice::create(r);
        (void)hipFree(d_comb[r]);
        (void)hipFree(d_raw[r]);
        (void)hipFree(d_inj[r]);
        (void)hipFree(d_out[r]);
        (void)hipFree(d_nout[r]);
        (void)hipFree(d_nw[r]);
        (void)hipEventDestroy(ev[r]);
        (void)hipStreamDestroy(st[r]);
    }
}

static void run_case_peer_write(TpTransport* transport, void* buffer_a, hipStream_t stream_a,
                                void* buffer_b, hipStream_t stream_b, std::uint64_t rows,
                                std::uint32_t features, int iters, std::size_t capacity) {
    const std::size_t bytes = static_cast<std::size_t>(rows) * features * 2u;
    const std::size_t total = bytes * iters;
    if (total > capacity) {
        fail("peer_write test buffers too small");
        return;
    }
    std::vector<std::uint8_t> host_a(total);
    std::vector<std::uint8_t> host_b(total);
    auto* ba = reinterpret_cast<std::uint16_t*>(host_a.data());
    auto* bb = reinterpret_cast<std::uint16_t*>(host_b.data());
    for (std::size_t i = 0; i < total / 2u; ++i) {
        const float va = static_cast<float>((i * 41u + 3u) % 991u) * (1.0f / 64.0f) - 7.5f;
        const float vb = static_cast<float>((i * 59u + 13u) % 983u) * (1.0f / 64.0f) - 7.5f;
        ba[i] = shelf::f32_to_bf16_rne(va);
        bb[i] = shelf::f32_to_bf16_rne(vb);
    }
    const std::vector<std::uint8_t> reference = make_reference(host_a, host_b, ValueDType::BF16);

    setenv("SHELF_TP_PEER_WRITE", "0", 1);
    void* disabled_ptr = nullptr;
    check(transport->peer_write_target(0, bytes, stream_a, disabled_ptr).ok() &&
              disabled_ptr == nullptr,
          "SHELF_TP_PEER_WRITE=0 disables peer_write_target");
    unsetenv("SHELF_TP_PEER_WRITE");

    TpSumTarget target_a;
    target_a.ptr = buffer_a;
    target_a.rows = rows;
    target_a.row_stride = features;
    target_a.feature_count = features;
    target_a.dtype = ValueDType::BF16;
    TpSumTarget target_b = target_a;
    target_b.ptr = buffer_b;

    for (int it = 0; it < iters; ++it) {
        const auto offset = bytes * it;
        target_a.ptr = static_cast<std::uint8_t*>(buffer_a) + offset;
        target_b.ptr = static_cast<std::uint8_t*>(buffer_b) + offset;
        const bool direct_a = it % 3 != 1;
        const bool direct_b = it % 3 != 2;
        void* peer_a = nullptr;
        void* peer_b = nullptr;
        const Status pa = transport->peer_write_target(0, bytes, stream_a, peer_a);
        const Status pb = transport->peer_write_target(1, bytes, stream_b, peer_b);
        check(pa.ok() && pb.ok() && peer_a != nullptr && peer_b != nullptr,
              "peer_write_target returns valid peer inbox pointers");
        if (!pa.ok() || !pb.ok() || peer_a == nullptr || peer_b == nullptr) return;
        {
            auto scope = shelf::gpu::ScopedDevice::create(0);
            check(scope.ok() &&
                      hipMemcpyAsync(target_a.ptr, host_a.data() + offset, bytes, hipMemcpyHostToDevice, stream_a) == hipSuccess &&
                      (!direct_a || hipMemcpyAsync(peer_a, host_a.data() + offset, bytes, hipMemcpyHostToDevice, stream_a) == hipSuccess),
                  "peer_write upload rank0");
        }
        {
            auto scope = shelf::gpu::ScopedDevice::create(1);
            check(scope.ok() &&
                      hipMemcpyAsync(target_b.ptr, host_b.data() + offset, bytes, hipMemcpyHostToDevice, stream_b) == hipSuccess &&
                      (!direct_b || hipMemcpyAsync(peer_b, host_b.data() + offset, bytes, hipMemcpyHostToDevice, stream_b) == hipSuccess),
                  "peer_write upload rank1");
        }
        std::vector<TpSumTarget> targets{target_a, target_b};
        std::vector<hipStream_t> streams{stream_a, stream_b};
        std::vector<hipEvent_t> ready{nullptr, nullptr};
        std::vector<char> peer_written{static_cast<char>(direct_a), static_cast<char>(direct_b)};
        TpSumInvocation inv{targets, streams, ready, direct_a && direct_b, peer_written};
        const Status st = transport->sum_hidden(inv);
        transport->advance_barrier(0);
        transport->advance_barrier(1);
        check(st.ok(), "peer_write sum_hidden iter=" + std::to_string(it) + ": " + st.message());
        if (!st.ok()) return;
    }
    {
        auto scope = shelf::gpu::ScopedDevice::create(0);
        if (scope.ok() && hipStreamSynchronize(stream_a) != hipSuccess) fail("peer_write sync a");
    }
    {
        auto scope = shelf::gpu::ScopedDevice::create(1);
        if (scope.ok() && hipStreamSynchronize(stream_b) != hipSuccess) fail("peer_write sync b");
    }
    std::vector<std::uint8_t> got_a(total);
    std::vector<std::uint8_t> got_b(total);
    {
        auto scope = shelf::gpu::ScopedDevice::create(0);
        if (scope.ok() && hipMemcpy(got_a.data(), buffer_a, total, hipMemcpyDeviceToHost) != hipSuccess)
            fail("peer_write download a");
    }
    {
        auto scope = shelf::gpu::ScopedDevice::create(1);
        if (scope.ok() && hipMemcpy(got_b.data(), buffer_b, total, hipMemcpyDeviceToHost) != hipSuccess)
            fail("peer_write download b");
    }
    check(got_a == reference, "peer_write rank0 matches CPU reference");
    check(got_b == reference, "peer_write rank1 matches CPU reference");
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
            run_case_peer_write(transport, buffer_a, stream_a, buffer_b, stream_b, 64,
                                2048, 32, kMaxBytes);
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

    run_hier_4gpu_case(256u, 2560u);
    run_hier_4gpu_case(48u, 4096u);
    run_hier_4gpu_case(50u, 2560u);
    run_hier_4gpu_case(53u, 2560u);
    run_hier_4gpu_case(4u, 2560u);

    std::printf(g_fail == 0 ? "PASS\n" : "FAIL (%d)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
