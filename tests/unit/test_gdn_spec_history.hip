#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/memory/types.h>
#include <shelf/kernels/optimized/gdn/conv1d.h>
#include <shelf/kernels/optimized/gdn/recurrence.h>
#include <shelf/runtime/spec/gdn_spec_history.h>
#include <shelf/inference/state/paged_types.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/inference/state/gdn_state.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/kernels/kv_types.h>
#include <shelf/runtime/batch/device_batch_context.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using shelf::bf16_t;
using StateScalar = ::shelf::state::GdnStateScalar;
using shelf::state::GdnStatePool;
using shelf::state::GdnStatePoolDeviceView;
using shelf::state::GdnStatePoolLayout;
using shelf::runtime::GdnSpecHistory;
using shelf::runtime::create_gdn_spec_history;
using shelf::runtime::gdn_spec_history_view;
using shelf::runtime::restore_gdn_spec_history;
using shelf::runtime::shutdown_gdn_spec_history;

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
    auto view = arena.allocate_aligned(count * sizeof(bf16_t), 256);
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

static bool alloc_f32(
    shelf::gpu::GpuArena& arena, const std::vector<std::size_t>& shape, shelf::gpu::Tensor& out) {
    std::size_t count = 1;
    for (std::size_t d : shape) count *= d;
    auto view = arena.allocate_aligned(count * sizeof(float), 256);
    if (!view.ok()) return false;
    auto backing = view.release();
    std::vector<std::size_t> strides(shape.size());
    std::size_t stride = 1;
    for (std::size_t i = shape.size(); i-- > 0;) {
        strides[i] = stride;
        stride *= shape[i];
    }
    auto t = shelf::gpu::Tensor::create<float>(backing, shape, strides);
    if (!t.ok()) return false;
    out = t.release();
    return true;
}

static bool alloc_u8(
    shelf::gpu::GpuArena& arena, std::size_t bytes, shelf::gpu::Tensor& out) {
    auto view = arena.allocate_aligned(bytes, 256);
    if (!view.ok()) return false;
    auto backing = view.release();
    auto t = shelf::gpu::Tensor::create<uint8_t>(backing, {bytes}, {1u});
    if (!t.ok()) return false;
    out = t.release();
    return true;
}

static bool close_state(const StateScalar* a, const StateScalar* b, std::size_t bytes) {
    const std::size_t n = bytes / sizeof(StateScalar);
    for (std::size_t i = 0; i < n; ++i) {
        const double x = a[i];
        const double y = b[i];
        const double scale = std::fmax(1.0, std::fmax(std::fabs(x), std::fabs(y)));
        if (std::fabs(x - y) > 1e-3 * scale) return false;
    }
    return true;
}

bool same_bytes(const void* a, const void* b, std::size_t n) {
    return std::memcmp(a, b, n) == 0;
}

static float randf(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return (static_cast<float>(s >> 8) / static_cast<float>(1u << 24)) * 2.0f - 1.0f;
}

static shelf::bf16_t randb(uint32_t& s) {
    return shelf::bf16_t{shelf::f32_to_bf16_rne(randf(s) * 0.5f)};
}

struct RequestBuf {
    shelf::gpu::Tensor t;
    ::shelf::runtime::DeviceRequestDescriptor* ptr = nullptr;
};

int main() {
    if (hipSetDevice(0) != hipSuccess) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }
    auto arena_result = shelf::gpu::GpuArena::create(0, 2ull * 1024ull * 1024ull * 1024ull);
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

    const uint32_t kRows = 4u;
    const uint32_t kCapture = 3u;
    const uint32_t kKeyHeads = 16u;
    const uint32_t kNumVHeads = 48u;
    const uint32_t kHeadK = 128u;
    const uint32_t kHeadV = 128u;
    const uint32_t q_feat = kKeyHeads * kHeadK;
    const uint32_t v_feat = kNumVHeads * kHeadV;
    const uint32_t conv_dim = 2u * q_feat + v_feat;

    const GdnStatePoolLayout layout =
        GdnStatePoolLayout::make(1u, conv_dim, 3u, kNumVHeads, kHeadK, kHeadV);
    auto pool_result = GdnStatePool::create(arena, 1u, layout);
    check(pool_result.ok(), "pool create");
    if (!pool_result.ok()) return 1;
    GdnStatePool pool = pool_result.release();
    check(pool.initialize(0u, stream).ok(), "pool initialize");
    check(pool.reset(0u, stream).ok(), "pool reset");
    (void)hipStreamSynchronize(stream);

    auto history_result = create_gdn_spec_history(arena, pool, kRows);
    check(history_result.ok(), "history create");
    if (!history_result.ok()) return 1;
    GdnSpecHistory history = history_result.release();
    const GdnStatePoolDeviceView view = pool.device_view();
    check(history.conv_state_bytes ==
              static_cast<std::size_t>(view.conv_slot_stride) * sizeof(bf16_t),
          "history conv bytes");
    check(history.recurrent_state_bytes ==
              static_cast<std::size_t>(view.recurrent_slot_stride) * sizeof(StateScalar),
          "history recurrent bytes");
    std::printf("GATE11C_HISTORY conv_state_bytes=%zu recurrent_state_bytes=%zu rows=%u\n",
                history.conv_state_bytes, history.recurrent_state_bytes, history.rows);

    {
        auto bad = gdn_spec_history_view(history, kRows + 1u);
        check(bad.recurrent_history == nullptr && bad.capture_rows == 0u,
              "history view rejects overflow rows");
    }

    {
        auto conv_only_result = create_gdn_spec_history(arena, pool, kRows, false);
        check(conv_only_result.ok(), "conv-only history create");
        if (!conv_only_result.ok()) return 1;
        auto conv_only = conv_only_result.release();
        const auto device = gdn_spec_history_view(conv_only, kRows);
        check(device.conv_history != nullptr && device.recurrent_history == nullptr &&
                  device.recurrent_row_stride == 0u && device.capture_rows == kRows,
              "conv-only history explicitly omits recurrent state");
        check(shutdown_gdn_spec_history(conv_only).ok(), "conv-only history shutdown");
    }

    shelf::gpu::Tensor q;
    shelf::gpu::Tensor kk;
    shelf::gpu::Tensor v;
    shelf::gpu::Tensor a;
    shelf::gpu::Tensor b;
    shelf::gpu::Tensor dt;
    shelf::gpu::Tensor al;
    shelf::gpu::Tensor out;
    shelf::gpu::Tensor conv_in;
    shelf::gpu::Tensor conv_w;
    shelf::gpu::Tensor conv_out;
    shelf::gpu::Tensor req_mem;
    const bool alloc_ok =
        alloc_f32(arena, {kRows, q_feat}, q) && alloc_f32(arena, {kRows, q_feat}, kk) &&
        alloc_bf16(arena, {kRows, v_feat}, v) && alloc_bf16(arena, {kRows, kNumVHeads}, a) &&
        alloc_bf16(arena, {kRows, kNumVHeads}, b) && alloc_bf16(arena, {kNumVHeads}, dt) &&
        alloc_bf16(arena, {kNumVHeads}, al) && alloc_f32(arena, {kRows, v_feat}, out) &&
        alloc_bf16(arena, {kRows, conv_dim}, conv_in) &&
        alloc_bf16(arena, {conv_dim * 4u}, conv_w) &&
        alloc_f32(arena, {kRows, conv_dim}, conv_out) &&
        alloc_u8(arena, sizeof(::shelf::runtime::DeviceRequestDescriptor), req_mem);
    check(alloc_ok, "buffer alloc");
    if (!alloc_ok) return 1;

    {
        std::vector<float> hq(static_cast<std::size_t>(kRows) * q_feat);
        std::vector<float> hk(static_cast<std::size_t>(kRows) * q_feat);
        std::vector<bf16_t> hv(static_cast<std::size_t>(kRows) * v_feat);
        std::vector<bf16_t> ha(static_cast<std::size_t>(kRows) * kNumVHeads);
        std::vector<bf16_t> hb(static_cast<std::size_t>(kRows) * kNumVHeads);
        std::vector<bf16_t> hdt(kNumVHeads);
        std::vector<bf16_t> hal(kNumVHeads);
        std::vector<bf16_t> hci(static_cast<std::size_t>(kRows) * conv_dim);
        std::vector<bf16_t> hcw(static_cast<std::size_t>(conv_dim) * 4u);
        uint32_t seed = 0x12345678u;
        for (float& x : hq) x = randf(seed);
        for (float& x : hk) x = randf(seed);
        for (bf16_t& x : hv) x = randb(seed);
        for (bf16_t& x : ha) x = randb(seed);
        for (bf16_t& x : hb) x = randb(seed);
        for (bf16_t& x : hdt) x = randb(seed);
        for (bf16_t& x : hal) x = randb(seed);
        for (bf16_t& x : hci) x = randb(seed);
        for (bf16_t& x : hcw) x = randb(seed);
        check(hipMemcpy(q.data<float>(), hq.data(), hq.size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "q upload");
        check(hipMemcpy(kk.data<float>(), hk.data(), hk.size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "k upload");
        check(hipMemcpy(v.data<bf16_t>(), hv.data(), hv.size() * sizeof(bf16_t),
                        hipMemcpyHostToDevice) == hipSuccess,
              "v upload");
        check(hipMemcpy(a.data<bf16_t>(), ha.data(), ha.size() * sizeof(bf16_t),
                        hipMemcpyHostToDevice) == hipSuccess,
              "a upload");
        check(hipMemcpy(b.data<bf16_t>(), hb.data(), hb.size() * sizeof(bf16_t),
                        hipMemcpyHostToDevice) == hipSuccess,
              "b upload");
        check(hipMemcpy(dt.data<bf16_t>(), hdt.data(), hdt.size() * sizeof(bf16_t),
                        hipMemcpyHostToDevice) == hipSuccess,
              "dt upload");
        check(hipMemcpy(al.data<bf16_t>(), hal.data(), hal.size() * sizeof(bf16_t),
                        hipMemcpyHostToDevice) == hipSuccess,
              "a_log upload");
        check(hipMemcpy(conv_in.data<bf16_t>(), hci.data(), hci.size() * sizeof(bf16_t),
                        hipMemcpyHostToDevice) == hipSuccess,
              "conv input upload");
        check(hipMemcpy(conv_w.data<bf16_t>(), hcw.data(), hcw.size() * sizeof(bf16_t),
                        hipMemcpyHostToDevice) == hipSuccess,
              "conv weight upload");
    }

    auto* req = reinterpret_cast<::shelf::runtime::DeviceRequestDescriptor*>(
        req_mem.data<uint8_t>());
    {
        ::shelf::runtime::DeviceRequestDescriptor hreq{};
        hreq.request_handle.slot = 0u;
        hreq.request_handle.generation = 1u;
        hreq.row_begin = 0u;
        hreq.row_count = kRows;
        check(hipMemcpy(req, &hreq, sizeof(hreq), hipMemcpyHostToDevice) == hipSuccess,
              "request upload");
    }

    const std::size_t rec_slot_bytes = history.recurrent_state_bytes;
    const std::size_t conv_slot_bytes = history.conv_state_bytes;
    std::vector<std::vector<StateScalar>> clean_rec(kRows + 1u);
    std::vector<std::vector<bf16_t>> clean_conv(kRows + 1u);

    auto make_rec_args = [&](uint32_t actual_rows) {
        ::shelf::kernel::GdnRecurrenceArgs r{};
        r.q = q.data<float>();
        r.k = kk.data<float>();
        r.v = v.data<bf16_t>();
        r.a = a.data<bf16_t>();
        r.b = b.data<bf16_t>();
        r.dt_bias = dt.data<bf16_t>();
        r.a_log = al.data<bf16_t>();
        r.recurrent_state = view.recurrent_base;
        r.output = out.data<float>();
        r.requests = req;
        r.num_requests = 1u;
        r.actual_rows = actual_rows;
        r.q_row_stride = q_feat;
        r.k_row_stride = q_feat;
        r.v_row_stride = v_feat;
        r.a_row_stride = kNumVHeads;
        r.b_row_stride = kNumVHeads;
        r.output_row_stride = v_feat;
        r.state_index = 0u;
        r.max_sequences = pool.max_sequences();
        r.num_gdn_states = pool.num_gdn_states();
        r.key_heads = kKeyHeads;
        r.num_v_heads = kNumVHeads;
        r.head_k = kHeadK;
        r.head_v = kHeadV;
        r.recurrent_slot_stride = view.recurrent_slot_stride;
        r.recurrent_layer_stride = view.recurrent_layer_stride;
        return r;
    };

    auto make_conv_args = [&](uint32_t actual_rows) {
        ::shelf::kernel::GdnConv1dArgs c{};
        c.input = conv_in.data<bf16_t>();
        c.output = conv_out.data<float>();
        c.conv_weight = conv_w.data<bf16_t>();
        c.conv_state = view.conv_base;
        c.requests = req;
        c.num_requests = 1u;
        c.actual_rows = actual_rows;
        c.max_request_rows = actual_rows;
        c.input_row_stride = conv_dim;
        c.output_row_stride = conv_dim;
        c.conv_dim = conv_dim;
        c.conv_history = 3u;
        c.state_index = 0u;
        c.max_sequences = pool.max_sequences();
        c.conv_slot_stride = view.conv_slot_stride;
        c.conv_layer_stride = view.conv_layer_stride;
        c.conv_history_stride = view.conv_history_stride;
        return c;
    };

    for (uint32_t n = 1u; n <= kCapture; ++n) {
        check(pool.reset(0u, stream).ok(), "clean reset");
        auto ra = make_rec_args(n);
        check(::shelf::kernel::launch_gdn_recurrence_f32_wmma_verify(ra, stream) ==
                  hipSuccess,
              "clean recurrence launch");
        auto ca = make_conv_args(n);
        check(::shelf::kernel::launch_gdn_conv1d_bf16_f32(ca, stream) == hipSuccess,
              "clean conv launch");
        check(hipStreamSynchronize(stream) == hipSuccess, "clean sync");
        clean_rec[n].resize(rec_slot_bytes / sizeof(StateScalar));
        clean_conv[n].resize(conv_slot_bytes / sizeof(bf16_t));
        check(hipMemcpy(clean_rec[n].data(), view.recurrent_base, rec_slot_bytes,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "clean rec read");
        check(hipMemcpy(clean_conv[n].data(), view.conv_base, conv_slot_bytes,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "clean conv read");
    }

    check(pool.reset(0u, stream).ok(), "capture reset");
    {
        auto ra = make_rec_args(kCapture);
        ra.recurrent_history = history.recurrent.data<StateScalar>();
        ra.recurrent_history_row_stride = static_cast<uint64_t>(history.recurrent.dim(1));
        ra.capture_rows = kCapture;
        check(::shelf::kernel::launch_gdn_recurrence_f32_wmma_verify(ra, stream) ==
                  hipSuccess,
              "capture recurrence launch");
        auto ca = make_conv_args(kCapture);
        ca.conv_history_store = history.conv.data<bf16_t>();
        ca.conv_history_row_stride = static_cast<uint64_t>(history.conv.dim(1));
        ca.capture_rows = kCapture;
        check(::shelf::kernel::launch_gdn_conv1d_bf16_f32(ca, stream) == hipSuccess,
              "capture conv launch");
        check(hipStreamSynchronize(stream) == hipSuccess, "capture sync");
    }

    for (uint32_t n = 1u; n <= kCapture; ++n) {
        std::vector<StateScalar> hist_rec(rec_slot_bytes / sizeof(StateScalar));
        std::vector<bf16_t> hist_conv(conv_slot_bytes / sizeof(bf16_t));
        const StateScalar* rec_row =
            history.recurrent.data<StateScalar>() +
            static_cast<std::size_t>(n - 1u) * history.recurrent.dim(1);
        const bf16_t* conv_row =
            history.conv.data<bf16_t>() +
            static_cast<std::size_t>(n - 1u) * history.conv.dim(1);
        check(hipMemcpy(hist_rec.data(), rec_row, rec_slot_bytes, hipMemcpyDeviceToHost) ==
                  hipSuccess,
              "history rec read");
        check(hipMemcpy(hist_conv.data(), conv_row, conv_slot_bytes,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "history conv read");
        check(close_state(hist_rec.data(), clean_rec[n].data(), rec_slot_bytes),
              "recurrent history row " + std::to_string(n));
        check(same_bytes(hist_conv.data(), clean_conv[n].data(), conv_slot_bytes),
              "conv history row " + std::to_string(n));
    }

    check(pool.reset(0u, stream).ok(), "restore reset");
    check(restore_gdn_spec_history(pool, 0u, history, 1u, stream).ok(), "history restore");
    check(hipStreamSynchronize(stream) == hipSuccess, "restore sync");
    {
        std::vector<StateScalar> live_rec(rec_slot_bytes / sizeof(StateScalar));
        std::vector<bf16_t> live_conv(conv_slot_bytes / sizeof(bf16_t));
        check(hipMemcpy(live_rec.data(), view.recurrent_base, rec_slot_bytes,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "restore rec read");
        check(hipMemcpy(live_conv.data(), view.conv_base, conv_slot_bytes,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "restore conv read");
        const StateScalar* rec_row =
            history.recurrent.data<StateScalar>() + 1u * history.recurrent.dim(1);
        const bf16_t* conv_row = history.conv.data<bf16_t>() + 1u * history.conv.dim(1);
        std::vector<StateScalar> want_rec(rec_slot_bytes / sizeof(StateScalar));
        std::vector<bf16_t> want_conv(conv_slot_bytes / sizeof(bf16_t));
        (void)hipMemcpy(want_rec.data(), rec_row, rec_slot_bytes, hipMemcpyDeviceToHost);
        (void)hipMemcpy(want_conv.data(), conv_row, conv_slot_bytes, hipMemcpyDeviceToHost);
        check(same_bytes(live_rec.data(), want_rec.data(), rec_slot_bytes),
              "restore recurrent exact");
        check(same_bytes(live_conv.data(), want_conv.data(), conv_slot_bytes),
              "restore conv exact");
    }

    auto set_req_rows = [&](uint32_t rows) {
        ::shelf::runtime::DeviceRequestDescriptor hreq{};
        hreq.request_handle.slot = 0u;
        hreq.request_handle.generation = 1u;
        hreq.row_begin = 0u;
        hreq.row_count = rows;
        (void)hipMemcpy(req, &hreq, sizeof(hreq), hipMemcpyHostToDevice);
    };

    shelf::gpu::Tensor parents_dev;
    check(alloc_u8(arena, 4u * sizeof(int32_t), parents_dev), "parents alloc");
    {
        std::vector<int32_t> parents(kCapture);
        for (uint32_t i = 0; i < kCapture; ++i)
            parents[i] = static_cast<int32_t>(i) - 1;
        check(hipMemcpy(parents_dev.data<uint8_t>(), parents.data(),
                        parents.size() * sizeof(int32_t), hipMemcpyHostToDevice) ==
                  hipSuccess,
              "parents upload");
        const int32_t* parents_dev_ptr =
            reinterpret_cast<const int32_t*>(parents_dev.data<uint8_t>());
        set_req_rows(kCapture);
        check(pool.reset(0u, stream).ok(), "tree chain reset");
        auto ra = make_rec_args(kCapture);
        ra.recurrent_history = history.recurrent.data<StateScalar>();
        ra.recurrent_history_row_stride =
            static_cast<uint64_t>(history.recurrent.dim(1));
        ra.capture_rows = kCapture;
        ra.row_parent = parents_dev_ptr;
        check(::shelf::kernel::launch_gdn_recurrence_f32_wmma_verify(ra, stream) ==
                  hipSuccess,
              "tree chain recurrence launch");
        auto ca = make_conv_args(kCapture);
        ca.conv_history_store = history.conv.data<bf16_t>();
        ca.conv_history_row_stride = static_cast<uint64_t>(history.conv.dim(1));
        ca.capture_rows = kCapture;
        ca.row_parent = parents_dev_ptr;
        check(::shelf::kernel::launch_gdn_conv1d_bf16_f32(ca, stream) == hipSuccess,
              "tree chain conv launch");
        check(hipStreamSynchronize(stream) == hipSuccess, "tree chain sync");
        std::vector<StateScalar> trec(rec_slot_bytes / sizeof(StateScalar));
        std::vector<bf16_t> tconv(conv_slot_bytes / sizeof(bf16_t));
        check(hipMemcpy(trec.data(), view.recurrent_base, rec_slot_bytes,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "tree chain rec read");
        check(hipMemcpy(tconv.data(), view.conv_base, conv_slot_bytes,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "tree chain conv read");
        check(same_bytes(trec.data(), clean_rec[kCapture].data(), rec_slot_bytes),
              "tree chain parents recurrence equals chain");
        check(same_bytes(tconv.data(), clean_conv[kCapture].data(), conv_slot_bytes),
              "tree chain parents conv equals chain");
    }

    {
        const int32_t parents_a[4] = {-1, 0, 1, 1};
        check(hipMemcpy(parents_dev.data<uint8_t>(), parents_a, sizeof(parents_a),
                        hipMemcpyHostToDevice) == hipSuccess,
              "parents a upload");
        const int32_t* parents_a_dev =
            reinterpret_cast<const int32_t*>(parents_dev.data<uint8_t>());
        set_req_rows(4u);
        check(pool.reset(0u, stream).ok(), "tree branch reset A");
        auto ra = make_rec_args(4u);
        ra.recurrent_history = history.recurrent.data<StateScalar>();
        ra.recurrent_history_row_stride =
            static_cast<uint64_t>(history.recurrent.dim(1));
        ra.capture_rows = kCapture;
        ra.row_parent = parents_a_dev;
        check(::shelf::kernel::launch_gdn_recurrence_f32_wmma_verify(ra, stream) ==
                  hipSuccess,
              "tree branch recurrence launch A");
        auto ca = make_conv_args(4u);
        ca.conv_history_store = history.conv.data<bf16_t>();
        ca.conv_history_row_stride = static_cast<uint64_t>(history.conv.dim(1));
        ca.capture_rows = kCapture;
        ca.row_parent = parents_a_dev;
        check(::shelf::kernel::launch_gdn_conv1d_bf16_f32(ca, stream) == hipSuccess,
              "tree branch conv launch A");
        check(hipStreamSynchronize(stream) == hipSuccess, "tree branch sync A");
        std::vector<float> rec_a(v_feat);
        std::vector<float> conv_a(conv_dim);
        check(hipMemcpy(rec_a.data(), out.data<float>() + 3u * v_feat,
                        v_feat * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
              "tree branch rec row3 read");
        check(hipMemcpy(conv_a.data(), conv_out.data<float>() + 3u * conv_dim,
                        conv_dim * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
              "tree branch conv row3 read");

        // Only row 1 is a parent of a non-adjacent child. Verify that
        // masking the other snapshots preserves the branch result and leaves
        // their history slots untouched.
        shelf::gpu::Tensor capture_mask;
        check(alloc_u8(arena, 4u * sizeof(uint32_t), capture_mask), "tree capture mask alloc");
        const uint32_t mask[4] = {0u, 1u, 0u, 0u};
        check(hipMemcpy(capture_mask.data<uint8_t>(), mask, sizeof(mask), hipMemcpyHostToDevice) == hipSuccess,
              "tree capture mask upload");
        check(hipMemset(history.recurrent.data<StateScalar>(), 0x7f,
                        4u * rec_slot_bytes) == hipSuccess, "tree history sentinel");
        check(pool.reset(0u, stream).ok(), "tree masked reset");
        ra.recurrent_capture_mask = reinterpret_cast<const uint32_t*>(capture_mask.data<uint8_t>());
        check(::shelf::kernel::launch_gdn_recurrence_f32_wmma_verify(ra, stream) == hipSuccess,
              "tree masked recurrence launch");
        check(hipStreamSynchronize(stream) == hipSuccess, "tree masked sync");
        std::vector<float> masked(v_feat);
        check(hipMemcpy(masked.data(), out.data<float>() + 3u * v_feat,
                        v_feat * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
              "tree masked branch read");
        check(same_bytes(masked.data(), rec_a.data(), v_feat * sizeof(float)),
              "tree masked branch equals full history");
        for (uint32_t row : {0u, 2u, 3u}) {
            uint16_t sentinel = 0u;
            const StateScalar* slot = history.recurrent.data<StateScalar>() +
                static_cast<std::size_t>(row) * history.recurrent.dim(1);
            check(hipMemcpy(&sentinel, slot, sizeof(sentinel), hipMemcpyDeviceToHost) == hipSuccess &&
                      sentinel == 0x7f7fu, "tree unmarked history unchanged");
        }

        auto copy_row3_to_row2 = [&](auto* base, uint32_t stride, std::size_t bytes) {
            return hipMemcpy(base + static_cast<std::size_t>(2u) * stride,
                             base + static_cast<std::size_t>(3u) * stride,
                             static_cast<std::size_t>(stride) * bytes,
                             hipMemcpyDeviceToDevice) == hipSuccess;
        };
        check(copy_row3_to_row2(q.data<float>(), q_feat, sizeof(float)),
              "copy q row");
        check(copy_row3_to_row2(kk.data<float>(), q_feat, sizeof(float)),
              "copy k row");
        check(copy_row3_to_row2(v.data<bf16_t>(), v_feat, sizeof(bf16_t)),
              "copy v row");
        check(copy_row3_to_row2(a.data<bf16_t>(), kNumVHeads, sizeof(bf16_t)),
              "copy a row");
        check(copy_row3_to_row2(b.data<bf16_t>(), kNumVHeads, sizeof(bf16_t)),
              "copy b row");
        check(copy_row3_to_row2(conv_in.data<bf16_t>(), conv_dim, sizeof(bf16_t)),
              "copy conv row");

        set_req_rows(4u);
        check(pool.reset(0u, stream).ok(), "tree branch reset B");
        auto rb = make_rec_args(4u);
        check(::shelf::kernel::launch_gdn_recurrence_f32_wmma_verify(rb, stream) ==
                  hipSuccess,
              "tree branch recurrence launch B");
        auto cb = make_conv_args(4u);
        check(::shelf::kernel::launch_gdn_conv1d_bf16_f32(cb, stream) == hipSuccess,
              "tree branch conv launch B");
        check(hipStreamSynchronize(stream) == hipSuccess, "tree branch sync B");
        std::vector<float> rec_b(v_feat);
        std::vector<float> conv_b(conv_dim);
        check(hipMemcpy(rec_b.data(), out.data<float>() + 2u * v_feat,
                        v_feat * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
              "tree branch rec row2 read");
        check(hipMemcpy(conv_b.data(), conv_out.data<float>() + 2u * conv_dim,
                        conv_dim * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
              "tree branch conv row2 read");
        check(same_bytes(rec_a.data(), rec_b.data(), v_feat * sizeof(float)),
              "tree branch parent recurrence equals chain control");
        check(same_bytes(conv_a.data(), conv_b.data(), conv_dim * sizeof(float)),
              "tree branch parent conv equals chain control");
    }

    constexpr uint32_t commit_capacity = shelf::kernel::GdnCommitBatch::capacity;
    for (const uint32_t request_count : {1u, 8u, 9u, 16u, 17u, commit_capacity}) {
        constexpr uint32_t pool_slots = commit_capacity + 1u;
        constexpr uint32_t kBatchLayers = 2u;
        const uint32_t kBatchTotalRows = 3u * request_count;
        std::vector<uint32_t> row_begins(request_count), row_counts(request_count), hist_rows(request_count);
        for (uint32_t i = 0; i < request_count; ++i) {
            row_begins[i] = i * 3u;
            row_counts[i] = (i + 1u) % 4u;
            hist_rows[i] = row_begins[i] + (row_counts[i] ? row_counts[i] - 1u : 0u);
        }

        const GdnStatePoolLayout blayout =
            GdnStatePoolLayout::make(kBatchLayers, conv_dim, 3u, 2u, kHeadK, kHeadV);
        auto bpool_seq_res = GdnStatePool::create(arena, pool_slots, blayout);
        auto bpool_bat_res = GdnStatePool::create(arena, pool_slots, blayout);
        check(bpool_seq_res.ok() && bpool_bat_res.ok(), "batch commit pools create");
        if (bpool_seq_res.ok() && bpool_bat_res.ok()) {
            GdnStatePool bpool_seq = bpool_seq_res.release();
            GdnStatePool bpool_bat = bpool_bat_res.release();
            for (uint32_t s = 0u; s < pool_slots; ++s) {
                check(bpool_seq.initialize(s, stream).ok() && bpool_bat.initialize(s, stream).ok(),
                      "batch commit pool init");
            }
            auto bhist_res = create_gdn_spec_history(arena, bpool_seq, kBatchTotalRows, false);
            check(bhist_res.ok(), "batch conv history create");
            const GdnStatePoolDeviceView sv = bpool_seq.device_view();
            const GdnStatePoolDeviceView bv = bpool_bat.device_view();
            const std::size_t rec_total =
                static_cast<std::size_t>(pool_slots) * sv.recurrent_slot_stride;
            const std::size_t conv_total =
                static_cast<std::size_t>(pool_slots) * sv.conv_slot_stride;
            const std::size_t hist_conv_total =
                static_cast<std::size_t>(kBatchTotalRows) * bhist_res.value().conv.dim(1);
            std::vector<StateScalar> init_rec(rec_total);
            std::vector<bf16_t> init_conv(conv_total);
            std::vector<bf16_t> hist_conv_data(hist_conv_total);
            uint32_t bseed = 0x51a7c0deu;
            for (StateScalar& x : init_rec) x = randf(bseed) * 0.25f;
            for (bf16_t& x : init_conv) x = randb(bseed);
            for (bf16_t& x : hist_conv_data) x = randb(bseed);
            check(hipMemcpy(sv.recurrent_base, init_rec.data(), rec_total * sizeof(StateScalar),
                            hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(bv.recurrent_base, init_rec.data(), rec_total * sizeof(StateScalar),
                            hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(sv.conv_base, init_conv.data(), conv_total * sizeof(bf16_t),
                            hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(bv.conv_base, init_conv.data(), conv_total * sizeof(bf16_t),
                            hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(bhist_res.value().conv.data<bf16_t>(), hist_conv_data.data(),
                            hist_conv_total * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess,
                  "batch commit init upload");

            const std::size_t delta_lstride = static_cast<std::size_t>(kBatchTotalRows) * (2u * kHeadV);
            const std::size_t k_lstride =
                static_cast<std::size_t>(kBatchTotalRows) * 2u * kHeadK;
            const std::size_t a_lstride =
                static_cast<std::size_t>(kBatchTotalRows) * 2u;
            shelf::gpu::Tensor d_delta, d_k, d_a, d_descs;
            check(alloc_f32(arena, {kBatchLayers * delta_lstride}, d_delta) &&
                  alloc_f32(arena, {kBatchLayers * k_lstride}, d_k) &&
                  alloc_f32(arena, {kBatchLayers * a_lstride}, d_a) &&
                  alloc_u8(arena, request_count * sizeof(::shelf::runtime::DeviceRequestDescriptor),
                           d_descs),
                  "batch compact log alloc");
            std::vector<float> h_delta(kBatchLayers * delta_lstride);
            std::vector<float> h_k(kBatchLayers * k_lstride);
            std::vector<float> h_a(kBatchLayers * a_lstride);
            for (float& x : h_delta) x = randf(bseed) * 0.3f;
            for (float& x : h_k) x = randf(bseed) * 0.3f;
            for (float& x : h_a) x = 0.5f + 0.4f * std::fabs(randf(bseed));
            check(hipMemcpy(d_delta.data<float>(), h_delta.data(), h_delta.size() * sizeof(float),
                            hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(d_k.data<float>(), h_k.data(), h_k.size() * sizeof(float),
                            hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(d_a.data<float>(), h_a.data(), h_a.size() * sizeof(float),
                            hipMemcpyHostToDevice) == hipSuccess,
                  "batch compact log upload");

            ::shelf::execution::GdnCompactLogDeviceView compact{};
            compact.delta = d_delta.data<float>();
            compact.k = d_k.data<float>();
            compact.a = d_a.data<float>();
            compact.delta_layer_stride = delta_lstride;
            compact.k_layer_stride = k_lstride;
            compact.a_layer_stride = a_lstride;

            std::vector<::shelf::runtime::DeviceRequestDescriptor> hdescs(request_count);
            shelf::kernel::GdnCommitBatch commits{};
            commits.count = request_count;
            std::vector<::shelf::runtime::GdnConvRestoreEntry> restores(request_count);
            for (uint32_t s = 0u; s < request_count; ++s) {
                const uint32_t slot = (3u + 7u * s) % pool_slots;
                hdescs[s].request_handle.slot = slot;
                hdescs[s].request_handle.generation = 1u;
                hdescs[s].row_begin = row_begins[s];
                hdescs[s].row_count = row_counts[s];
                commits.entries[s] = {slot, row_begins[s], row_counts[s]};
                restores[s].slot = slot;
                restores[s].history_row = hist_rows[s];
            }
            auto* d_desc_ptr = reinterpret_cast<::shelf::runtime::DeviceRequestDescriptor*>(
                d_descs.data<uint8_t>());
            check(hipMemcpy(d_desc_ptr, hdescs.data(),
                            hdescs.size() * sizeof(::shelf::runtime::DeviceRequestDescriptor),
                            hipMemcpyHostToDevice) == hipSuccess,
                  "batch descs upload");

            for (uint32_t s = 0u; s < request_count; ++s) {
                check(::shelf::runtime::restore_gdn_spec_conv(
                          bpool_seq, hdescs[s].request_handle.slot, bhist_res.value(), hist_rows[s], stream).ok(),
                      "seq conv restore");
                if (row_counts[s] == 0u) continue;
                check(::shelf::runtime::commit_gdn_compact_log(
                          bpool_seq, hdescs[s].request_handle.slot, compact, d_desc_ptr + s, row_counts[s], 1u,
                          stream, nullptr, 0u, true).ok(),
                      "seq compact commit");
            }
            check(::shelf::runtime::restore_gdn_spec_conv_batch(
                      bpool_bat, bhist_res.value(), restores.data(), request_count, stream).ok(),
                  "batch conv restore");
            check(::shelf::runtime::commit_gdn_compact_log_batch(
                      bpool_bat, compact, commits, 1u, stream, true).ok(),
                  "batch compact commit");
            auto commit = [&](const shelf::kernel::GdnCommitBatch& batch) {
                return ::shelf::runtime::commit_gdn_compact_log_batch(
                    bpool_bat, compact, batch, 1u, stream, true);
            };
            shelf::kernel::GdnCommitBatch invalid{};
            check(commit(invalid).ok(), "empty commit");
            invalid.count = 1;
            invalid.entries[0] = {0, kBatchTotalRows, 0};
            check(commit(invalid).ok(), "single empty commit");
            invalid.entries[0].row_count = 1;
            check(!commit(invalid).ok(), "commit rejects truncated log");
            invalid.count = invalid.capacity + 1;
            check(!commit(invalid).ok(), "commit rejects oversized descriptor batch");
            invalid = commits;
            invalid.count = 2u;
            invalid.entries[1].slot = invalid.entries[0].slot;
            check(!commit(invalid).ok(), "commit rejects duplicate slots");
            auto duplicate = restores;
            duplicate.push_back(duplicate.front());
            check(!::shelf::runtime::restore_gdn_spec_conv_batch(
                      bpool_bat, bhist_res.value(), duplicate.data(), static_cast<uint32_t>(duplicate.size()), stream).ok(),
                  "conv restore rejects duplicate destinations");
            check(::shelf::runtime::restore_gdn_spec_conv_batch(
                      bpool_bat, bhist_res.value(), nullptr, 0, stream).ok(),
                  "empty conv restore");
            auto out_of_range = hdescs.front();
            out_of_range.row_begin = kBatchTotalRows;
            check(hipMemcpyAsync(d_desc_ptr, &out_of_range, sizeof(out_of_range),
                                 hipMemcpyHostToDevice, stream) == hipSuccess,
                  "upload descriptor at log boundary");
            for (bool exact : {false, true}) {
                check(::shelf::runtime::commit_gdn_compact_log(
                          bpool_bat, out_of_range.request_handle.slot, compact, d_desc_ptr, 1u,
                          1u, stream, nullptr, 0u, exact).ok(),
                      "out-of-range descriptor leaves state unchanged");
            }
            check(hipStreamSynchronize(stream) == hipSuccess, "batch commit sync");

            std::vector<StateScalar> got_seq_rec(rec_total), got_bat_rec(rec_total);
            std::vector<bf16_t> got_seq_conv(conv_total), got_bat_conv(conv_total);
            check(hipMemcpy(got_seq_rec.data(), sv.recurrent_base, rec_total * sizeof(StateScalar),
                            hipMemcpyDeviceToHost) == hipSuccess &&
                  hipMemcpy(got_bat_rec.data(), bv.recurrent_base, rec_total * sizeof(StateScalar),
                            hipMemcpyDeviceToHost) == hipSuccess &&
                  hipMemcpy(got_seq_conv.data(), sv.conv_base, conv_total * sizeof(bf16_t),
                            hipMemcpyDeviceToHost) == hipSuccess &&
                  hipMemcpy(got_bat_conv.data(), bv.conv_base, conv_total * sizeof(bf16_t),
                            hipMemcpyDeviceToHost) == hipSuccess,
                  "batch commit readback");
            check(same_bytes(got_seq_rec.data(), got_bat_rec.data(),
                             rec_total * sizeof(StateScalar)),
                  "batched heterogeneous compact commit bit-exact with sequential");
            check(same_bytes(got_seq_conv.data(), got_bat_conv.data(),
                             conv_total * sizeof(bf16_t)),
                  "batched conv restore bit-exact with sequential");
            check(shutdown_gdn_spec_history(bhist_res.value()).ok(), "batch conv history shutdown");

            shelf::gpu::Tensor copy_src, copy_dst;
            check(alloc_u8(arena, 8192u, copy_src) && alloc_u8(arena, 8192u, copy_dst),
                  "batch copy range alloc");
            std::vector<uint8_t> hsrc(8192u), hdst(8192u, 0u);
            for (std::size_t i = 0u; i < hsrc.size(); ++i) hsrc[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
            check(hipMemcpy(copy_src.data<uint8_t>(), hsrc.data(), hsrc.size(),
                            hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemset(copy_dst.data<uint8_t>(), 0, hdst.size()) == hipSuccess,
                  "batch copy range upload");
            const ::shelf::runtime::DeviceCopyRange ranges[3] = {
                {copy_dst.data<uint8_t>() + 0u, copy_src.data<uint8_t>() + 512u, 1024u},
                {copy_dst.data<uint8_t>() + 2048u, copy_src.data<uint8_t>() + 4096u, 3072u},
                {copy_dst.data<uint8_t>() + 6001u, copy_src.data<uint8_t>() + 129u, 333u},
            };
            std::vector<::shelf::runtime::DeviceCopyRange> many(33);
            many.back() = ranges[2];
            check(::shelf::runtime::copy_device_ranges_batch(nullptr, 0, stream).ok() &&
                      ::shelf::runtime::copy_device_ranges_batch(many.data(), many.size(), stream).ok(),
                  "empty copy and multiple launch chunks");
            const ::shelf::runtime::DeviceCopyRange alias[] = {ranges[0], ranges[0]};
            check(!::shelf::runtime::copy_device_ranges_batch(alias, 2, stream).ok(),
                  "copy rejects overlapping destinations");
            check(::shelf::runtime::copy_device_ranges_batch(ranges, 3u, stream).ok() &&
                  hipStreamSynchronize(stream) == hipSuccess &&
                  hipMemcpy(hdst.data(), copy_dst.data<uint8_t>(), hdst.size(),
                            hipMemcpyDeviceToHost) == hipSuccess,
                  "batch copy range execute");
            check(same_bytes(hdst.data() + 0u, hsrc.data() + 512u, 1024u) &&
                  same_bytes(hdst.data() + 2048u, hsrc.data() + 4096u, 3072u) &&
                  same_bytes(hdst.data() + 6001u, hsrc.data() + 129u, 333u),
                  "batch copy range bit-exact aligned and unaligned");
        }
    }

    {
        constexpr uint32_t kSpecReqs = 5u;
        constexpr uint32_t kRowsPerReq = 4u;
        constexpr uint32_t kSpecTotalRows = kSpecReqs * kRowsPerReq;
        constexpr uint32_t kSpecLayers = 2u;
        constexpr uint32_t kSpecVHeads = 4u;
        constexpr uint32_t kSpecKHeads = 2u;
        const GdnStatePoolLayout slayout =
            GdnStatePoolLayout::make(kSpecLayers, conv_dim, 3u, kSpecVHeads, kHeadK, kHeadV);
        auto spool_ref_res = GdnStatePool::create(arena, kSpecReqs, slayout);
        auto spool_spec_res = GdnStatePool::create(arena, kSpecReqs, slayout);
        check(spool_ref_res.ok() && spool_spec_res.ok(), "spec write-through pools create");
        if (spool_ref_res.ok() && spool_spec_res.ok()) {
            GdnStatePool spool_ref = spool_ref_res.release();
            GdnStatePool spool_spec = spool_spec_res.release();
            for (uint32_t s = 0u; s < kSpecReqs; ++s) {
                check(spool_ref.initialize(s, stream).ok() && spool_spec.initialize(s, stream).ok(),
                      "spec write-through pool init");
            }
            const GdnStatePoolDeviceView rv = spool_ref.device_view();
            const GdnStatePoolDeviceView sv = spool_spec.device_view();
            const std::size_t rec_total = static_cast<std::size_t>(kSpecReqs) * rv.recurrent_slot_stride;
            std::vector<StateScalar> init_rec(rec_total);
            uint32_t sseed = 0x283a71u;
            for (StateScalar& x : init_rec) x = randf(sseed) * 0.25f;
            check(hipMemcpy(rv.recurrent_base, init_rec.data(), rec_total * sizeof(StateScalar),
                            hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(sv.recurrent_base, init_rec.data(), rec_total * sizeof(StateScalar),
                            hipMemcpyHostToDevice) == hipSuccess,
                  "spec write-through init upload");

            const std::size_t q_stride = kSpecKHeads * kHeadK;
            const std::size_t v_stride = kSpecVHeads * kHeadV;
            const std::size_t delta_lstride = static_cast<std::size_t>(kSpecTotalRows) * v_stride;
            const std::size_t k_lstride = static_cast<std::size_t>(kSpecTotalRows) * kSpecVHeads * kHeadK;
            const std::size_t a_lstride = static_cast<std::size_t>(kSpecTotalRows) * kSpecVHeads;
            shelf::gpu::Tensor d_q, d_k, d_v, d_a, d_b, d_dt, d_alog, d_out;
            shelf::gpu::Tensor d_cdelta_ref, d_ck_ref, d_ca_ref;
            shelf::gpu::Tensor d_cdelta_spec, d_ck_spec, d_ca_spec, d_reqs;
            check(alloc_f32(arena, {kSpecTotalRows * q_stride}, d_q) &&
                  alloc_f32(arena, {kSpecTotalRows * q_stride}, d_k) &&
                  alloc_u8(arena, kSpecTotalRows * v_stride * sizeof(bf16_t), d_v) &&
                  alloc_u8(arena, kSpecTotalRows * kSpecVHeads * sizeof(bf16_t), d_a) &&
                  alloc_u8(arena, kSpecTotalRows * kSpecVHeads * sizeof(bf16_t), d_b) &&
                  alloc_u8(arena, kSpecVHeads * sizeof(bf16_t), d_dt) &&
                  alloc_u8(arena, kSpecVHeads * sizeof(bf16_t), d_alog) &&
                  alloc_f32(arena, {kSpecTotalRows * v_stride}, d_out) &&
                  alloc_f32(arena, {kSpecLayers * delta_lstride}, d_cdelta_ref) &&
                  alloc_f32(arena, {kSpecLayers * k_lstride}, d_ck_ref) &&
                  alloc_f32(arena, {kSpecLayers * a_lstride}, d_ca_ref) &&
                  alloc_f32(arena, {kSpecLayers * delta_lstride}, d_cdelta_spec) &&
                  alloc_f32(arena, {kSpecLayers * k_lstride}, d_ck_spec) &&
                  alloc_f32(arena, {kSpecLayers * a_lstride}, d_ca_spec) &&
                  alloc_u8(arena, kSpecReqs * sizeof(::shelf::runtime::DeviceRequestDescriptor), d_reqs),
                  "spec write-through tensors alloc");

            std::vector<float> h_q(kSpecTotalRows * q_stride), h_k(kSpecTotalRows * q_stride);
            std::vector<bf16_t> h_v(kSpecTotalRows * v_stride);
            std::vector<bf16_t> h_a(kSpecTotalRows * kSpecVHeads), h_b(kSpecTotalRows * kSpecVHeads);
            std::vector<bf16_t> h_dt(kSpecVHeads), h_alog(kSpecVHeads);
            for (float& x : h_q) x = randf(sseed) * 0.12f;
            for (float& x : h_k) x = randf(sseed) * 0.12f;
            for (bf16_t& x : h_v) x = randb(sseed);
            for (bf16_t& x : h_b) x = randb(sseed);
            for (uint32_t vh = 0u; vh < kSpecVHeads; ++vh) {
                h_dt[vh] = bf16_t{shelf::f32_to_bf16_rne(vh == 1u ? 3.5f : -2.0f)};
                h_alog[vh] = bf16_t{shelf::f32_to_bf16_rne(vh == 1u ? 0.5f : -1.5f)};
            }
            for (uint32_t row = 0u; row < kSpecTotalRows; ++row) {
                for (uint32_t vh = 0u; vh < kSpecVHeads; ++vh) {
                    h_a[row * kSpecVHeads + vh] =
                        bf16_t{shelf::f32_to_bf16_rne(vh == 1u ? 2.0f : -1.0f)};
                }
            }
            h_a[(kSpecTotalRows - kRowsPerReq) * kSpecVHeads] =
                bf16_t{shelf::f32_to_bf16_rne(128.f)};
            std::vector<::shelf::runtime::DeviceRequestDescriptor> h_reqs(kSpecReqs);
            for (uint32_t r = 0u; r < kSpecReqs; ++r) {
                h_reqs[r].request_handle.slot = r;
                h_reqs[r].request_handle.generation = 1u;
                h_reqs[r].row_begin = r * kRowsPerReq;
                h_reqs[r].row_count = kRowsPerReq;
            }
            check(hipMemcpy(d_q.data<float>(), h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(d_k.data<float>(), h_k.data(), h_k.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(d_v.data<uint8_t>(), h_v.data(), h_v.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(d_a.data<uint8_t>(), h_a.data(), h_a.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(d_b.data<uint8_t>(), h_b.data(), h_b.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(d_dt.data<uint8_t>(), h_dt.data(), h_dt.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(d_alog.data<uint8_t>(), h_alog.data(), h_alog.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(d_reqs.data<uint8_t>(), h_reqs.data(),
                            h_reqs.size() * sizeof(::shelf::runtime::DeviceRequestDescriptor),
                            hipMemcpyHostToDevice) == hipSuccess,
                  "spec write-through inputs upload");

            auto run_verify_layers = [&](const GdnStatePoolDeviceView& pv, float* cd, float* ck,
                                         float* ca, uint32_t skip_mode) {
                for (uint32_t li = 0u; li < kSpecLayers; ++li) {
                    shelf::kernel::GdnRecurrenceArgs args{};
                    args.q = d_q.data<float>();
                    args.k = d_k.data<float>();
                    args.v = reinterpret_cast<const bf16_t*>(d_v.data<uint8_t>());
                    args.a = reinterpret_cast<const bf16_t*>(d_a.data<uint8_t>());
                    args.b = reinterpret_cast<const bf16_t*>(d_b.data<uint8_t>());
                    args.dt_bias = reinterpret_cast<const bf16_t*>(d_dt.data<uint8_t>());
                    args.a_log = reinterpret_cast<const bf16_t*>(d_alog.data<uint8_t>());
                    args.recurrent_state = pv.recurrent_base;
                    args.output = d_out.data<float>();
                    args.requests = reinterpret_cast<const ::shelf::runtime::DeviceRequestDescriptor*>(
                        d_reqs.data<uint8_t>());
                    args.num_requests = kSpecReqs;
                    args.actual_rows = kSpecTotalRows;
                    args.max_request_rows = kRowsPerReq;
                    args.q_row_stride = static_cast<uint32_t>(q_stride);
                    args.k_row_stride = static_cast<uint32_t>(q_stride);
                    args.v_row_stride = static_cast<uint32_t>(v_stride);
                    args.a_row_stride = kSpecVHeads;
                    args.b_row_stride = kSpecVHeads;
                    args.output_row_stride = static_cast<uint32_t>(v_stride);
                    args.state_index = li;
                    args.max_sequences = kSpecReqs;
                    args.num_gdn_states = kSpecLayers;
                    args.key_heads = kSpecKHeads;
                    args.num_v_heads = kSpecVHeads;
                    args.head_k = kHeadK;
                    args.head_v = kHeadV;
                    args.recurrent_slot_stride = pv.recurrent_slot_stride;
                    args.recurrent_layer_stride = pv.recurrent_layer_stride;
                    args.compact_delta = cd;
                    args.compact_k = ck;
                    args.compact_a = ca;
                    args.compact_delta_layer_stride = delta_lstride;
                    args.compact_k_layer_stride = k_lstride;
                    args.compact_a_layer_stride = a_lstride;
                    args.skip_state_store = skip_mode;
                    if (skip_mode == 2u) {
                        auto short_log = args;
                        --short_log.compact_a_layer_stride;
                        check(shelf::kernel::launch_gdn_recurrence_f32_decode_vec_verify(short_log, stream) ==
                                  hipErrorInvalidValue, "投機書き戻し用のログ容量不足を拒否する");
                    }
                    check(shelf::kernel::launch_gdn_recurrence_f32_decode_vec_verify(args, stream) ==
                              hipSuccess,
                          "spec write-through verify launch");
                }
            };
            run_verify_layers(rv, d_cdelta_ref.data<float>(), d_ck_ref.data<float>(),
                              d_ca_ref.data<float>(), 1u);
            run_verify_layers(sv, d_cdelta_spec.data<float>(), d_ck_spec.data<float>(),
                              d_ca_spec.data<float>(), 2u);

            const uint32_t committed_rows[kSpecReqs] = {4u, 3u, 2u, 1u, 1u};
            std::vector<float> markers(kSpecLayers * a_lstride);
            check(hipMemcpy(markers.data(), d_ca_spec.data<float>(), markers.size() * sizeof(float),
                            hipMemcpyDeviceToHost) == hipSuccess && markers[0] < 0.f &&
                      markers[1] >= 0.f && markers[(kSpecTotalRows - kRowsPerReq) * kSpecVHeads] == 0.f,
                  "減衰係数に応じてヘッドごとに投機書き戻しを選択する");
            shelf::kernel::GdnCommitBatch ref_commits{};
            shelf::kernel::GdnCommitBatch spec_commits{};
            ref_commits.count = kSpecReqs;
            spec_commits.count = kSpecReqs;
            spec_commits.anchor_write = true;
            for (uint32_t r = 0u; r < kSpecReqs; ++r) {
                ref_commits.entries[r] = {r, r * kRowsPerReq, committed_rows[r]};
                spec_commits.entries[r] = {r, r * kRowsPerReq, committed_rows[r]};
            }
            ::shelf::execution::GdnCompactLogDeviceView ref_log{};
            ref_log.delta = d_cdelta_ref.data<float>();
            ref_log.k = d_ck_ref.data<float>();
            ref_log.a = d_ca_ref.data<float>();
            ref_log.delta_layer_stride = delta_lstride;
            ref_log.k_layer_stride = k_lstride;
            ref_log.a_layer_stride = a_lstride;
            ::shelf::execution::GdnCompactLogDeviceView spec_log{};
            spec_log.delta = d_cdelta_spec.data<float>();
            spec_log.k = d_ck_spec.data<float>();
            spec_log.a = d_ca_spec.data<float>();
            spec_log.delta_layer_stride = delta_lstride;
            spec_log.k_layer_stride = k_lstride;
            spec_log.a_layer_stride = a_lstride;

            auto invalid = spec_commits;
            invalid.entries[0].row_count = 0u;
            check(!::shelf::runtime::commit_gdn_compact_log_batch(
                      spool_spec, spec_log, invalid, kSpecKHeads, stream, true).ok(),
                  "先頭行を書き込んだ要求の確定行数 0 を拒否する");
            check(!::shelf::runtime::commit_gdn_compact_log_batch(
                      spool_spec, spec_log, spec_commits, kSpecKHeads, stream, false).ok(),
                  "先頭行の書き込みと非厳密な再生の組み合わせを拒否する");
            check(::shelf::runtime::commit_gdn_compact_log_batch(
                      spool_ref, ref_log, ref_commits, kSpecKHeads, stream, true)
                      .ok(),
                  "spec write-through reference commit");
            check(::shelf::runtime::commit_gdn_compact_log_batch(
                      spool_spec, spec_log, spec_commits, kSpecKHeads, stream, true)
                      .ok(),
                  "先頭行の書き込み後に受理分だけ再生する");
            check(hipStreamSynchronize(stream) == hipSuccess, "spec write-through sync");

            std::vector<StateScalar> got_ref(rec_total), got_spec(rec_total);
            check(hipMemcpy(got_ref.data(), rv.recurrent_base, rec_total * sizeof(StateScalar),
                            hipMemcpyDeviceToHost) == hipSuccess &&
                  hipMemcpy(got_spec.data(), sv.recurrent_base, rec_total * sizeof(StateScalar),
                            hipMemcpyDeviceToHost) == hipSuccess,
                  "spec write-through readback");
            double max_diff = 0.0;
            for (std::size_t i = 0u; i < rec_total; ++i) {
                if (!std::isfinite(got_spec[i]) || !std::isfinite(got_ref[i])) {
                    max_diff = INFINITY;
                    break;
                }
                max_diff = std::max(max_diff, std::fabs(static_cast<double>(got_ref[i]) -
                                                        static_cast<double>(got_spec[i])));
            }
            check(max_diff == 0.0 &&
                      same_bytes(got_ref.data(), got_spec.data(), rec_total * sizeof(StateScalar)),
                  "全受理・部分受理・受理なしの全スロットが前方再生とビット一致する");
        }
    }

    check(shutdown_gdn_spec_history(history).ok(), "history shutdown");
    shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));
    check(arena.shutdown().ok(), "arena shutdown");
    std::printf("test_gdn_spec_history: failed=%d\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
