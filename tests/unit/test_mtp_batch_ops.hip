#include <shelf/core/memory/arena.h>
#include <shelf/inference/state/ple_conv_state_pool.h>
#include <shelf/inference/state/qsa_state_pool.h>
#include <shelf/inference/state/spec_state_history.h>
#include <shelf/kernels/fused/mtp_batch_ops.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", msg.c_str());
    }
}

void test_restore_spec_state_batch(hipStream_t stream) {
    auto arena_res = shelf::gpu::GpuArena::create(0, 64ull * 1024ull * 1024ull);
    check(arena_res.ok(), "arena create");
    if (!arena_res.ok()) return;
    shelf::gpu::GpuArena arena = arena_res.release();

    const uint32_t max_slots = 16u;
    const uint32_t qsa_states = 10u;
    const uint32_t head_dim = 256u;
    const uint32_t compress_ratio = 4u;
    const uint32_t max_blocks = 8u;
    const uint32_t ple_states = 2u;
    const uint32_t ple_channels = 256u;
    const uint32_t history_rows = 48u;

    const auto qsa_layout = shelf::state::QsaKeyStatePoolLayout::make(
        qsa_states, head_dim, compress_ratio, max_blocks);
    const auto ple_layout = shelf::state::PleConvStatePoolLayout::make(
        ple_states, ple_channels);

    auto qsa_ref_res = shelf::state::QsaKeyStatePool::create(arena, max_slots, qsa_layout);
    auto qsa_bat_res = shelf::state::QsaKeyStatePool::create(arena, max_slots, qsa_layout);
    auto ple_ref_res = shelf::state::PleConvStatePool::create(arena, max_slots, ple_layout);
    auto ple_bat_res = shelf::state::PleConvStatePool::create(arena, max_slots, ple_layout);
    check(qsa_ref_res.ok() && qsa_bat_res.ok() && ple_ref_res.ok() && ple_bat_res.ok(),
          "pool create");
    if (!qsa_ref_res.ok() || !qsa_bat_res.ok() || !ple_ref_res.ok() || !ple_bat_res.ok()) return;

    auto qsa_ref = qsa_ref_res.release();
    auto qsa_bat = qsa_bat_res.release();
    auto ple_ref = ple_ref_res.release();
    auto ple_bat = ple_bat_res.release();

    for (uint32_t s = 0u; s < max_slots; ++s) {
        check(qsa_ref.initialize(s, stream).ok(), "qsa ref init");
        check(qsa_bat.initialize(s, stream).ok(), "qsa bat init");
        check(ple_ref.initialize(s, stream).ok(), "ple ref init");
        check(ple_bat.initialize(s, stream).ok(), "ple bat init");
    }

    shelf::state::SpecStatePools ref_pools{&qsa_ref, &ple_ref};
    auto hist_res = shelf::state::create_spec_state_history(arena, ref_pools, history_rows, false);
    check(hist_res.ok(), "create spec history");
    if (!hist_res.ok()) return;
    auto hist = hist_res.release();

    const auto qv_ref = qsa_ref.device_view();
    const auto qv_bat = qsa_bat.device_view();
    const auto pv_ref = ple_ref.device_view();
    const auto pv_bat = ple_bat.device_view();

    const std::size_t qsa_partial_total =
        static_cast<std::size_t>(max_slots) * qv_ref.partial_slot_stride;
    const std::size_t qsa_count_total =
        static_cast<std::size_t>(max_slots) * qv_ref.count_slot_stride;
    const std::size_t ple_total =
        static_cast<std::size_t>(max_slots) * pv_ref.slot_stride;

    std::vector<uint16_t> init_qsa_partial(qsa_partial_total);
    std::vector<uint32_t> init_qsa_counts(qsa_count_total);
    std::vector<uint16_t> init_ple(ple_total);
    for (std::size_t i = 0u; i < qsa_partial_total; ++i)
        init_qsa_partial[i] = static_cast<uint16_t>(0x1000u + (i * 17u) % 4093u);
    for (std::size_t i = 0u; i < qsa_count_total; ++i)
        init_qsa_counts[i] = static_cast<uint32_t>(1000u + i);
    for (std::size_t i = 0u; i < ple_total; ++i)
        init_ple[i] = static_cast<uint16_t>(0x2000u + (i * 31u) % 4093u);

    const std::size_t hist_qsa_partial_total =
        static_cast<std::size_t>(qsa_states) * hist.qsa.partial_state_stride;
    const std::size_t hist_qsa_count_total =
        static_cast<std::size_t>(qsa_states) * hist.qsa.count_state_stride;
    const std::size_t hist_ple_total =
        static_cast<std::size_t>(ple_states) * hist.ple.state_stride;
    std::vector<uint16_t> host_hist_qsa_partial(hist_qsa_partial_total);
    std::vector<uint32_t> host_hist_qsa_counts(hist_qsa_count_total);
    std::vector<uint16_t> host_hist_ple(hist_ple_total);
    for (std::size_t i = 0u; i < hist_qsa_partial_total; ++i)
        host_hist_qsa_partial[i] = static_cast<uint16_t>(0x5000u + (i * 23u) % 8191u);
    for (std::size_t i = 0u; i < hist_qsa_count_total; ++i)
        host_hist_qsa_counts[i] = static_cast<uint32_t>(70000u + i * 3u);
    for (std::size_t i = 0u; i < hist_ple_total; ++i)
        host_hist_ple[i] = static_cast<uint16_t>(0x7000u + (i * 29u) % 8191u);

    check(hipMemcpy(qv_ref.partial_base, init_qsa_partial.data(),
                    qsa_partial_total * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess,
          "upload qsa ref partial");
    check(hipMemcpy(qv_bat.partial_base, init_qsa_partial.data(),
                    qsa_partial_total * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess,
          "upload qsa bat partial");
    check(hipMemcpy(qv_ref.pool_count_base, init_qsa_counts.data(),
                    qsa_count_total * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess,
          "upload qsa ref counts");
    check(hipMemcpy(qv_bat.pool_count_base, init_qsa_counts.data(),
                    qsa_count_total * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess,
          "upload qsa bat counts");
    check(hipMemcpy(pv_ref.base, init_ple.data(),
                    ple_total * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess,
          "upload ple ref");
    check(hipMemcpy(pv_bat.base, init_ple.data(),
                    ple_total * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess,
          "upload ple bat");
    check(hipMemcpy(hist.qsa.partial, host_hist_qsa_partial.data(),
                    hist_qsa_partial_total * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess,
          "upload hist qsa partial");
    check(hipMemcpy(hist.qsa.counts, host_hist_qsa_counts.data(),
                    hist_qsa_count_total * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess,
          "upload hist qsa counts");
    check(hipMemcpy(hist.ple.store, host_hist_ple.data(),
                    hist_ple_total * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess,
          "upload hist ple");

    const uint32_t test_slots[] = {0u, 2u, 5u, 7u, 9u, 11u, 14u, 15u};
    const uint32_t test_rows[] = {1u, 7u, 14u, 20u, 25u, 33u, 40u, 47u};
    constexpr uint32_t kCount = 8u;

    for (uint32_t i = 0u; i < kCount; ++i) {
        check(shelf::state::restore_spec_state(
                  ref_pools, test_slots[i], hist, test_rows[i], stream).ok(),
              "reference restore_spec_state");
    }

    shelf::kernel::MtpRestoreSpecStateBatchArgs args{};
    args.count = kCount;
    for (uint32_t i = 0u; i < kCount; ++i) {
        args.slots[i] = test_slots[i];
        args.rows[i] = test_rows[i];
    }
    args.qsa_partial_base = reinterpret_cast<uint16_t*>(qv_bat.partial_base);
    args.qsa_hist_partial = reinterpret_cast<const uint16_t*>(hist.qsa.partial);
    args.qsa_pool_count_base = qv_bat.pool_count_base;
    args.qsa_partial_count_base = qv_bat.partial_count_base;
    args.qsa_hist_counts = hist.qsa.counts;
    args.qsa_num_states = qv_bat.num_qsa_states;
    args.qsa_partial_elems = qv_bat.compress_ratio * qv_bat.head_dim;
    args.qsa_partial_slot_stride = qv_bat.partial_slot_stride;
    args.qsa_partial_layer_stride = qv_bat.partial_layer_stride;
    args.qsa_hist_partial_state_stride = hist.qsa.partial_state_stride;
    args.qsa_count_slot_stride = qv_bat.count_slot_stride;
    args.qsa_count_layer_stride = qv_bat.count_layer_stride;
    args.qsa_hist_count_state_stride = hist.qsa.count_state_stride;
    args.ple_base = reinterpret_cast<uint16_t*>(pv_bat.base);
    args.ple_hist_store = reinterpret_cast<const uint16_t*>(hist.ple.store);
    args.ple_num_states = ple_bat.num_ple_states();
    args.ple_history_elems =
        static_cast<uint32_t>(pv_bat.history_stride * shelf::kernel::kPleConvHistory);
    args.ple_slot_stride = pv_bat.slot_stride;
    args.ple_layer_stride = pv_bat.layer_stride;
    args.ple_hist_state_stride = hist.ple.state_stride;

    check(shelf::kernel::launch_mtp_restore_spec_state_batch(args, stream).ok(),
          "batched restore_spec_state");
    check(hipStreamSynchronize(stream) == hipSuccess, "sync restore");

    std::vector<uint16_t> out_qsa_ref(qsa_partial_total), out_qsa_bat(qsa_partial_total);
    std::vector<uint32_t> out_cnt_ref(qsa_count_total), out_cnt_bat(qsa_count_total);
    std::vector<uint16_t> out_ple_ref(ple_total), out_ple_bat(ple_total);
    check(hipMemcpy(out_qsa_ref.data(), qv_ref.partial_base,
                    qsa_partial_total * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess,
          "download qsa ref");
    check(hipMemcpy(out_qsa_bat.data(), qv_bat.partial_base,
                    qsa_partial_total * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess,
          "download qsa bat");
    check(hipMemcpy(out_cnt_ref.data(), qv_ref.pool_count_base,
                    qsa_count_total * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess,
          "download cnt ref");
    check(hipMemcpy(out_cnt_bat.data(), qv_bat.pool_count_base,
                    qsa_count_total * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess,
          "download cnt bat");
    check(hipMemcpy(out_ple_ref.data(), pv_ref.base,
                    ple_total * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess,
          "download ple ref");
    check(hipMemcpy(out_ple_bat.data(), pv_bat.base,
                    ple_total * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess,
          "download ple bat");

    check(out_qsa_ref == out_qsa_bat, "qsa partial bit-exact parity");
    check(out_cnt_ref == out_cnt_bat, "qsa counts bit-exact parity");
    check(out_ple_ref == out_ple_bat, "ple conv bit-exact parity");
    check(out_qsa_bat != init_qsa_partial, "qsa partial actually mutated");
    check(out_cnt_bat != init_qsa_counts, "qsa counts actually mutated");
    check(out_ple_bat != init_ple, "ple conv actually mutated");

    args.count = 0u;
    check(shelf::kernel::launch_mtp_restore_spec_state_batch(args, stream).ok(),
          "restore zero count ok");
    args.count = shelf::kernel::kMtpBatchOpMaxEntries + 1u;
    check(!shelf::kernel::launch_mtp_restore_spec_state_batch(args, stream).ok(),
          "restore overflow rejected");
}

void test_depth_handoff(hipStream_t stream) {
    constexpr uint32_t kBatch = 16u;
    constexpr uint32_t kSrcRows = 48u;
    constexpr uint32_t kRowBytes = 4099u;

    std::vector<int32_t> sampled(kBatch);
    for (uint32_t i = 0u; i < kBatch; ++i) sampled[i] = 10000 + static_cast<int32_t>(i * 97u);

    std::vector<uint8_t> hidden_src(static_cast<std::size_t>(kSrcRows) * kRowBytes);
    for (std::size_t i = 0u; i < hidden_src.size(); ++i) {
        hidden_src[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xFFu);
    }

    int32_t* d_sampled = nullptr;
    int32_t* d_step = nullptr;
    int32_t* d_prop = nullptr;
    uint8_t* d_hsrc = nullptr;
    uint8_t* d_hdst = nullptr;
    check(hipMalloc(&d_sampled, kBatch * sizeof(int32_t)) == hipSuccess, "malloc sampled");
    check(hipMalloc(&d_step, kBatch * sizeof(int32_t)) == hipSuccess, "malloc step");
    check(hipMalloc(&d_prop, kBatch * sizeof(int32_t)) == hipSuccess, "malloc prop");
    check(hipMalloc(&d_hsrc, hidden_src.size()) == hipSuccess, "malloc hsrc");
    check(hipMalloc(&d_hdst, static_cast<std::size_t>(kBatch) * kRowBytes) == hipSuccess,
          "malloc hdst");

    check(hipMemcpy(d_sampled, sampled.data(), kBatch * sizeof(int32_t),
                    hipMemcpyHostToDevice) == hipSuccess,
          "upload sampled");
    check(hipMemcpy(d_hsrc, hidden_src.data(), hidden_src.size(),
                    hipMemcpyHostToDevice) == hipSuccess,
          "upload hsrc");

    shelf::kernel::MtpDepthHandoffArgs args{};
    args.sampled_in = d_sampled;
    args.step_tokens_out = d_step;
    args.proposals_out = d_prop;
    args.hidden_src = d_hsrc;
    args.hidden_dst = d_hdst;
    args.count = kBatch;
    args.row_bytes = kRowBytes;
    const uint32_t mapping[kBatch] = {
        2u, 5u, 8u, 11u, 13u, 15u, 17u, 19u, 20u, 21u, 22u, 23u, 24u, 25u, 26u, 27u};
    for (uint32_t i = 0u; i < kBatch; ++i) args.src_rows[i] = mapping[i];

    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) == hipSuccess, "begin capture");
    check(shelf::kernel::launch_mtp_depth_handoff(args, stream).ok(), "capture handoff");
    check(hipStreamEndCapture(stream, &graph) == hipSuccess, "end capture");
    check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess, "instantiate handoff");
    check(hipGraphLaunch(exec, stream) == hipSuccess, "replay handoff");
    check(hipStreamSynchronize(stream) == hipSuccess, "sync handoff");

    std::vector<int32_t> out_step(kBatch, -1), out_prop(kBatch, -1);
    std::vector<uint8_t> out_hdst(static_cast<std::size_t>(kBatch) * kRowBytes, 0u);
    check(hipMemcpy(out_step.data(), d_step, kBatch * sizeof(int32_t),
                    hipMemcpyDeviceToHost) == hipSuccess,
          "download step");
    check(hipMemcpy(out_prop.data(), d_prop, kBatch * sizeof(int32_t),
                    hipMemcpyDeviceToHost) == hipSuccess,
          "download prop");
    check(hipMemcpy(out_hdst.data(), d_hdst, out_hdst.size(),
                    hipMemcpyDeviceToHost) == hipSuccess,
          "download hdst");

    check(out_step == sampled, "step tokens bit-exact parity");
    check(out_prop == sampled, "proposals bit-exact parity");
    bool hidden_match = true;
    for (uint32_t b = 0u; b < kBatch; ++b) {
        const uint8_t* expected = hidden_src.data() + static_cast<std::size_t>(mapping[b]) * kRowBytes;
        const uint8_t* actual = out_hdst.data() + static_cast<std::size_t>(b) * kRowBytes;
        if (std::memcmp(expected, actual, kRowBytes) != 0) {
            hidden_match = false;
            break;
        }
    }
    check(hidden_match, "hidden gather bit-exact parity");

    args.count = 0u;
    check(shelf::kernel::launch_mtp_depth_handoff(args, stream).ok(), "handoff zero ok");
    args.count = shelf::kernel::kMtpBatchOpMaxEntries + 1u;
    check(!shelf::kernel::launch_mtp_depth_handoff(args, stream).ok(), "handoff overflow rejected");

    (void)hipFree(d_sampled);
    (void)hipFree(d_step);
    (void)hipFree(d_prop);
    (void)hipFree(d_hsrc);
    (void)hipGraphExecDestroy(exec);
    (void)hipGraphDestroy(graph);
    (void)hipFree(d_hdst);
}

void test_sharded_argmax_handoff(uint32_t ranks) {
    using namespace shelf::kernel;
    constexpr uint32_t rows = kMtpShardedArgmaxMaxRows;
    constexpr uint32_t rounds = 64u;
    constexpr uint32_t first_slot = UINT32_MAX - 5u;
    constexpr uint32_t stride = 8u;
    struct RankData {
        float logits[rounds][rows][stride];
        int32_t sampled[rounds][rows];
        int32_t output[rounds][rows];
    };
    void* shared = nullptr;
    RankData* data = nullptr;
    constexpr unsigned flags = hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable;
    if (hipHostMalloc(&shared, mtp_sharded_argmax_buffer_bytes(), flags) != hipSuccess) {
        check(false, "allocate shared argmax epochs");
        return;
    }
    if (hipHostMalloc(&data, ranks * sizeof(RankData), flags) != hipSuccess) {
        check(false, "allocate mapped argmax test data");
        (void)hipHostFree(shared);
        return;
    }
    std::memset(shared, 0, mtp_sharded_argmax_buffer_bytes());
    auto* epochs = reinterpret_cast<uint32_t*>(
        static_cast<uint8_t*>(shared) + mtp_sharded_argmax_epochs_offset());
    auto* aborted = reinterpret_cast<uint32_t*>(
        static_cast<uint8_t*>(shared) + mtp_sharded_argmax_aborted_offset());
    hipStream_t streams[4]{};
    MtpShardedArgmaxHandoffArgs args[4]{};
    RankData* mapped[4]{};
    uint32_t offsets[4]{};
    bool ready = true;
    for (uint32_t r = 0u; r < ranks; ++r) {
        epochs[r * kMtpShardedEpochStride] = first_slot;
        void* device_shared = nullptr;
        void* device_data = nullptr;
        ready = hipSetDevice(r) == hipSuccess &&
            hipStreamCreate(&streams[r]) == hipSuccess &&
            hipHostGetDevicePointer(&device_shared, shared, 0u) == hipSuccess &&
            hipHostGetDevicePointer(&device_data, data, 0u) == hipSuccess;
        if (!ready) break;
        mapped[r] = static_cast<RankData*>(device_data) + r;
        auto* base = static_cast<uint8_t*>(device_shared);
        auto& arg = args[r];
        arg.rank = r;
        arg.num_ranks = ranks;
        arg.logits_row_stride = stride;
        arg.local_vocab = r + 2u;
        offsets[r] = r * (r + 3u) / 2u;
        arg.local_offset = offsets[r];
        arg.shared_pairs = reinterpret_cast<uint64_t*>(base);
        arg.shared_epochs = reinterpret_cast<uint32_t*>(base + mtp_sharded_argmax_epochs_offset());
        arg.aborted = reinterpret_cast<uint32_t*>(base + mtp_sharded_argmax_aborted_offset());
        for (uint32_t n = 0u; n < rounds; ++n) {
            for (uint32_t row = 0u; row <= n; ++row) {
                const uint32_t winner = (n + row) % ranks;
                const uint32_t local = (n + row + r) % arg.local_vocab;
                data[r].sampled[n][row] = static_cast<int32_t>(local);
                data[r].logits[n][row][local] = row % 3u == 0u || r == winner ? 1.0f :
                    std::numeric_limits<float>::quiet_NaN();
                data[r].output[n][row] = -1;
            }
        }
    }
    check(ready, "prepare all sharded argmax ranks");
    for (uint32_t n = 0u; n < rounds && ready; ++n) {
        for (uint32_t i = 0u; i < ranks; ++i) {
            const uint32_t r = (n + i) % ranks;
            auto& arg = args[r];
            arg.local_sampled = mapped[r]->sampled[n];
            arg.local_logits = mapped[r]->logits[n][0];
            arg.step_tokens_out = mapped[r]->output[n];
            arg.slot = first_slot + n;
            arg.count = n + 1u;
            ready = hipSetDevice(r) == hipSuccess &&
                launch_mtp_sharded_argmax_handoff(arg, streams[r]).ok();
            if (!ready) break;
        }
    }
    check(ready, "submit consecutive sharded argmax rounds");
    if (!ready) __atomic_store_n(aborted, 1u, __ATOMIC_RELEASE);
    for (uint32_t r = 0u; r < ranks; ++r) {
        if (streams[r] == nullptr) continue;
        (void)hipSetDevice(r);
        check(hipStreamSynchronize(streams[r]) == hipSuccess, "complete sharded argmax rounds");
        if (ready) {
            bool equal = true;
            for (uint32_t n = 0u; n < rounds; ++n) {
                for (uint32_t row = 0u; row <= n; ++row) {
                    const uint32_t winner = row % 3u == 0u ? 0u : (n + row) % ranks;
                    const auto id = static_cast<int32_t>(offsets[winner]) +
                        data[winner].sampled[n][row];
                    equal = equal && data[r].output[n][row] == id;
                }
            }
            check(equal, "uneven shards, ties and epoch wrap agree on every GPU");
        }
    }
    if (ready) {
        (void)hipSetDevice(0);
        auto arg = args[0];
        arg.count = rows + 1u;
        check(!launch_mtp_sharded_argmax_handoff(arg, streams[0]).ok(), "reject excess rows");
        arg.count = 1u;
        arg.rank = ranks;
        check(!launch_mtp_sharded_argmax_handoff(arg, streams[0]).ok(), "reject invalid rank");
        if (ranks > 1u) {
            arg.rank = 0u;
            ++arg.slot;
            __atomic_store_n(aborted, 1u, __ATOMIC_RELEASE);
            check(launch_mtp_sharded_argmax_handoff(arg, streams[0]).ok() &&
                  hipStreamSynchronize(streams[0]) == hipSuccess, "abort missing peer");
        }
    }
    for (uint32_t r = 0u; r < ranks; ++r) {
        if (streams[r] == nullptr) continue;
        (void)hipSetDevice(r);
        (void)hipStreamDestroy(streams[r]);
    }
    (void)hipSetDevice(0);
    (void)hipHostFree(data);
    (void)hipHostFree(shared);
}

}

int main() {
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
        std::printf("SKIP no HIP device\n");
        return 77;
    }
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) {
        std::printf("FAIL hipStreamCreate\n");
        return 1;
    }
    test_restore_spec_state_batch(stream);
    test_depth_handoff(stream);
    for (uint32_t ranks : {1u, 2u, 4u}) {
        if (ranks <= static_cast<uint32_t>(device_count)) test_sharded_argmax_handoff(ranks);
    }
    (void)hipStreamDestroy(stream);
    if (g_fail != 0) {
        std::printf("%d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("mtp batch ops ok\n");
    return 0;
}
