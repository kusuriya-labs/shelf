#include "pillar_hybrid_fixture.h"
#include "support/model_executor.h"
#include "support/temp_dir.h"

#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/gpu/scoped_device.h>
#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/types.h>
#include <shelf/inference/execution/program_executor.h>
#include <shelf/inference/execution/spec_decode_context.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include "shelf/kernels/fused/qwen4_35b/detail/common_device.h"
#include <shelf/models/loaded_model.h>
#include <shelf/models/qwen35/model/gdn_state_layout.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/gdn_spec_history.h>
#include <shelf/runtime/scheduling_types.h>
#include <shelf/runtime/tp/p2p_protocol_contract.h>
#include <shelf/runtime/tp/tp_transports.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
namespace q35 = shelf::qwen35;
namespace rt = shelf::runtime;
namespace st = shelf::state;
using namespace pillar_hybrid_fixture;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

bool all_finite(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return std::any_of(v.begin(), v.end(), [](float x) { return x != 0.0f; });
}

struct PoisonRunTrace {
    std::vector<std::vector<float>> logits;
    std::vector<std::vector<int32_t>> tokens;
};

PoisonRunTrace run_synthetic_workload(
    shelf::gpu::GpuArena& arena,
    rt::Executor& ex,
    st::SequenceSlotPool& seq_pool,
    st::GdnStatePool& gdn_pool,
    st::PagedKVPool& kv_pool,
    const shelf::qwen_hybrid::QwenHybridConfig& tc,
    uint32_t page_tokens,
    uint32_t max_tokens,
    hipStream_t stream,
    bool poison_enabled) {
    PoisonRunTrace trace;
    shelf::execution::set_workspace_poison_7f_for_testing(poison_enabled);
    check(shelf::execution::workspace_poison_7f_enabled() == poison_enabled,
          poison_enabled ? "B1 poison mode enabled" : "B1 poison mode disabled");

    constexpr uint32_t kVerifyRows = 8u;
    const auto gdn_layout = gdn_pool.layout();
    auto gdn_hist_res = rt::create_gdn_spec_history(arena, gdn_pool, kVerifyRows, false);
    check(gdn_hist_res.ok(), "B1 create_gdn_spec_history");
    if (!gdn_hist_res.ok()) return trace;
    auto gdn_hist = gdn_hist_res.release();

    const uint32_t gdn_states = gdn_layout.num_gdn_states;
    const uint32_t v_heads = gdn_layout.num_v_heads;
    const uint32_t k_dim = gdn_layout.head_k;
    const uint32_t v_dim = gdn_layout.head_v;
    const uint64_t dper = static_cast<uint64_t>(kVerifyRows) * v_heads * v_dim;
    const uint64_t kper = static_cast<uint64_t>(kVerifyRows) * v_heads * k_dim;
    const uint64_t aper = static_cast<uint64_t>(kVerifyRows) * v_heads;

    auto d_alloc = arena.allocate_aligned(gdn_states * dper * sizeof(float), 256u);
    auto k_alloc = arena.allocate_aligned(gdn_states * kper * sizeof(float), 256u);
    auto a_alloc = arena.allocate_aligned(gdn_states * aper * sizeof(float), 256u);
    auto req_alloc = arena.allocate_aligned(sizeof(rt::DeviceRequestDescriptor), 256u);
    const auto gdn_view = gdn_pool.device_view();
    const uint64_t slot_conv_bytes =
        static_cast<uint64_t>(gdn_view.conv_slot_stride) * sizeof(shelf::bf16_t);
    const uint64_t slot_rec_bytes =
        static_cast<uint64_t>(gdn_view.recurrent_slot_stride) * sizeof(st::GdnStateScalar);
    auto conv_snap_alloc = arena.allocate_aligned(slot_conv_bytes, 256u);
    auto rec_snap_alloc = arena.allocate_aligned(slot_rec_bytes, 256u);
    if (!d_alloc.ok() || !k_alloc.ok() || !a_alloc.ok() || !req_alloc.ok() ||
        !conv_snap_alloc.ok() || !rec_snap_alloc.ok()) {
        check(false, "B1 alloc compact/snap");
        (void)rt::shutdown_gdn_spec_history(gdn_hist);
        return trace;
    }

    float* compact_delta = static_cast<float*>(d_alloc.release().data());
    float* compact_k = static_cast<float*>(k_alloc.release().data());
    float* compact_a = static_cast<float*>(a_alloc.release().data());
    auto* commit_req = static_cast<rt::DeviceRequestDescriptor*>(req_alloc.release().data());
    void* conv_snap = conv_snap_alloc.release().data();
    void* rec_snap = rec_snap_alloc.release().data();

    auto record = [&](const rt::BatchExecutionOutput& out, uint32_t rows, const char* tag) {
        std::vector<float> l;
        std::vector<int32_t> t;
        check(read_logits_and_tokens(out, rows, kVocab, l, t), std::string("B1 read ") + tag);
        check(all_finite(l), std::string("B1 finite, nonzero logits ") + tag);
        trace.logits.push_back(std::move(l));
        trace.tokens.push_back(std::move(t));
    };

    std::vector<rt::ScheduledRequest> reqs;
    const std::vector<int32_t> prompt0 = {
        3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63, 67, 71, 75, 79
    };
    const std::vector<int32_t> prompt1 = {
        4, 9, 14, 19, 24, 29, 34, 39, 44, 49, 54, 59, 64, 69, 74, 79, 84, 89
    };

    for (uint32_t reset_round = 0u; reset_round < 2u; ++reset_round) {
        auto s0_res = st::create_paged_sequence_state(seq_pool, gdn_pool, kv_pool, max_tokens, stream);
        auto s1_res = st::create_paged_sequence_state(seq_pool, gdn_pool, kv_pool, max_tokens, stream);
        check(s0_res.ok() && s1_res.ok(), "B1 create sequences");
        if (!s0_res.ok() || !s1_res.ok()) break;
        auto s0 = s0_res.release();
        auto s1 = s1_res.release();

        auto p0 = rt::execute_batch(
            ex, make_single_batch(s0, reqs, prompt0.data(),
                                  static_cast<uint32_t>(prompt0.size()), 1u,
                                  rt::ExecutionClass::PREFILL),
            stream);
        if (p0.ok()) record(p0.value(), 1u, "prefill0");
        auto p1 = rt::execute_batch(
            ex, make_single_batch(s1, reqs, prompt1.data(),
                                  static_cast<uint32_t>(prompt1.size()), 1u,
                                  rt::ExecutionClass::PREFILL),
            stream);
        check(p0.ok() && p1.ok(), "B1 prefill");
        if (p1.ok()) record(p1.value(), 1u, "prefill1");

        int32_t tok0 = trace.tokens.size() >= 2u ? trace.tokens[trace.tokens.size() - 2u][0] : 5;
        int32_t tok1 = !trace.tokens.empty() ? trace.tokens.back()[0] : 7;

        for (uint32_t d = 0u; d < 3u; ++d) {
            auto c2 = rt::execute_batch(
                ex, make_multi_decode_batch({&s0, &s1}, {tok0, tok1}, reqs), stream);
            check(c2.ok(), "B1 conc=2 decode");
            if (c2.ok()) {
                record(c2.value(), 2u, "conc2_decode");
                tok0 = trace.tokens.back()[0];
                tok1 = trace.tokens.back()[1];
            }
        }

        const uint32_t pos_before = s0.position;
        const void* slot_conv_ptr = gdn_view.conv_base +
            static_cast<std::size_t>(s0.slot) * gdn_view.conv_slot_stride;
        const void* slot_rec_ptr = gdn_view.recurrent_base +
            static_cast<std::size_t>(s0.slot) * gdn_view.recurrent_slot_stride;
        check(hipMemcpyAsync(conv_snap, slot_conv_ptr, slot_conv_bytes, hipMemcpyDeviceToDevice, stream) == hipSuccess &&
                  hipMemcpyAsync(rec_snap, slot_rec_ptr, slot_rec_bytes, hipMemcpyDeviceToDevice, stream) == hipSuccess,
              "B1 snapshot GDN");

        std::vector<int32_t> verify_toks(kVerifyRows);
        for (uint32_t i = 0u; i < kVerifyRows; ++i) {
            verify_toks[i] = static_cast<int32_t>((tok0 + i * 7u) % kVocab);
        }
        rt::ExecuteBatchOptions opts{};
        opts.gdn_spec_history = rt::gdn_spec_history_view(gdn_hist, kVerifyRows);
        opts.gdn_compact.delta = compact_delta;
        opts.gdn_compact.k = compact_k;
        opts.gdn_compact.a = compact_a;
        opts.gdn_compact.delta_layer_stride = dper;
        opts.gdn_compact.k_layer_stride = kper;
        opts.gdn_compact.a_layer_stride = aper;
        opts.gdn_compact.defer_state_store = 1u;

        auto vr = rt::execute_batch(
            ex, make_single_batch(s0, reqs, verify_toks.data(), kVerifyRows, kVerifyRows,
                                  rt::ExecutionClass::SPEC_VERIFY),
            stream, opts);
        check(vr.ok(), "B1 SPEC_VERIFY under poison");
        if (vr.ok()) record(vr.value(), kVerifyRows, "spec_verify");

        constexpr uint32_t accepted = 2u;
        constexpr uint32_t kept = accepted + 1u;
        check(hipMemcpyAsync(const_cast<void*>(slot_conv_ptr), conv_snap, slot_conv_bytes,
                             hipMemcpyDeviceToDevice, stream) == hipSuccess &&
                  hipMemcpyAsync(const_cast<void*>(slot_rec_ptr), rec_snap, slot_rec_bytes,
                                 hipMemcpyDeviceToDevice, stream) == hipSuccess,
              "B1 restore GDN snap");
        check(rt::restore_gdn_spec_conv(gdn_pool, s0.slot, gdn_hist, accepted, stream).ok(),
              "B1 restore_gdn_spec_conv");
        rt::DeviceRequestDescriptor hreq{};
        hreq.request_handle = s0.request_handle();
        hreq.row_begin = 0u;
        hreq.row_count = kept;
        hreq.prefix_length = pos_before;
        hreq.sequence_length = pos_before + kept;
        check(hipMemcpyAsync(commit_req, &hreq, sizeof(hreq), hipMemcpyHostToDevice, stream) == hipSuccess,
              "B1 upload commit_req");
        check(rt::commit_gdn_compact_log(gdn_pool, s0.slot, opts.gdn_compact, commit_req, kept,
                                         static_cast<uint32_t>(tc.linear_num_key_heads),
                                         stream, nullptr, 0u, true).ok(),
              "B1 commit_gdn_compact_log");
        s0.position = pos_before + kept;
        check(st::rollback_sequence_append(s0, ceil_div_u32(s0.position, page_tokens), stream).ok(),
              "B1 rollback_sequence_append");

        const int32_t post_tok = verify_toks[kept];
        auto post_dec = rt::execute_batch(
            ex, make_single_batch(s0, reqs, &post_tok, 1u, 1u, rt::ExecutionClass::DECODE), stream);
        check(post_dec.ok(), "B1 post-rollback decode");
        if (post_dec.ok()) record(post_dec.value(), 1u, "post_rollback_decode");

        check(st::release_paged_sequence_state(s0, stream).ok() &&
                  st::release_paged_sequence_state(s1, stream).ok(),
              "B1 release reset_round sequences");
        check(kv_pool.num_used_pages() == 0u && seq_pool.num_used_slots() == 0u &&
                  gdn_pool.num_used_slots() == 0u,
              "B1 zero leaked pages/slots after reset round=" + std::to_string(reset_round));
    }

    check(rt::shutdown_gdn_spec_history(gdn_hist).ok(), "B1 shutdown_gdn_spec_history");
    return trace;
}

void test_b1_workspace_0x7f_poison_gpu() {
    auto scope = shelf::gpu::ScopedDevice::create(0);
    check(scope.ok(), "B1 ScopedDevice(0)");
    if (!scope.ok()) return;

    hipStream_t stream = nullptr;
    check(hipStreamCreate(&stream) == hipSuccess, "B1 hipStreamCreate");
    if (stream == nullptr) return;

    shelf_test::ScopedTempDir temp_dir("pillar_b_poison_");
    check(temp_dir.ok() && write_hybrid_moe_fixture(temp_dir.path()), "B1 write synthetic fixture");
    if (g_fail > 0) {
        shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));
        return;
    }

    auto arena_res = shelf::gpu::GpuArena::create(0, 1024ull * 1024ull * 1024ull);
    check(arena_res.ok(), "B1 GpuArena create");
    if (!arena_res.ok()) {
        shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));
        return;
    }
    auto arena = arena_res.release();

    auto loaded_res = shelf::models::LoadedModel::load(temp_dir.path().string(), arena, stream);
    check(loaded_res.ok(), "B1 LoadedModel::load");
    if (!loaded_res.ok()) {
        (void)arena.shutdown();
        shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));
        return;
    }
    auto loaded = loaded_res.release();
    const auto& tc = loaded.hybrid_config();

    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kMaxTokens = 256u;
    constexpr uint32_t kMaxSeqs = 4u;
    const uint32_t attn_layers = q35::qwen35_stage_attention_layers(tc, {});
    const uint32_t num_pages = (kMaxTokens / kPageTokens) * kMaxSeqs;

    auto seq_pool_res = st::SequenceSlotPool::create(arena, kMaxSeqs, kMaxTokens / kPageTokens);
    auto gdn_pool_res = st::GdnStatePool::create(arena, kMaxSeqs, q35::make_qwen35_gdn_state_layout(tc));
    auto kv_pool_res = st::PagedKVPool::create(
        arena, num_pages, kPageTokens, attn_layers,
        static_cast<uint32_t>(tc.num_key_value_heads),
        static_cast<uint32_t>(tc.attention_head_dim),
        shelf::kernel::KVCacheDType::BF16, {});
    check(seq_pool_res.ok() && gdn_pool_res.ok() && kv_pool_res.ok(), "B1 create pools");
    if (!seq_pool_res.ok() || !gdn_pool_res.ok() || !kv_pool_res.ok()) {
        (void)arena.shutdown();
        shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));
        return;
    }
    auto seq_pool = seq_pool_res.release();
    auto gdn_pool = gdn_pool_res.release();
    auto kv_pool = kv_pool_res.release();

    rt::ExecutorConfig ex_cfg{};
    ex_cfg.max_batch_rows = 128u;
    ex_cfg.max_scheduled_requests = kMaxSeqs;
    ex_cfg.max_scheduled_output_rows = 128u;
    ex_cfg.max_context_tokens = kMaxTokens;
    auto ex_res = shelf_test::create_model_executor(
        loaded, seq_pool, gdn_pool, kv_pool, arena, ex_cfg);
    check(ex_res.ok(), "B1 create_model_executor");
    if (!ex_res.ok()) {
        (void)arena.shutdown();
        shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));
        return;
    }
    auto ex = ex_res.release();

    rt::Program probe{};
    probe.workspace.total_bytes = 64u;
    probe.workspace.ranges.push_back({16u, 16u, 0u, 0u});
    probe.plan_scratch_slot = 0u;
    shelf::execution::HostExecutionContext ctx{};
    auto probe_mem = arena.allocate_aligned(96u, 256u);
    check(probe_mem.ok(), "B1 allocate guarded workspace");
    if (probe_mem.ok()) {
        auto* guard = static_cast<uint8_t*>(probe_mem.value().data());
        ctx.workspace = guard + 16;
        ctx.workspace_bytes = 64u;
        std::array<uint8_t, 96> observed{}, expected{};
        for (bool enabled : {false, true}) {
            shelf::execution::set_workspace_poison_7f_for_testing(enabled);
            expected.fill(0x55u);
            if (enabled) std::fill_n(expected.begin() + 16, 64, 0x7fu);
            std::fill_n(expected.begin() + 32, 16, 0u);
            check(hipMemsetAsync(guard, 0x55, observed.size(), stream) == hipSuccess &&
                  shelf::execution::prepare_program_run(probe, ctx, stream).ok() &&
                  hipMemcpyAsync(observed.data(), guard, observed.size(), hipMemcpyDeviceToHost, stream) == hipSuccess &&
                  hipStreamSynchronize(stream) == hipSuccess && observed == expected,
                  "B1 check guard bytes, actual poison and zeroed plan scratch");
        }
        probe.workspace.ranges[0].offset = 56u;
        check(!shelf::execution::prepare_program_run(probe, ctx, stream).ok(),
              "B1 reject out-of-bounds scratch before poisoning");
        ctx.workspace = nullptr;
        probe.plan_scratch_slot = rt::kNoWorkspace;
        check(!shelf::execution::prepare_program_run(probe, ctx, stream).ok(),
              "B1 reject unbound workspace");
    }
    const PoisonRunTrace clean_trace = run_synthetic_workload(
        arena, ex, seq_pool, gdn_pool, kv_pool, tc, kPageTokens, kMaxTokens, stream, false);
    const PoisonRunTrace poison_trace = run_synthetic_workload(
        arena, ex, seq_pool, gdn_pool, kv_pool, tc, kPageTokens, kMaxTokens, stream, true);
    shelf::execution::set_workspace_poison_7f_for_testing(false);

    check(clean_trace.logits.size() == 14u && poison_trace.logits.size() == 14u,
          "B1 clean and 0x7F-poison traces have equal step counts");
    for (std::size_t i = 0u; i < std::min(clean_trace.logits.size(), poison_trace.logits.size()); ++i) {
        const double rel = rel_l2_f32(poison_trace.logits[i], clean_trace.logits[i]);
        check(std::isfinite(rel) && rel < 1e-4 && poison_trace.tokens[i] == clean_trace.tokens[i],
              "B1 0x7F workspace poison produces zero NaN and matches clean oracle step=" +
                  std::to_string(i));
    }

    check(rt::executor_shutdown(ex).ok(), "B1 executor_shutdown");
    check(arena.shutdown().ok(), "B1 arena_shutdown");
    check(hipStreamDestroy(stream) == hipSuccess, "B1 destroy stream");
}

__device__ __forceinline__ uint4 make_p2p_stress_word(uint32_t rank, uint32_t round, uint32_t idx) {
    const uint32_t mask = (round + idx) & 0xFu;
    const uint32_t base = (rank * 0x10000000u) ^ (round * 0x01010101u) ^ (idx * 0x00010001u);
    uint32_t w0 = (mask & 1u) ? 0xFFFFFFFFu : ((round & 3u) == 0u ? 0x00000000u : (base | 1u));
    uint32_t w1 = (mask & 2u) ? 0xFFFFFFFFu : ((round & 3u) == 1u ? 0x3f803f80u : ((base ^ 0x7F7F7F7Fu) & 0xFFFFFFFEu));
    uint32_t w2 = (mask & 4u) ? 0xFFFFFFFFu : ((round & 3u) == 2u ? 0x40004000u : (0x0000FFFFu ^ (idx << 16u)));
    uint32_t w3 = (mask & 8u) ? 0xFFFFFFFFu : ((round & 3u) == 3u ? 0x7F7F7F7Fu : (0xFFFF0000u ^ idx));
    if (round == 7u && idx == 0u) {
        w0 = 0u;
        w1 = rank == 0u ? 0x3f803f80u : 0x40004000u;
        w2 = 0u;
        w3 = 0u;
    } else if (round == 7u && idx == 1u) {
        w0 = 0u;
        w1 = rank == 0u ? 0x40004000u : 0x3f803f80u;
        w2 = 0u;
        w3 = 0u;
    }
    return make_uint4(w0, w1, w2, w3);
}

__launch_bounds__(256)
__global__ void p2p_ll_stress_kernel(
    void* my_inbox,
    void* peer_inbox,
    uint32_t* aborted,
    uint32_t rank,
    uint32_t rounds,
    uint32_t abort_only_mode,
    uint32_t* mismatch_count,
    uint32_t* abort_observed) {
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x != 0u || tid >= 256u) return;

    shelf::kernel::Qwen4_35bMegakernelArgs args{};
    args.fg_my_inbox = my_inbox;
    args.fg_peer_inbox = peer_inbox;
    args.fg_aborted = aborted;
    args.error_word = abort_observed + tid;
    const uint32_t peer_rank = rank ^ 1u;
    for (uint32_t round = 0u; round < rounds; ++round) {
        uint4 *peer_w, *my_w;
        uint32_t *peer_m, *my_m;
        shelf::kernel::tp_fg_slot_ptrs(args, round & 1u, peer_w, peer_m, my_w, my_m);
        if (abort_only_mode == 0u)
            shelf::kernel::tp_ll_send(peer_w, peer_m, tid, make_p2p_stress_word(rank, round, tid));
        const uint4 dec = shelf::kernel::tp_ll_recv(args, my_w, my_m, tid);
        shelf::kernel::tp_wait_stores();
        if (abort_only_mode != 0u) return;
        const uint4 expected = make_p2p_stress_word(peer_rank, round, tid);
        if (dec.x != expected.x || dec.y != expected.y || dec.z != expected.z || dec.w != expected.w) {
            atomicAdd(mismatch_count, 1u);
        }
        __syncthreads();
    }
    atomicAdd(mismatch_count + 1, rounds);
}

std::vector<uint8_t> cpu_sum_reference(
    const std::vector<uint8_t>& a,
    const std::vector<uint8_t>& b,
    uint64_t rows,
    uint32_t stride,
    uint32_t reduced_columns,
    rt::ValueDType dtype) {
    std::vector<uint8_t> out = a;
    if (dtype == rt::ValueDType::F32) {
        const auto* pa = reinterpret_cast<const float*>(a.data());
        const auto* pb = reinterpret_cast<const float*>(b.data());
        auto* pd = reinterpret_cast<float*>(out.data());
        for (uint64_t r = 0u; r < rows; ++r) {
            for (uint32_t c = 0u; c < reduced_columns; ++c) {
                const std::size_t idx = static_cast<std::size_t>(r) * stride + c;
                pd[idx] = pa[idx] + pb[idx];
            }
        }
    } else {
        const auto* pa = reinterpret_cast<const uint16_t*>(a.data());
        const auto* pb = reinterpret_cast<const uint16_t*>(b.data());
        auto* pd = reinterpret_cast<uint16_t*>(out.data());
        for (uint64_t r = 0u; r < rows; ++r) {
            for (uint32_t c = 0u; c < reduced_columns; ++c) {
                const std::size_t idx = static_cast<std::size_t>(r) * stride + c;
                float fa = 0.0f;
                float fb = 0.0f;
                const uint32_t ua = static_cast<uint32_t>(pa[idx]) << 16u;
                const uint32_t ub = static_cast<uint32_t>(pb[idx]) << 16u;
                std::memcpy(&fa, &ua, sizeof(fa));
                std::memcpy(&fb, &ub, sizeof(fb));
                pd[idx] = shelf::f32_to_bf16_rne(fa + fb);
            }
        }
    }
    return out;
}

void test_b2_two_gpu_256_cycle_p2p_stress() {
    struct ShapeCase {
        uint64_t rows;
        uint32_t features;
        uint32_t stride;
        rt::ValueDType dtype;
    };
    const std::array<ShapeCase, 5> shapes{{
        {1u, 256u, 256u, rt::ValueDType::BF16},
        {1u, 2048u, 2048u, rt::ValueDType::BF16},
        {4u, 2048u, 2304u, rt::ValueDType::BF16},
        {8u, 1024u, 1024u, rt::ValueDType::F32},
        {16u, 512u, 640u, rt::ValueDType::BF16},
    }};

    constexpr std::size_t kMaxBytes = 16u * 2304u * 4u;
    void* buf[2] = {nullptr, nullptr};
    hipStream_t streams[2] = {nullptr, nullptr};
    hipEvent_t ready[2] = {nullptr, nullptr};
    for (int r = 0; r < 2; ++r) {
        auto sc = shelf::gpu::ScopedDevice::create(r);
        check(sc.ok(), "B2 ScopedDevice");
        check(hipStreamCreate(&streams[r]) == hipSuccess &&
                  hipEventCreate(&ready[r]) == hipSuccess &&
                  hipMalloc(&buf[r], kMaxBytes) == hipSuccess,
              "B2 alloc rank buffers");
    }
    auto release_buffers = [&] {
        for (int r = 0; r < 2; ++r) {
            auto sc = shelf::gpu::ScopedDevice::create(r);
            if (buf[r]) check(hipFree(buf[r]) == hipSuccess, "B2 free buffer");
            if (ready[r]) check(hipEventDestroy(ready[r]) == hipSuccess, "B2 destroy event");
            if (streams[r]) check(hipStreamDestroy(streams[r]) == hipSuccess, "B2 destroy stream");
        }
    };
    if (buf[0] == nullptr || buf[1] == nullptr) {
        release_buffers();
        return;
    }

    uint32_t total_transport_cycles = 0u;
    for (uint32_t lifecycle = 0u; lifecycle < 4u; ++lifecycle) {
        const auto backend = (lifecycle % 2u == 0u)
            ? rt::TpCombineBackend::Event
            : rt::TpCombineBackend::StreamSignal;
        auto sel_res = rt::create_tp_transport({0, 1}, backend);
        check(sel_res.ok() && sel_res.value().transport != nullptr,
              "B2 create_tp_transport lifecycle=" + std::to_string(lifecycle));
        if (!sel_res.ok() || !sel_res.value().transport) break;
        auto sel = sel_res.release();
        check(sel.peer_access_available, "B2 peer_access_available on 2x R9700");
        auto& transport = *sel.transport;
        check(transport.verify().ok(), "B2 transport.verify lifecycle=" + std::to_string(lifecycle));
        check(transport.reserve(kMaxBytes).ok(), "B2 transport.reserve");

        for (uint32_t iter = 0u; iter < 64u; ++iter) {
            const uint32_t cycle = lifecycle * 64u + iter;
            const auto& scase = shapes[cycle % shapes.size()];
            const std::size_t elem = scase.dtype == rt::ValueDType::F32 ? 4u : 2u;
            const std::size_t bytes = static_cast<std::size_t>(scase.rows) * scase.stride * elem;

            std::vector<uint8_t> host_a(bytes, 0x7Fu);
            std::vector<uint8_t> host_b(bytes, 0x7Fu);
            const uint32_t mode = cycle % 4u;
            if (scase.dtype == rt::ValueDType::F32) {
                auto* fa = reinterpret_cast<float*>(host_a.data());
                auto* fb = reinterpret_cast<float*>(host_b.data());
                for (uint64_t r = 0u; r < scase.rows; ++r) {
                    for (uint32_t c = 0u; c < scase.features; ++c) {
                        const std::size_t idx = static_cast<std::size_t>(r) * scase.stride + c;
                        if (mode == 0u) {
                            fa[idx] = 0.0f;
                            fb[idx] = 0.0f;
                        } else if (mode == 1u) {
                            fa[idx] = -0.0f;
                            fb[idx] = 0.0f;
                        } else {
                            fa[idx] = static_cast<float>(((idx + cycle * 7u) % 251u)) * 0.025f - 3.0f;
                            fb[idx] = static_cast<float>(((idx + cycle * 13u) % 241u)) * 0.025f - 3.0f;
                        }
                    }
                }
            } else {
                auto* ba = reinterpret_cast<uint16_t*>(host_a.data());
                auto* bb = reinterpret_cast<uint16_t*>(host_b.data());
                for (uint64_t r = 0u; r < scase.rows; ++r) {
                    for (uint32_t c = 0u; c < scase.features; ++c) {
                        const std::size_t idx = static_cast<std::size_t>(r) * scase.stride + c;
                        if (mode == 0u) {
                            ba[idx] = 0x0000u;
                            bb[idx] = 0x0000u;
                        } else if (mode == 1u) {
                            ba[idx] = 0x8000u;
                            bb[idx] = 0x0000u;
                        } else if (mode == 2u) {
                            ba[idx] = ((idx + cycle) & 1u) ? 0x3f80u : 0x4000u;
                            bb[idx] = ((idx + cycle) & 1u) ? 0x4000u : 0x3f80u;
                        } else {
                            const float va = static_cast<float>(((idx * 19u + cycle * 5u) % 509u)) * (1.0f / 64.0f) - 4.0f;
                            const float vb = static_cast<float>(((idx * 29u + cycle * 11u) % 503u)) * (1.0f / 64.0f) - 4.0f;
                            ba[idx] = shelf::f32_to_bf16_rne(va);
                            bb[idx] = shelf::f32_to_bf16_rne(vb);
                        }
                    }
                }
            }

            for (int r = 0; r < 2; ++r) {
                auto sc = shelf::gpu::ScopedDevice::create(r);
                const auto& src = (r == 0) ? host_a : host_b;
                check(hipMemsetAsync(buf[r], 0x7F, kMaxBytes, streams[r]) == hipSuccess &&
                          hipMemcpyAsync(buf[r], src.data(), bytes, hipMemcpyHostToDevice, streams[r]) == hipSuccess &&
                          hipEventRecord(ready[r], streams[r]) == hipSuccess,
                      "B2 poison+upload cycle=" + std::to_string(cycle));
            }

            rt::TpSumTarget t0{};
            t0.ptr = buf[0];
            t0.rows = scase.rows;
            t0.row_stride = scase.stride;
            t0.feature_count = scase.features;
            t0.dtype = scase.dtype;
            rt::TpSumTarget t1 = t0;
            t1.ptr = buf[1];
            std::array<rt::TpSumTarget, 2> targets{t0, t1};
            std::array<hipStream_t, 2> st_span{streams[0], streams[1]};
            std::array<hipEvent_t, 2> rd_span{ready[0], ready[1]};
            rt::TpSumInvocation inv{targets, st_span, rd_span};
            check(transport.sum_hidden(inv).ok(), "B2 sum_hidden cycle=" + std::to_string(cycle));

            if (transport.supports_graph_capture() && (iter % 8u == 0u)) {
                const uint32_t b_idx = iter / 8u;
                shelf::Status bs0 = shelf::Status::make_ok();
                shelf::Status bs1 = shelf::Status::make_ok();
                std::thread th0([&]() {
                    auto sc = shelf::gpu::ScopedDevice::create(0);
                    bs0 = sc.ok() ? transport.record_graph_barrier(0, b_idx, streams[0]) : sc.status();
                });
                std::thread th1([&]() {
                    auto sc = shelf::gpu::ScopedDevice::create(1);
                    bs1 = sc.ok() ? transport.record_graph_barrier(1, b_idx, streams[1]) : sc.status();
                });
                th0.join();
                th1.join();
                if (!bs0.ok() || !bs1.ok()) transport.abort_graph_waits();
                check(bs0.ok() && bs1.ok(), "B2 concurrent record_graph_barrier cycle=" + std::to_string(cycle));
            }

            std::vector<uint8_t> got_a(bytes), got_b(bytes);
            for (int r = 0; r < 2; ++r) {
                auto sc = shelf::gpu::ScopedDevice::create(r);
                auto& dst = (r == 0) ? got_a : got_b;
                check(hipMemcpyAsync(dst.data(), buf[r], bytes, hipMemcpyDeviceToHost, streams[r]) == hipSuccess &&
                          hipStreamSynchronize(streams[r]) == hipSuccess,
                      "B2 readback+sync cycle=" + std::to_string(cycle));
            }

            const bool one_shot = !transport.stream_signal_ready() &&
                transport.supports_fused_moe_oneshot() && rt::tp4_oneshot_target_eligible(t0);
            const uint32_t reduced_columns = one_shot ? scase.features : scase.stride;
            const auto ref = cpu_sum_reference(
                host_a, host_b, scase.rows, scase.stride, reduced_columns, scase.dtype);
            check(got_a == ref && got_b == ref,
                  "B2 AllReduce bit-exact match including padding cycle=" + std::to_string(cycle));
            ++total_transport_cycles;
        }

        check(transport.shutdown().ok(), "B2 transport.shutdown lifecycle=" + std::to_string(lifecycle));
    }
    check(total_transport_cycles == 256u, "B2 completed all 256 P2P AllReduce/Barrier/Reset cycles");

    auto run_ll_rounds = [&](uint32_t rounds, const char* tag) {
        auto sel_res = rt::create_tp_transport({0, 1}, rt::TpCombineBackend::Event);
        check(sel_res.ok() && sel_res.value().transport != nullptr, std::string(tag) + " create transport");
        if (!sel_res.ok() || !sel_res.value().transport) return;
        auto sel = sel_res.release();
        auto& transport = *sel.transport;
        check(transport.verify().ok(), std::string(tag) + " transport.verify");
        const auto v0 = transport.fine_grained_p2p_view(0);
        const auto v1 = transport.fine_grained_p2p_view(1);
        check(v0.my_inbox != nullptr && v0.peer_inbox != nullptr &&
                  v1.my_inbox != nullptr && v1.peer_inbox != nullptr &&
                  v0.fg4_aborted != nullptr && v1.fg4_aborted != nullptr,
              std::string(tag) + " fine_grained_p2p_view valid");
        if (!v0.my_inbox || !v1.my_inbox || !v0.peer_inbox || !v1.peer_inbox ||
            !v0.fg4_aborted || !v1.fg4_aborted) {
            (void)transport.shutdown();
            return;
        }

        uint32_t* d_mismatch[2] = {nullptr, nullptr};
        uint32_t* d_aborted[2] = {nullptr, nullptr};
        const std::array views{v0, v1};
        std::array<uint32_t, 256> errors{};
        std::array<uint32_t, 2> counters{};
        bool ready_to_launch = true;
        for (int r = 0; r < 2; ++r) {
            auto sc = shelf::gpu::ScopedDevice::create(r);
            const bool allocated = sc.ok() &&
                hipMalloc(&d_mismatch[r], sizeof(counters)) == hipSuccess &&
                hipMalloc(&d_aborted[r], sizeof(errors)) == hipSuccess &&
                hipMemsetAsync(d_mismatch[r], 0, sizeof(counters), streams[r]) == hipSuccess &&
                hipMemsetAsync(d_aborted[r], 0, sizeof(errors), streams[r]) == hipSuccess;
            check(allocated, std::string(tag) + " alloc counters");
            ready_to_launch &= allocated;
        }
        if (ready_to_launch) {
            for (int r = 0; r < 2; ++r) {
                auto sc = shelf::gpu::ScopedDevice::create(r);
                if (sc.ok()) {
                    const auto& v = views[r];
                    p2p_ll_stress_kernel<<<1, 256, 0, streams[r]>>>(
                        v.my_inbox, v.peer_inbox, v.fg4_aborted, r, rounds, 0u, d_mismatch[r], d_aborted[r]);
                }
                if (!sc.ok() || hipGetLastError() != hipSuccess) {
                    check(false, std::string(tag) + " LL launch");
                    transport.abort_graph_waits();
                    break;
                }
            }
            for (int r = 0; r < 2; ++r) {
                auto sc = shelf::gpu::ScopedDevice::create(r);
                check(sc.ok() && hipStreamSynchronize(streams[r]) == hipSuccess &&
                      hipMemcpy(counters.data(), d_mismatch[r], sizeof(counters), hipMemcpyDeviceToHost) == hipSuccess &&
                      hipMemcpy(errors.data(), d_aborted[r], sizeof(errors), hipMemcpyDeviceToHost) == hipSuccess &&
                      counters[0] == 0u && counters[1] == 256u * rounds &&
                      std::all_of(errors.begin(), errors.end(), [](uint32_t e) { return e == 0u; }),
                      std::string(tag) + " all exchanges completed without errors rank=" + std::to_string(r));
            }
            if (rounds == 256u) {
                auto sc = shelf::gpu::ScopedDevice::create(0);
                p2p_ll_stress_kernel<<<1, 256, 0, streams[0]>>>(
                    v0.my_inbox, v0.peer_inbox, v0.fg4_aborted, 0u, 1u, 1u, d_mismatch[0], d_aborted[0]);
                check(hipGetLastError() == hipSuccess, "B2 abort receiver launch");
                transport.abort_graph_waits();
                check(hipStreamSynchronize(streams[0]) == hipSuccess &&
                      hipMemcpy(errors.data(), d_aborted[0], sizeof(errors), hipMemcpyDeviceToHost) == hipSuccess &&
                      std::all_of(errors.begin(), errors.end(), [](uint32_t e) {
                          return e == static_cast<uint32_t>(rt::ProgramStatus::INVALID_BINDING);
                      }), "B2 all 256 waiting lanes observed product abort");
            }
        }

        for (int r = 0; r < 2; ++r) {
            auto sc = shelf::gpu::ScopedDevice::create(r);
            if (d_mismatch[r]) check(hipFree(d_mismatch[r]) == hipSuccess, "B2 free counters");
            if (d_aborted[r]) check(hipFree(d_aborted[r]) == hipSuccess, "B2 free errors");
        }
        check(transport.shutdown().ok(), std::string(tag) + " transport shutdown");
    };

    run_ll_rounds(256u, "B2 LL 256-cycle + abort");
    run_ll_rounds(64u, "B2 LL post-reset 64-cycle resume");

    release_buffers();
}

}

int main(int argc, char** argv) {
    const auto t0 = std::chrono::steady_clock::now();
    bool poison_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--poison-only") == 0) {
            poison_only = true;
        }
    }

    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices < 1) {
        std::printf("SKIP: no HIP device\n");
        return 77;
    }
    if (!poison_only && devices < 2) {
        std::printf("SKIP: need 2 HIP devices for P2P stress (found %d)\n", devices);
        return 77;
    }

    test_b1_workspace_0x7f_poison_gpu();
    if (!poison_only) {
        test_b2_two_gpu_256_cycle_p2p_stress();
    }

    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("test_pillar_b_poison_p2p_gpu: mode=%s passed=%d failed=%d elapsed=%.2fs\n",
                poison_only ? "poison-only" : "poison+p2p2", g_pass, g_fail, elapsed);
    return g_fail == 0 ? 0 : 1;
}
