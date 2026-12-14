#include "pillar_hybrid_fixture.h"
#include "support/model_executor.h"
#include "support/temp_dir.h"

#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/memory/arena.h>
#include <shelf/inference/execution/spec_decode_context.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/state/cold_page_codec.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/inference/state/qsa_state_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/inference/state/spec_state_history.h>
#include <shelf/kernels/fused/qsa_key_cache.h>
#include <shelf/models/loaded_model.h>
#include <shelf/models/qwen35/model/gdn_state_layout.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/gdn_spec_history.h>
#include <shelf/runtime/kv_tier_adapter.h>
#include <shelf/runtime/prefix_cache.h>
#include <shelf/runtime/scheduling_types.h>
#include <shelf/runtime/state_types.h>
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
#include <optional>
#include <random>
#include <span>
#include <string>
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

bool all_finite_and_nonzero(const std::vector<float>& v) {
    bool any_nz = false;
    for (float x : v) {
        if (!std::isfinite(x)) return false;
        if (x != 0.0f) any_nz = true;
    }
    return any_nz;
}

void test_a1_multistep_gdn_qsa_rollback_oracle(
    shelf::gpu::GpuArena& arena,
    rt::Executor& ex,
    st::SequenceSlotPool& seq_pool,
    st::GdnStatePool& gdn_pool,
    st::PagedKVPool& kv_pool,
    const shelf::qwen_hybrid::QwenHybridConfig& tc,
    uint32_t page_tokens,
    uint32_t max_tokens,
    hipStream_t stream) {
    constexpr uint32_t kVerifyRows = 8u;
    constexpr uint32_t kQsaHeadDim = 128u;
    constexpr uint32_t kQsaCompress = 4u;
    constexpr uint32_t kQsaMaxBlocks = 64u;

    const auto gdn_layout = gdn_pool.layout();
    auto gdn_hist_res = rt::create_gdn_spec_history(arena, gdn_pool, kVerifyRows, false);
    check(gdn_hist_res.ok(), "A1 create_gdn_spec_history");
    if (!gdn_hist_res.ok()) return;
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
    check(d_alloc.ok() && k_alloc.ok() && a_alloc.ok() && req_alloc.ok() &&
              conv_snap_alloc.ok() && rec_snap_alloc.ok(),
          "A1 compact log & snapshot alloc");
    if (!d_alloc.ok() || !k_alloc.ok() || !a_alloc.ok() || !req_alloc.ok() ||
        !conv_snap_alloc.ok() || !rec_snap_alloc.ok()) {
        (void)rt::shutdown_gdn_spec_history(gdn_hist);
        return;
    }

    float* compact_delta = static_cast<float*>(d_alloc.release().data());
    float* compact_k = static_cast<float*>(k_alloc.release().data());
    float* compact_a = static_cast<float*>(a_alloc.release().data());
    auto* commit_req = static_cast<rt::DeviceRequestDescriptor*>(req_alloc.release().data());
    void* conv_snap = conv_snap_alloc.release().data();
    void* rec_snap = rec_snap_alloc.release().data();

    auto qsa_pool_res = st::QsaKeyStatePool::create(
        arena, 2u, st::QsaKeyStatePoolLayout::make(1u, kQsaHeadDim, kQsaCompress, kQsaMaxBlocks));
    check(qsa_pool_res.ok(), "A1 QsaKeyStatePool create");
    if (!qsa_pool_res.ok()) {
        (void)rt::shutdown_gdn_spec_history(gdn_hist);
        return;
    }
    auto qsa_pool = qsa_pool_res.release();
    check(qsa_pool.initialize(0u, stream).ok() && qsa_pool.initialize(1u, stream).ok(),
          "A1 QSA init slots");

    st::SpecStatePools spec_pools{};
    spec_pools.qsa = &qsa_pool;
    auto qsa_hist_res = st::create_spec_state_history(arena, spec_pools, kVerifyRows, false);
    check(qsa_hist_res.ok(), "A1 QSA spec history create");
    if (!qsa_hist_res.ok()) {
        (void)rt::shutdown_gdn_spec_history(gdn_hist);
        return;
    }
    auto qsa_hist = qsa_hist_res.release();

    std::mt19937 rng(20261214u);
    std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
    std::vector<shelf::bf16_t> qsa_weight_h(kQsaHeadDim);
    for (auto& w : qsa_weight_h) w.data = shelf::f32_to_bf16_rne(1.0f);
    auto qsa_weight_alloc = arena.allocate_aligned(kQsaHeadDim * sizeof(shelf::bf16_t), 256u);
    auto qsa_keys_alloc = arena.allocate_aligned(kVerifyRows * kQsaHeadDim * sizeof(shelf::bf16_t), 256u);
    auto qsa_pos_alloc = arena.allocate_aligned(kVerifyRows * sizeof(uint32_t), 256u);
    auto qsa_req_alloc = arena.allocate_aligned(sizeof(rt::DeviceRequestDescriptor), 256u);
    check(qsa_weight_alloc.ok() && qsa_keys_alloc.ok() && qsa_pos_alloc.ok() && qsa_req_alloc.ok(),
          "A1 QSA staging alloc");
    if (!qsa_weight_alloc.ok() || !qsa_keys_alloc.ok() || !qsa_pos_alloc.ok() || !qsa_req_alloc.ok()) {
        (void)rt::shutdown_gdn_spec_history(gdn_hist);
        return;
    }
    auto* d_qsa_weight = static_cast<shelf::bf16_t*>(qsa_weight_alloc.release().data());
    auto* d_qsa_keys = static_cast<shelf::bf16_t*>(qsa_keys_alloc.release().data());
    auto* d_qsa_pos = static_cast<uint32_t*>(qsa_pos_alloc.release().data());
    auto* d_qsa_req = static_cast<rt::DeviceRequestDescriptor*>(qsa_req_alloc.release().data());
    check(hipMemcpyAsync(d_qsa_weight, qsa_weight_h.data(),
                         kQsaHeadDim * sizeof(shelf::bf16_t),
                         hipMemcpyHostToDevice, stream) == hipSuccess,
          "A1 upload QSA norm weight");

    const auto qsa_view = qsa_pool.device_view();
    auto make_qsa_args = [&]() {
        shelf::kernel::QsaKeyCacheBatchArgs a{};
        a.norm_weight = d_qsa_weight;
        a.pooled_base = qsa_view.pooled_base;
        a.pooled_scales_base = qsa_view.pooled_scales_base;
        a.partial_base = qsa_view.partial_base;
        a.pool_count_base = qsa_view.pool_count_base;
        a.partial_count_base = qsa_view.partial_count_base;
        a.max_sequences = qsa_view.max_sequences;
        a.state_index = 0u;
        a.max_blocks = qsa_view.max_blocks;
        a.head_dim = qsa_view.head_dim;
        a.compress_ratio = qsa_view.compress_ratio;
        a.rotary_dim = 64u;
        a.raw_row_stride = kQsaHeadDim;
        a.pooled_slot_stride = qsa_view.pooled_slot_stride;
        a.pooled_layer_stride = qsa_view.pooled_layer_stride;
        a.pooled_scale_slot_stride = qsa_view.scale_slot_stride();
        a.pooled_scale_layer_stride = qsa_view.scale_layer_stride();
        a.partial_slot_stride = qsa_view.partial_slot_stride;
        a.partial_layer_stride = qsa_view.partial_layer_stride;
        a.count_slot_stride = qsa_view.count_slot_stride;
        a.count_layer_stride = qsa_view.count_layer_stride;
        a.index_dtype = static_cast<uint32_t>(qsa_view.index_dtype);
        a.theta = 10000000.0f;
        a.position_scale = 2.0f;
        return a;
    };

    auto seq_ar_res = st::create_paged_sequence_state(seq_pool, gdn_pool, kv_pool, max_tokens, stream);
    auto seq_sp_res = st::create_paged_sequence_state(seq_pool, gdn_pool, kv_pool, max_tokens, stream);
    check(seq_ar_res.ok() && seq_sp_res.ok(), "A1 create ar & sp sequences");
    if (!seq_ar_res.ok() || !seq_sp_res.ok()) {
        (void)rt::shutdown_gdn_spec_history(gdn_hist);
        return;
    }
    auto seq_ar = seq_ar_res.release();
    auto seq_sp = seq_sp_res.release();

    const std::vector<int32_t> prompt = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39};
    std::vector<rt::ScheduledRequest> reqs;
    auto p_ar = rt::execute_batch(
        ex, make_single_batch(seq_ar, reqs, prompt.data(),
                              static_cast<uint32_t>(prompt.size()), 1u,
                              rt::ExecutionClass::PREFILL),
        stream);
    std::vector<float> l_ar, l_sp;
    std::vector<int32_t> t_ar, t_sp;
    if (p_ar.ok())
        check(read_logits_and_tokens(p_ar.value(), 1u, kVocab, l_ar, t_ar), "A1 read prefill ar");
    auto p_sp = rt::execute_batch(
        ex, make_single_batch(seq_sp, reqs, prompt.data(),
                              static_cast<uint32_t>(prompt.size()), 1u,
                              rt::ExecutionClass::PREFILL),
        stream);
    check(p_ar.ok() && p_sp.ok(), "A1 initial prefill");
    if (p_ar.ok() && p_sp.ok()) {
        check(read_logits_and_tokens(p_sp.value(), 1u, kVocab, l_sp, t_sp), "A1 read prefill sp");
        check(t_ar == t_sp && l_ar == l_sp, "A1 prefill anchor matches");
    }

    int32_t anchor_tok = (!t_ar.empty()) ? t_ar[0] : 5;
    uint32_t qsa_pos_cursor = 0u;

    const std::array<uint32_t, 12> accept_schedule{{
        7u, 3u, 0u, 0u, 0u, 2u, 5u, 0u, 7u, 1u, 0u, 4u
    }};

    for (std::size_t round = 0u; round < accept_schedule.size(); ++round) {
        const uint32_t accepted = accept_schedule[round];
        const uint32_t kept = accepted + 1u;

        std::vector<int32_t> batch_tokens(kVerifyRows);
        batch_tokens[0] = anchor_tok;
        for (uint32_t d = 1u; d < kVerifyRows; ++d) {
            batch_tokens[d] = static_cast<int32_t>((anchor_tok + (round + 1u) * 13u + d * 9u) % kVocab);
        }

        const uint32_t pos_before = seq_sp.position;
        const void* slot_conv_ptr = gdn_view.conv_base +
            static_cast<std::size_t>(seq_sp.slot) * gdn_view.conv_slot_stride;
        const void* slot_rec_ptr = gdn_view.recurrent_base +
            static_cast<std::size_t>(seq_sp.slot) * gdn_view.recurrent_slot_stride;
        check(hipMemcpyAsync(conv_snap, slot_conv_ptr, slot_conv_bytes, hipMemcpyDeviceToDevice,
                             stream) == hipSuccess,
              "A1 round snapshot conv");
        check(hipMemcpyAsync(rec_snap, slot_rec_ptr, slot_rec_bytes, hipMemcpyDeviceToDevice,
                             stream) == hipSuccess,
              "A1 round snapshot rec");

        rt::ExecuteBatchOptions opts{};
        opts.gdn_spec_history = rt::gdn_spec_history_view(gdn_hist, kVerifyRows);
        opts.gdn_compact.delta = compact_delta;
        opts.gdn_compact.k = compact_k;
        opts.gdn_compact.a = compact_a;
        opts.gdn_compact.delta_layer_stride = dper;
        opts.gdn_compact.k_layer_stride = kper;
        opts.gdn_compact.a_layer_stride = aper;
        opts.gdn_compact.defer_state_store = 1u;

        auto sp_res = rt::execute_batch(
            ex, make_single_batch(seq_sp, reqs, batch_tokens.data(), kVerifyRows, kVerifyRows,
                                  rt::ExecutionClass::SPEC_VERIFY),
            stream, opts);
        check(sp_res.ok(), "A1 round SPEC_VERIFY r=" + std::to_string(round));
        if (!sp_res.ok()) break;
        check(read_logits_and_tokens(sp_res.value(), kVerifyRows, kVocab, l_sp, t_sp),
              "A1 read verify logits r=" + std::to_string(round));

        std::vector<float> ar_logits_seq(kept * kVocab);
        std::vector<int32_t> ar_tokens_seq(kept);
        for (uint32_t step = 0u; step < kept; ++step) {
            auto dec = rt::execute_batch(
                ex, make_single_batch(seq_ar, reqs, &batch_tokens[step], 1u, 1u,
                                      rt::ExecutionClass::DECODE),
                stream);
            check(dec.ok(), "A1 reference DECODE r=" + std::to_string(round));
            if (!dec.ok()) break;
            std::vector<float> sl;
            std::vector<int32_t> st_tok;
            check(read_logits_and_tokens(dec.value(), 1u, kVocab, sl, st_tok), "A1 read ar decode");
            std::copy(sl.begin(), sl.end(), ar_logits_seq.begin() + step * kVocab);
            ar_tokens_seq[step] = st_tok[0];
        }

        for (uint32_t step = 0u; step < kept; ++step) {
            std::vector<float> a(ar_logits_seq.begin() + step * kVocab,
                                 ar_logits_seq.begin() + (step + 1u) * kVocab);
            std::vector<float> b(l_sp.begin() + step * kVocab,
                                 l_sp.begin() + (step + 1u) * kVocab);
            const double rel = rel_l2_f32(b, a);
            check(std::isfinite(rel) && rel < 5e-3 && t_sp[step] == ar_tokens_seq[step],
                  "A1 verify logit & argmax parity r=" + std::to_string(round) +
                      " acc=" + std::to_string(accepted) + " step=" + std::to_string(step));
        }

        void* mut_conv_ptr = const_cast<void*>(slot_conv_ptr);
        void* mut_rec_ptr = const_cast<void*>(slot_rec_ptr);
        check(hipMemcpyAsync(mut_conv_ptr, conv_snap, slot_conv_bytes, hipMemcpyDeviceToDevice,
                             stream) == hipSuccess,
              "A1 restore conv snap");
        check(hipMemcpyAsync(mut_rec_ptr, rec_snap, slot_rec_bytes, hipMemcpyDeviceToDevice,
                             stream) == hipSuccess,
              "A1 restore rec snap");
        check(rt::restore_gdn_spec_conv(gdn_pool, seq_sp.slot, gdn_hist, accepted, stream).ok(),
              "A1 restore_gdn_spec_conv");

        rt::DeviceRequestDescriptor hreq{};
        hreq.request_handle = seq_sp.request_handle();
        hreq.row_begin = 0u;
        hreq.row_count = kept;
        hreq.prefix_length = pos_before;
        hreq.sequence_length = pos_before + kept;
        check(hipMemcpyAsync(commit_req, &hreq, sizeof(hreq), hipMemcpyHostToDevice,
                             stream) == hipSuccess,
              "A1 upload commit_req");
        check(rt::commit_gdn_compact_log(gdn_pool, seq_sp.slot, opts.gdn_compact, commit_req,
                                         kept, static_cast<uint32_t>(tc.linear_num_key_heads),
                                         stream, nullptr, 0u, true).ok(),
              "A1 commit_gdn_compact_log");
        seq_sp.position = pos_before + kept;
        check(st::rollback_sequence_append(seq_sp, ceil_div_u32(seq_sp.position, page_tokens),
                                           stream).ok(),
              "A1 rollback_sequence_append");
        check(seq_sp.position == seq_ar.position &&
                  seq_sp.block_table.size() == seq_ar.block_table.size(),
              "A1 position and KV page count match oracle after rollback");

        std::vector<shelf::bf16_t> qsa_keys_h(kVerifyRows * kQsaHeadDim);
        for (auto& v : qsa_keys_h) v.data = shelf::f32_to_bf16_rne(dist(rng));
        std::vector<uint32_t> qsa_pos_h(kVerifyRows);
        for (uint32_t i = 0u; i < kVerifyRows; ++i) qsa_pos_h[i] = qsa_pos_cursor + i;
        check(hipMemcpyAsync(d_qsa_keys, qsa_keys_h.data(),
                             qsa_keys_h.size() * sizeof(shelf::bf16_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess,
              "A1 upload QSA keys");
        check(hipMemcpyAsync(d_qsa_pos, qsa_pos_h.data(),
                             qsa_pos_h.size() * sizeof(uint32_t),
                             hipMemcpyHostToDevice, stream) == hipSuccess,
              "A1 upload QSA positions");

        rt::DeviceRequestDescriptor qdesc{};
        qdesc.request_handle.slot = 0u;
        qdesc.row_begin = 0u;
        qdesc.row_count = kVerifyRows;
        check(hipMemcpyAsync(d_qsa_req, &qdesc, sizeof(qdesc), hipMemcpyHostToDevice, stream) == hipSuccess,
              "A1 upload QSA verify desc");
        auto qargs = make_qsa_args();
        qargs.raw_keys = d_qsa_keys;
        qargs.positions = d_qsa_pos;
        qargs.requests = d_qsa_req;
        qargs.partial_history = qsa_hist.qsa.partial;
        qargs.count_history = qsa_hist.qsa.counts;
        qargs.history_rows = qsa_hist.qsa.rows;
        qargs.history_partial_state_stride = qsa_hist.qsa.partial_state_stride;
        qargs.history_count_state_stride = qsa_hist.qsa.count_state_stride;
        qargs.num_requests = 1u;
        qargs.actual_rows = kVerifyRows;
        check(shelf::kernel::launch_qsa_key_cache_batch(qargs, stream) == hipSuccess,
              "A1 QSA speculative verify batch launch");
        if (kept < kVerifyRows) {
            check(st::restore_spec_state(spec_pools, 0u, qsa_hist, kept, stream).ok(),
                  "A1 QSA restore_spec_state rollback");
        }

        for (uint32_t step = 0u; step < kept; ++step) {
            rt::DeviceRequestDescriptor rdesc{};
            rdesc.request_handle.slot = 1u;
            rdesc.row_begin = 0u;
            rdesc.row_count = 1u;
            check(hipMemcpyAsync(d_qsa_req, &rdesc, sizeof(rdesc), hipMemcpyHostToDevice, stream) == hipSuccess,
                  "A1 upload QSA ref desc");
            auto rargs = make_qsa_args();
            rargs.raw_keys = d_qsa_keys + static_cast<std::size_t>(step) * kQsaHeadDim;
            rargs.positions = d_qsa_pos + step;
            rargs.requests = d_qsa_req;
            rargs.num_requests = 1u;
            rargs.actual_rows = 1u;
            check(shelf::kernel::launch_qsa_key_cache_batch(rargs, stream) == hipSuccess,
                  "A1 QSA sequential oracle step");
        }
        qsa_pos_cursor += kept;
        anchor_tok = ar_tokens_seq.back();
    }

    check(hipStreamSynchronize(stream) == hipSuccess, "A1 sync after 12 rounds");

    std::vector<shelf::bf16_t> conv_ar(gdn_view.conv_slot_stride);
    std::vector<shelf::bf16_t> conv_sp(gdn_view.conv_slot_stride);
    std::vector<st::GdnStateScalar> rec_ar(gdn_view.recurrent_slot_stride);
    std::vector<st::GdnStateScalar> rec_sp(gdn_view.recurrent_slot_stride);
    check(hipMemcpy(conv_ar.data(),
                    gdn_view.conv_base + static_cast<std::size_t>(seq_ar.slot) * gdn_view.conv_slot_stride,
                    slot_conv_bytes, hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(conv_sp.data(),
                        gdn_view.conv_base + static_cast<std::size_t>(seq_sp.slot) * gdn_view.conv_slot_stride,
                        slot_conv_bytes, hipMemcpyDeviceToHost) == hipSuccess,
          "A1 readback GDN conv states");
    check(std::memcmp(conv_ar.data(), conv_sp.data(), slot_conv_bytes) == 0,
          "A1 GDN conv1d history matches target-only oracle bit-for-bit after 12 rounds");

    check(hipMemcpy(rec_ar.data(),
                    gdn_view.recurrent_base + static_cast<std::size_t>(seq_ar.slot) * gdn_view.recurrent_slot_stride,
                    slot_rec_bytes, hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(rec_sp.data(),
                        gdn_view.recurrent_base + static_cast<std::size_t>(seq_sp.slot) * gdn_view.recurrent_slot_stride,
                        slot_rec_bytes, hipMemcpyDeviceToHost) == hipSuccess,
          "A1 readback GDN recurrent states");
    double rec_max_abs = 0.0;
    for (std::size_t i = 0u; i < rec_ar.size(); ++i) {
        const double a = static_cast<double>(rec_ar[i]);
        const double b = static_cast<double>(rec_sp[i]);
        if (!std::isfinite(a) || !std::isfinite(b)) {
            rec_max_abs = 1e9;
            break;
        }
        rec_max_abs = std::max(rec_max_abs, std::abs(a - b));
    }
    check(rec_max_abs < 1e-3, "A1 GDN recurrent F32 state matches oracle after 12 rounds");

    auto read_qsa = [&](uint32_t slot, std::vector<uint8_t>& pooled, std::vector<uint16_t>& scales,
                        std::vector<shelf::bf16_t>& partial, uint32_t& pool_cnt, uint32_t& part_cnt) {
        auto s = qsa_pool.qsa_state(slot, 0u);
        const auto dt = qsa_pool.layout().index_dtype;
        const std::size_t eb = st::qsa_index_elem_bytes(dt);
        pooled.resize(static_cast<std::size_t>(kQsaMaxBlocks) * kQsaHeadDim * eb);
        const void* psrc = dt == st::QsaIndexDType::BF16
            ? static_cast<const void*>(s.pooled.data<shelf::bf16_t>())
            : static_cast<const void*>(s.pooled.data<uint8_t>());
        check(hipMemcpy(pooled.data(), psrc, pooled.size(), hipMemcpyDeviceToHost) == hipSuccess, "A1 QSA readback");
        if (st::qsa_index_has_scale(dt)) {
            scales.resize(kQsaMaxBlocks);
            check(hipMemcpy(scales.data(), s.pooled_scales.data<uint16_t>(),
                            scales.size() * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess, "A1 QSA readback");
        }
        partial.resize(kQsaCompress * kQsaHeadDim);
        check(hipMemcpy(partial.data(), s.partial.data<shelf::bf16_t>(),
                        partial.size() * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess, "A1 QSA readback");
        check(hipMemcpy(&pool_cnt, s.pool_count.data<uint32_t>(), sizeof(pool_cnt), hipMemcpyDeviceToHost) == hipSuccess, "A1 QSA readback");
        check(hipMemcpy(&part_cnt, s.partial_count.data<uint32_t>(), sizeof(part_cnt), hipMemcpyDeviceToHost) == hipSuccess, "A1 QSA readback");
    };
    std::vector<uint8_t> qp0, qp1;
    std::vector<uint16_t> qs0, qs1;
    std::vector<shelf::bf16_t> qpart0, qpart1;
    uint32_t qpc0 = 0u, qpc1 = 0u, qpt0 = 0u, qpt1 = 0u;
    read_qsa(0u, qp0, qs0, qpart0, qpc0, qpt0);
    read_qsa(1u, qp1, qs1, qpart1, qpc1, qpt1);
    const std::size_t active_blocks = qpc1;
    const std::size_t block_bytes =
        static_cast<std::size_t>(kQsaHeadDim) * st::qsa_index_elem_bytes(qsa_pool.layout().index_dtype);
    check(qpc0 == qpc1 && qpt0 == qpt1 && qpc0 == qsa_pos_cursor / kQsaCompress &&
              qpt0 == qsa_pos_cursor % kQsaCompress,
          "A1 QSA pool_count and partial_count match sequential oracle after 12 rounds");
    check(active_blocks > 0u && active_blocks <= kQsaMaxBlocks &&
              std::memcmp(qp0.data(), qp1.data(), active_blocks * block_bytes) == 0 &&
              (!st::qsa_index_has_scale(qsa_pool.layout().index_dtype) ||
               std::memcmp(qs0.data(), qs1.data(), active_blocks * sizeof(uint16_t)) == 0),
          "A1 QSA active pooled keys and scales match sequential oracle bit-for-bit");
    check(qpt0 == 0u || (qpt0 < kQsaCompress &&
              std::memcmp(qpart0.data(), qpart1.data(),
                          static_cast<std::size_t>(qpt0) * kQsaHeadDim * sizeof(shelf::bf16_t)) == 0),
          "A1 QSA partial keys match sequential oracle bit-for-bit");

    auto final_ar = rt::execute_batch(
        ex, make_single_batch(seq_ar, reqs, &anchor_tok, 1u, 1u, rt::ExecutionClass::DECODE), stream);
    std::vector<float> fl_ar, fl_sp;
    std::vector<int32_t> ft_ar, ft_sp;
    if (final_ar.ok())
        check(read_logits_and_tokens(final_ar.value(), 1u, kVocab, fl_ar, ft_ar), "A1 read final oracle");
    auto final_sp = rt::execute_batch(
        ex, make_single_batch(seq_sp, reqs, &anchor_tok, 1u, 1u, rt::ExecutionClass::DECODE), stream);
    check(final_ar.ok() && final_sp.ok(), "A1 final post-12-round DECODE");
    if (final_ar.ok() && final_sp.ok()) {
        check(read_logits_and_tokens(final_sp.value(), 1u, kVocab, fl_sp, ft_sp),
              "A1 read final logits");
        const double final_rel = rel_l2_f32(fl_sp, fl_ar);
        check(std::isfinite(final_rel) && final_rel < 5e-3 && ft_ar[0] == ft_sp[0],
              "A1 final post-12-round logits & argmax match sequential oracle");
    }

    check(st::release_paged_sequence_state(seq_ar, stream).ok() &&
              st::release_paged_sequence_state(seq_sp, stream).ok(),
          "A1 release sequences");
    check(qsa_pool.release(0u).ok() && qsa_pool.release(1u).ok(), "A1 release QSA slots");
    check(rt::shutdown_gdn_spec_history(gdn_hist).ok(), "A1 shutdown GDN spec history");
    check(kv_pool.num_used_pages() == 0u && seq_pool.num_used_slots() == 0u &&
              gdn_pool.num_used_slots() == 0u && qsa_pool.num_used_slots() == 0u,
          "A1 zero leaked pages and slots after rollback oracle");
}

void test_a2_prefix_l3_crc_corruption_and_mtp_boundary(
    shelf::gpu::GpuArena& arena,
    rt::Executor& ex,
    st::SequenceSlotPool& seq_pool,
    st::GdnStatePool& gdn_pool,
    st::PagedKVPool& kv_pool,
    uint32_t page_tokens,
    uint32_t max_tokens,
    hipStream_t stream) {
    constexpr std::size_t kStatePayloadBytes = 4096u;
    std::vector<std::byte> state_in(kStatePayloadBytes);
    for (std::size_t i = 0u; i < kStatePayloadBytes; ++i) {
        state_in[i] = static_cast<std::byte>((i * 37u + 19u) & 0xFFu);
    }
    std::vector<uint8_t> blob(sizeof(rt::KvTierStateBlobHeader) + kStatePayloadBytes);
    std::size_t written = 0u;
    check(rt::encode_kv_tier_state_blob(state_in, 16u, 32u, rt::KvTierStateFormat::Fp32,
                                        blob, written).ok() &&
              written == blob.size(),
          "A2 encode_kv_tier_state_blob valid");

    std::vector<std::byte> state_out(kStatePayloadBytes);
    uint32_t out_ring_len = 0u;
    uint32_t out_ring_next = 0u;
    check(rt::decode_kv_tier_state_blob(blob, rt::KvTierStateFormat::Fp32,
                                        state_out, out_ring_len, out_ring_next).ok() &&
              state_out == state_in && out_ring_len == 16u && out_ring_next == 32u,
          "A2 decode_kv_tier_state_blob clean roundtrip");

    {
        auto bad_magic = blob;
        bad_magic[0] ^= 0x01u;
        check(!rt::decode_kv_tier_state_blob(bad_magic, rt::KvTierStateFormat::Fp32,
                                             state_out, out_ring_len, out_ring_next).ok(),
              "A2 1-bit magic corruption rejected");
    }
    {
        check(!rt::decode_kv_tier_state_blob(blob, rt::KvTierStateFormat::GdnInt8,
                                             state_out, out_ring_len, out_ring_next).ok(),
              "A2 state format version mismatch rejected");
    }
    {
        check(!rt::decode_kv_tier_state_blob(std::span<const uint8_t>(blob.data(), 12u),
                                             rt::KvTierStateFormat::Fp32,
                                             state_out, out_ring_len, out_ring_next).ok(),
              "A2 truncated state header rejected");
    }
    {
        auto truncated_payload = blob;
        truncated_payload.pop_back();
        check(!rt::decode_kv_tier_state_blob(truncated_payload, rt::KvTierStateFormat::Fp32,
                                             state_out, out_ring_len, out_ring_next).ok(),
              "A2 truncated state payload rejected");
    }
    {
        auto oversized = blob;
        oversized.push_back(0xAAu);
        check(!rt::decode_kv_tier_state_blob(oversized, rt::KvTierStateFormat::Fp32,
                                             state_out, out_ring_len, out_ring_next).ok(),
              "A2 trailing garbage in state blob rejected");
    }

    const uint32_t expected_crc = rt::kv_tier_payload_crc32(blob.data(), blob.size());
    check(rt::verify_kv_tier_payload_crc32(blob.data(), blob.size(), expected_crc).ok(),
          "A2 CRC32 verifies clean L3 blob");
    for (std::size_t flip_pos : {std::size_t{0u}, sizeof(rt::KvTierStateBlobHeader),
                                 blob.size() / 2u, blob.size() - 1u}) {
        auto corrupted = blob;
        corrupted[flip_pos] ^= 0x04u;
        check(!rt::verify_kv_tier_payload_crc32(corrupted.data(), corrupted.size(), expected_crc).ok(),
              "A2 1-bit payload corruption detected by CRC32 at offset=" + std::to_string(flip_pos));
    }

    rt::PrefixStateBindings bindings{};
    bindings.kv = &kv_pool;
    bindings.gdn = &gdn_pool;
    rt::PrefixCacheConfig pcfg{};
    pcfg.checkpoints = 4u;
    pcfg.capture_slots = 2u;
    pcfg.min_prefix_tokens = page_tokens;
    pcfg.save_interval = page_tokens;
    pcfg.spec_ring_bytes = 1024u;
    auto pfx_res = rt::PrefixCache::create(arena, bindings, pcfg);
    check(pfx_res.ok(), "A2 PrefixCache create");
    if (!pfx_res.ok()) return;
    auto pfx = pfx_res.release();

    auto codec_res = st::ColdPageCodec::create(4u);
    check(codec_res.ok(), "A2 ColdPageCodec create");
    if (!codec_res.ok()) {
        (void)pfx.shutdown();
        return;
    }
    auto codec = codec_res.release();

    const uint32_t prefix_len = page_tokens * 2u;
    std::vector<int32_t> prompt_i32(prefix_len + 5u);
    std::vector<uint32_t> prompt_u32(prefix_len + 5u);
    for (std::size_t i = 0u; i < prompt_i32.size(); ++i) {
        prompt_i32[i] = static_cast<int32_t>((i * 11u + 5u) % kVocab);
        prompt_u32[i] = static_cast<uint32_t>(prompt_i32[i]);
    }

    auto seq_src_res = st::create_paged_sequence_state(seq_pool, gdn_pool, kv_pool, max_tokens, stream);
    check(seq_src_res.ok(), "A2 create source seq");
    if (!seq_src_res.ok()) {
        (void)codec.shutdown();
        (void)pfx.shutdown();
        return;
    }
    auto seq_src = seq_src_res.release();

    std::vector<rt::ScheduledRequest> reqs;
    auto pre_src = rt::execute_batch(
        ex, make_single_batch(seq_src, reqs, prompt_i32.data(), prefix_len, 1u,
                              rt::ExecutionClass::PREFILL),
        stream);
    check(pre_src.ok(), "A2 source prefill 2 pages");
    std::vector<float> oracle_logits;
    std::vector<int32_t> oracle_tokens;
    auto tail_src = rt::execute_batch(
        ex, make_single_batch(seq_src, reqs, prompt_i32.data() + prefix_len, 5u, 1u,
                              rt::ExecutionClass::PREFILL),
        stream);
    check(tail_src.ok(), "A2 source tail prefill");
    if (tail_src.ok()) {
        check(read_logits_and_tokens(tail_src.value(), 1u, kVocab, oracle_logits, oracle_tokens),
              "A2 read oracle logits");
    }

    auto seq_cap_res = st::create_paged_sequence_state(seq_pool, gdn_pool, kv_pool, max_tokens, stream);
    check(seq_cap_res.ok(), "A2 create capture seq");
    if (seq_cap_res.ok()) {
        auto seq_cap = seq_cap_res.release();
        auto pre_cap = rt::execute_batch(
            ex, make_single_batch(seq_cap, reqs, prompt_i32.data(), prefix_len, 1u,
                                  rt::ExecutionClass::PREFILL),
            stream);
        check(pre_cap.ok(), "A2 capture prefill 2 pages");

        auto ring_k_alloc = arena.allocate_aligned(512u, 256u);
        auto ring_v_alloc = arena.allocate_aligned(512u, 256u);
        check(ring_k_alloc.ok() && ring_v_alloc.ok(), "A2 alloc spec ring");
        if (ring_k_alloc.ok() && ring_v_alloc.ok()) {
            rt::SpecRingRef good_ring{};
            good_ring.k = static_cast<const shelf::bf16_t*>(ring_k_alloc.value().data());
            good_ring.v = static_cast<const shelf::bf16_t*>(ring_v_alloc.value().data());
            good_ring.length = 16u;
            good_ring.next_position = prefix_len;

            auto cap_id_res = pfx.begin_capture(seq_cap, stream);
            check(cap_id_res.ok(), "A2 begin_capture");
            if (cap_id_res.ok()) {
                const rt::CaptureId cap_id = cap_id_res.value();
                check(pfx.capture_boundary(cap_id, seq_cap, stream).ok(), "A2 capture_boundary");
                check(!pfx.save_captured_boundary(cap_id, seq_cap, prompt_u32, prefix_len - 1u,
                                                  stream, &good_ring).ok(),
                      "A2 non-page-aligned boundary save rejected");
                check(!pfx.save_captured_boundary(cap_id + 0x00010000u, seq_cap, prompt_u32,
                                                  prefix_len, stream, &good_ring).ok(),
                      "A2 stale capture generation handle rejected");
                check(pfx.save_captured_boundary(cap_id, seq_cap, prompt_u32, prefix_len,
                                                 stream, &good_ring).ok(),
                      "A2 save_captured_boundary with valid MTP ring");
                check(!pfx.save_output_tail(cap_id, seq_cap, prompt_u32, prefix_len,
                                            stream, &good_ring).ok(),
                      "A2 save_output_tail rejects position != tokens.size()");
                check(pfx.cancel_capture(cap_id).ok(), "A2 cancel_capture cleanup");
            }
        }

        const rt::PrefixHit hit = pfx.lookup(prompt_u32);
        check(hit.hit() && hit.state_position == prefix_len && hit.ring_covers_state(),
              "A2 PrefixHit valid with matching MTP ring boundary");

        rt::PrefixHit drifted_hit = hit;
        drifted_hit.ring_next_position = prefix_len - 1u;
        check(!drifted_hit.ring_covers_state(),
              "A2 MTP ring boundary drift (next_position != state_position) detected");
        rt::PrefixHit empty_ring_hit = hit;
        empty_ring_hit.ring_length = 0u;
        check(!empty_ring_hit.ring_covers_state(),
              "A2 empty MTP ring length detected");

        const std::size_t packed_page_bytes = st::ColdPageCodec::packed_page_bytes(kv_pool);
        std::vector<uint8_t> packed_kv(seq_cap.block_table.size() * packed_page_bytes);
        check(codec.pack_pages_to_host(kv_pool, seq_cap.block_table, packed_kv.data(),
                                       packed_kv.size(), stream).ok(),
              "A2 pack KV pages for L3 corruption injection");
        const uint32_t kv_crc = rt::kv_tier_payload_crc32(packed_kv.data(), packed_kv.size());

        check(!packed_kv.empty() &&
              !codec.unpack_pages_from_host(kv_pool, seq_cap.block_table, packed_kv.data(),
                                            packed_kv.size() - 1u, stream).ok(),
              "A2 ColdPageCodec rejects short packed page length");
        const std::array<st::PageId, 1> invalid_pages{{kv_pool.num_pages()}};
        check(!codec.unpack_pages_from_host(kv_pool, invalid_pages, packed_kv.data(),
                                            packed_page_bytes, stream).ok(),
              "A2 ColdPageCodec rejects out-of-range page id");

        auto corrupted_kv = packed_kv;
        check(!corrupted_kv.empty(), "A2 captured KV pages are nonempty");
        if (!corrupted_kv.empty()) corrupted_kv[packed_kv.size() / 3u] ^= 0x80u;
        const auto crc_st = rt::verify_kv_tier_payload_crc32(
            corrupted_kv.data(), corrupted_kv.size(), kv_crc);
        check(!crc_st.ok(), "A2 1-bit KV page corruption detected before restore");

        check(st::release_paged_sequence_state(seq_cap, stream).ok(), "A2 release capture seq");
    }

    check(st::release_paged_sequence_state(seq_src, stream).ok(), "A2 release source seq");
    check(pfx.shutdown().ok(), "A2 PrefixCache shutdown");
    check(codec.shutdown().ok(), "A2 ColdPageCodec shutdown");
    check(kv_pool.num_used_pages() == 0u && seq_pool.num_used_slots() == 0u &&
              gdn_pool.num_used_slots() == 0u,
          "A2 zero leaked pages after corrupt-restore rejection & PrefixCache shutdown");

    auto seq_fb_res = st::create_paged_sequence_state(seq_pool, gdn_pool, kv_pool, max_tokens, stream);
    check(seq_fb_res.ok(), "A2 create fallback seq");
    if (seq_fb_res.ok()) {
        auto seq_fb = seq_fb_res.release();
        auto fb_out = rt::execute_batch(
            ex, make_single_batch(seq_fb, reqs, prompt_i32.data(),
                                  static_cast<uint32_t>(prompt_i32.size()), 1u,
                                  rt::ExecutionClass::PREFILL),
            stream);
        check(fb_out.ok(), "A2 fallback full prefill succeeds");
        if (fb_out.ok()) {
            std::vector<float> fb_logits;
            std::vector<int32_t> fb_tokens;
            check(read_logits_and_tokens(fb_out.value(), 1u, kVocab, fb_logits, fb_tokens),
                  "A2 read fallback logits");
            const double rel = rel_l2_f32(fb_logits, oracle_logits);
            check(std::isfinite(rel) && rel < 5e-3 && fb_tokens[0] == oracle_tokens[0],
                  "A2 fallback recompute matches clean oracle");
        }
        check(st::release_paged_sequence_state(seq_fb, stream).ok(), "A2 release fallback seq");
    }
    check(kv_pool.num_used_pages() == 0u && seq_pool.num_used_slots() == 0u &&
              gdn_pool.num_used_slots() == 0u,
          "A2 zero leaked pages and slots after fallback");
}

void test_a3_hip_graph_replay_varying_len_conc_reset_accounting(
    rt::Executor& ex,
    st::SequenceSlotPool& seq_pool,
    st::GdnStatePool& gdn_pool,
    st::PagedKVPool& kv_pool,
    uint32_t max_tokens,
    hipStream_t stream) {
#ifdef SHELF_HIP_GRAPH
    uint32_t replays = 0;
#endif

    const std::array<uint32_t, 5> round_lengths{{9u, 17u, 33u, 49u, 65u}};

    for (std::size_t r = 0u; r < round_lengths.size(); ++r) {
        const uint32_t len0 = round_lengths[r];
        const uint32_t len1 = round_lengths[(r + 2u) % round_lengths.size()];
        const uint32_t len2 = round_lengths[(r + 4u) % round_lengths.size()];

        std::vector<int32_t> p0(len0), p1(len1), p2(len2);
        for (uint32_t i = 0u; i < len0; ++i) p0[i] = static_cast<int32_t>((i * 5u + r * 7u + 1u) % kVocab);
        for (uint32_t i = 0u; i < len1; ++i) p1[i] = static_cast<int32_t>((i * 9u + r * 11u + 3u) % kVocab);
        for (uint32_t i = 0u; i < len2; ++i) p2[i] = static_cast<int32_t>((i * 13u + r * 17u + 5u) % kVocab);

        auto s0_res = st::create_paged_sequence_state(seq_pool, gdn_pool, kv_pool, max_tokens, stream);
        auto s1_res = st::create_paged_sequence_state(seq_pool, gdn_pool, kv_pool, max_tokens, stream);
        auto s2_res = st::create_paged_sequence_state(seq_pool, gdn_pool, kv_pool, max_tokens, stream);
        auto ref0_res = st::create_paged_sequence_state(seq_pool, gdn_pool, kv_pool, max_tokens, stream);
        auto ref1_res = st::create_paged_sequence_state(seq_pool, gdn_pool, kv_pool, max_tokens, stream);
        auto ref2_res = st::create_paged_sequence_state(seq_pool, gdn_pool, kv_pool, max_tokens, stream);
        check(s0_res.ok() && s1_res.ok() && s2_res.ok() && ref0_res.ok() && ref1_res.ok() && ref2_res.ok(),
              "A3 create round sequences r=" + std::to_string(r));
        if (!s0_res.ok() || !s1_res.ok() || !s2_res.ok() || !ref0_res.ok() || !ref1_res.ok() || !ref2_res.ok()) break;

        std::optional<st::PagedSequenceState> s0;
        std::optional<st::PagedSequenceState> ref0;
        s0.emplace(s0_res.release());
        auto s1 = s1_res.release();
        auto s2 = s2_res.release();
        ref0.emplace(ref0_res.release());
        auto ref1 = ref1_res.release();
        auto ref2 = ref2_res.release();

        std::vector<rt::ScheduledRequest> reqs;
        check(rt::execute_batch(ex, make_single_batch(*s0, reqs, p0.data(), len0, 1u, rt::ExecutionClass::PREFILL), stream).ok() &&
                  rt::execute_batch(ex, make_single_batch(s1, reqs, p1.data(), len1, 1u, rt::ExecutionClass::PREFILL), stream).ok() &&
                  rt::execute_batch(ex, make_single_batch(s2, reqs, p2.data(), len2, 1u, rt::ExecutionClass::PREFILL), stream).ok() &&
                  rt::execute_batch(ex, make_single_batch(*ref0, reqs, p0.data(), len0, 1u, rt::ExecutionClass::PREFILL), stream).ok() &&
                  rt::execute_batch(ex, make_single_batch(ref2, reqs, p2.data(), len2, 1u, rt::ExecutionClass::PREFILL), stream).ok() &&
                  rt::execute_batch(ex, make_single_batch(ref1, reqs, p1.data(), len1, 1u, rt::ExecutionClass::PREFILL), stream).ok(),
              "A3 varying-length prefills r=" + std::to_string(r));

        int32_t tok0 = p0.back();
        int32_t tok1 = p1.back();
        int32_t tok2 = p2.back();

        for (uint32_t step = 0u; step < 5u; ++step) {
            const std::vector<int32_t> batch_toks{tok0, tok1};
            std::vector<float> lc2, lr0, lr1;
            std::vector<int32_t> tc2, tr0, tr1;
#ifdef SHELF_HIP_GRAPH
            shelf::execution::perf_stats_reset();
#endif
            auto c2_res = rt::execute_batch(
                ex, make_multi_decode_batch({&(*s0), &s1}, batch_toks, reqs), stream);
#ifdef SHELF_HIP_GRAPH
            if (c2_res.ok() && shelf::execution::perf_stats_enabled() &&
                shelf::execution::perf_stats_instance().logical_dispatches == 0u &&
                shelf::execution::perf_stats_instance().physical_kernel_launches == 0u &&
                std::any_of(ex.batch_graph_cache.begin(), ex.batch_graph_cache.end(), [](const auto& slot) {
                    return slot.valid && slot.request_count == 2u && slot.token_count == 2u;
                })) ++replays;
#endif
            check(c2_res.ok() && read_logits_and_tokens(c2_res.value(), 2u, kVocab, lc2, tc2),
                  "A3 snapshot conc=2 before reusing executor outputs");
            auto r0_res = rt::execute_batch(
                ex, make_single_batch(*ref0, reqs, &tok0, 1u, 1u, rt::ExecutionClass::DECODE), stream);
            check(r0_res.ok() && read_logits_and_tokens(r0_res.value(), 1u, kVocab, lr0, tr0),
                  "A3 read first reference");
            auto r1_res = rt::execute_batch(
                ex, make_single_batch(ref1, reqs, &tok1, 1u, 1u, rt::ExecutionClass::DECODE), stream);
            check(r1_res.ok() && read_logits_and_tokens(r1_res.value(), 1u, kVocab, lr1, tr1),
                  "A3 read second reference");
            if (c2_res.ok() && r0_res.ok() && r1_res.ok()) {
                std::vector<float> lc2_0(lc2.begin(), lc2.begin() + kVocab);
                std::vector<float> lc2_1(lc2.begin() + kVocab, lc2.end());
                check(all_finite_and_nonzero(lc2_0) && all_finite_and_nonzero(lc2_1),
                      "A3 no zero-logit overwrite in conc=2 (B-24)");
                const double e0 = rel_l2_f32(lc2_0, lr0);
                const double e1 = rel_l2_f32(lc2_1, lr1);
                check(std::isfinite(e0) && e0 < 5e-3 && tc2[0] == tr0[0] &&
                          std::isfinite(e1) && e1 < 5e-3 && tc2[1] == tr1[0],
                      "A3 conc=2 matches conc=1 oracle r=" + std::to_string(r) +
                          " step=" + std::to_string(step));
                tok0 = tr0[0];
                tok1 = tr1[0];
            }

            if (step == 2u) {
                check(st::release_paged_sequence_state(*s0, stream).ok() &&
                          st::release_paged_sequence_state(*ref0, stream).ok(),
                      "A3 mid-flight reset slot0");
                s0.reset();
                ref0.reset();
                auto s0_new = st::create_paged_sequence_state(seq_pool, gdn_pool, kv_pool, max_tokens, stream);
                auto ref0_new = st::create_paged_sequence_state(seq_pool, gdn_pool, kv_pool, max_tokens, stream);
                check(s0_new.ok() && ref0_new.ok(), "A3 recreate slot0 after mid-flight reset");
                if (!s0_new.ok() || !ref0_new.ok()) return;
                {
                    s0.emplace(s0_new.release());
                    ref0.emplace(ref0_new.release());
                    const uint32_t new_len = 25u + static_cast<uint32_t>(r * 8u);
                    std::vector<int32_t> p_new(new_len);
                    for (uint32_t i = 0u; i < new_len; ++i) {
                        p_new[i] = static_cast<int32_t>((i * 19u + r * 3u + 2u) % kVocab);
                    }
                    check(rt::execute_batch(ex, make_single_batch(*s0, reqs, p_new.data(), new_len, 1u, rt::ExecutionClass::PREFILL), stream).ok() &&
                              rt::execute_batch(ex, make_single_batch(*ref0, reqs, p_new.data(), new_len, 1u, rt::ExecutionClass::PREFILL), stream).ok(),
                          "A3 mid-flight recreated slot0 prefill");
                    tok0 = p_new.back();
                }

                const std::vector<int32_t> batch3{tok0, tok1, tok2};
                auto c3_res = rt::execute_batch(
                    ex, make_multi_decode_batch({&(*s0), &s1, &s2}, batch3, reqs), stream);
                check(c3_res.ok(), "A3 conc=3 mixed decode step");
                if (c3_res.ok()) {
                    std::vector<float> lc3;
                    std::vector<int32_t> tc3;
                    check(read_logits_and_tokens(c3_res.value(), 3u, kVocab, lc3, tc3),
                          "A3 read conc=3 logits");
                    std::array<st::PagedSequenceState*, 3> refs{&*ref0, &ref1, &ref2};
                    for (uint32_t lane = 0u; lane < 3u; ++lane) {
                        std::vector<float> slice(lc3.begin() + lane * kVocab,
                                                 lc3.begin() + (lane + 1u) * kVocab);
                        auto ref = rt::execute_batch(ex, make_single_batch(*refs[lane], reqs,
                            &batch3[lane], 1u, 1u, rt::ExecutionClass::DECODE), stream);
                        std::vector<float> logits;
                        std::vector<int32_t> tokens;
                        check(ref.ok() && read_logits_and_tokens(ref.value(), 1u, kVocab, logits, tokens) &&
                              all_finite_and_nonzero(slice) && rel_l2_f32(slice, logits) < 5e-3 &&
                              tc3[lane] == tokens[0], "A3 conc=3 lane matches sequential decode");
                    }
                    tok2 = tc3[2];
                }
            }
        }

        check(st::release_paged_sequence_state(*s0, stream).ok() &&
                  st::release_paged_sequence_state(s1, stream).ok() &&
                  st::release_paged_sequence_state(s2, stream).ok() &&
                  st::release_paged_sequence_state(*ref0, stream).ok() &&
                  st::release_paged_sequence_state(ref1, stream).ok() &&
                  st::release_paged_sequence_state(ref2, stream).ok(),
              "A3 release all sequences at round end r=" + std::to_string(r));
        check(hipStreamSynchronize(stream) == hipSuccess, "A3 stream sync r=" + std::to_string(r));
        check(hipGetLastError() == hipSuccess, "A3 zero HIP errors r=" + std::to_string(r));
        check(kv_pool.num_used_pages() == 0u && seq_pool.num_used_slots() == 0u &&
                  gdn_pool.num_used_slots() == 0u,
              "A3 strict zero accounting (kv_used_pages==0, active_seqs==0, gdn_slots==0) r=" +
                  std::to_string(r));
    }
#ifdef SHELF_HIP_GRAPH
    check(!ex.graph_failed && replays > 0u, "A3 observed cached HIP Graph replay for two requests");
    std::printf("A3 conc=2 graph replays=%u\n", replays);
#endif
}

}

int main() {
    setenv("SHELF_QWEN35_PERF_STATS", "1", 1);
    const auto t0 = std::chrono::steady_clock::now();
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices < 1) {
        std::printf("SKIP: no HIP device\n");
        return 77;
    }
    if (hipSetDevice(0) != hipSuccess) {
        std::fprintf(stderr, "FAIL: hipSetDevice(0)\n");
        return 1;
    }
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) {
        std::fprintf(stderr, "FAIL: hipStreamCreate\n");
        return 1;
    }

    shelf_test::ScopedTempDir temp_dir("pillar_a_rollback_");
    check(temp_dir.ok(), "ScopedTempDir create");
    if (!temp_dir.ok()) {
        shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));
        return 1;
    }
    check(write_hybrid_moe_fixture(temp_dir.path()), "write synthetic 2-layer hybrid MoE fixture");
    if (g_fail > 0) {
        shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));
        return 1;
    }

    auto arena_res = shelf::gpu::GpuArena::create(0, 1024ull * 1024ull * 1024ull);
    check(arena_res.ok(), "GpuArena create");
    if (!arena_res.ok()) {
        shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));
        return 1;
    }
    auto arena = arena_res.release();

    auto loaded_res = shelf::models::LoadedModel::load(temp_dir.path().string(), arena, stream);
    check(loaded_res.ok(), "LoadedModel::load synthetic hybrid MoE");
    if (!loaded_res.ok()) {
        (void)arena.shutdown();
        shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));
        return 1;
    }
    auto loaded = loaded_res.release();
    const auto& tc = loaded.hybrid_config();

    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kMaxTokens = 256u;
    constexpr uint32_t kMaxSeqs = 8u;
    const uint32_t attn_layers = q35::qwen35_stage_attention_layers(tc, {});
    const uint32_t num_pages = (kMaxTokens / kPageTokens) * kMaxSeqs;

    auto seq_pool_res = st::SequenceSlotPool::create(arena, kMaxSeqs, kMaxTokens / kPageTokens);
    auto gdn_pool_res = st::GdnStatePool::create(arena, kMaxSeqs, q35::make_qwen35_gdn_state_layout(tc));
    auto kv_pool_res = st::PagedKVPool::create(
        arena, num_pages, kPageTokens, attn_layers,
        static_cast<uint32_t>(tc.num_key_value_heads),
        static_cast<uint32_t>(tc.attention_head_dim),
        shelf::kernel::KVCacheDType::BF16, {});
    check(seq_pool_res.ok() && gdn_pool_res.ok() && kv_pool_res.ok(), "create state pools");
    if (!seq_pool_res.ok() || !gdn_pool_res.ok() || !kv_pool_res.ok()) {
        (void)arena.shutdown();
        shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));
        return 1;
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
    check(ex_res.ok(), "create_executor_for_model");
    if (!ex_res.ok()) {
        (void)arena.shutdown();
        shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));
        return 1;
    }
    auto ex = ex_res.release();

    test_a1_multistep_gdn_qsa_rollback_oracle(
        arena, ex, seq_pool, gdn_pool, kv_pool, tc, kPageTokens, kMaxTokens, stream);
    test_a2_prefix_l3_crc_corruption_and_mtp_boundary(
        arena, ex, seq_pool, gdn_pool, kv_pool, kPageTokens, kMaxTokens, stream);
    test_a3_hip_graph_replay_varying_len_conc_reset_accounting(
        ex, seq_pool, gdn_pool, kv_pool, kMaxTokens, stream);

    check(rt::executor_shutdown(ex).ok(), "executor_shutdown");
    check(arena.shutdown().ok(), "arena_shutdown");
    check(hipStreamDestroy(stream) == hipSuccess, "destroy stream");

    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("test_pillar_a_state_rollback_gpu: passed=%d failed=%d elapsed=%.2fs\n",
                g_pass, g_fail, elapsed);
    return g_fail == 0 ? 0 : 1;
}
