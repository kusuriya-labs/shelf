#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/memory/types.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/models/qwen35/model/qwen35_config.h>
#include <shelf/models/common/emitter.h>
#include <shelf/runtime/graph/lowered_primitives.h>
#include <shelf/models/qwen35/model/gdn_state_layout.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/spec/gdn_spec_history.h>
#include <shelf/quantization/quantization_types.h>
#include <shelf/runtime/graph/primitive_graph.h>
#include <shelf/runtime/graph/primitive_node.h>
#include <shelf/inference/scheduling/sampling_params.h>
#include <shelf/inference/scheduling/scheduled_batch.h>
#include <shelf/inference/scheduling/schedule_plan.h>
#include <shelf/inference/scheduling/kv_capacity_manager.h>
#include <shelf/inference/scheduling/kv_banker.h>
#include <shelf/weights/matrix_weight.h>

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace gpu = shelf::gpu;
namespace q35 = shelf::runtime;
namespace qh = shelf::qwen35;
namespace rt = shelf::runtime;
namespace st = shelf::state;

namespace {

int g_failed = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        ++g_failed;
        std::printf("FAIL: %s\n", msg);
    }
}

rt::WeightSlot make_bf16_weight_slot(gpu::GpuArena& arena, uint32_t rows, uint32_t cols,
                                     float fill_val) {
    const size_t elems = static_cast<size_t>(rows) * cols;
    const size_t bytes = elems * sizeof(shelf::bf16_t);
    auto view = arena.allocate_aligned(bytes, 256u);
    check(view.ok(), "allocate weight tensor");
    std::vector<uint16_t> host(elems, shelf::f32_to_bf16_rne(fill_val));
    check(hipMemcpy(view.value().data(), host.data(), bytes, hipMemcpyHostToDevice) == hipSuccess,
          "upload weight tensor");
    rt::WeightSlot slot{};
    slot.rows = rows;
    slot.cols = cols;
    slot.k_padded = cols;
    slot.format = shelf::quantization::WeightFormat::Bf16;
    slot.compute = shelf::quantization::ComputePolicy::Bf16AccumF32;
    slot.payload.bf16.data = view.value().data();
    slot.payload.bf16.bytes = bytes;
    return slot;
}

shelf::weights::MatrixWeight make_matrix_desc(uint32_t rows, uint32_t cols) {
    shelf::weights::MatrixWeight w{};
    w.rows = rows;
    w.cols = cols;
    w.k_padded = cols;
    w.encoding = shelf::weights::MatrixEncoding::Bf16;
    return w;
}

rt::ScheduledBatch make_decode_batch(
    const std::vector<st::PagedSequenceState*>& seqs,
    const std::vector<int32_t>& tokens,
    std::vector<rt::ScheduledRequest>& requests,
    bool compute_logits = true) {
    requests.resize(seqs.size());
    for (size_t i = 0; i < seqs.size(); ++i) {
        auto& req = requests[i];
        req = rt::ScheduledRequest{};
        req.sequence = seqs[i];
        req.handle = seqs[i]->request_handle();
        req.execution_class = rt::ExecutionClass::DECODE;
        req.token_begin = static_cast<uint32_t>(i);
        req.num_tokens = 1u;
        req.prefix_tokens = seqs[i]->position;
        req.compute_logits = compute_logits;
        req.sample = compute_logits;
        req.num_output_rows = 1u;
    }
    rt::ScheduledBatch batch{};
    batch.token_ids = tokens.data();
    batch.token_ids_location = rt::TokenIdsLocation::Host;
    batch.requests = requests;
    batch.num_tokens = static_cast<uint32_t>(tokens.size());
    batch.num_requests = static_cast<uint32_t>(seqs.size());
    batch.num_decode_requests = static_cast<uint32_t>(seqs.size());
    return batch;
}

}  // namespace

int main() {
    if (hipSetDevice(0) != hipSuccess) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) {
        std::printf("FAIL: hipStreamCreate\n");
        return 1;
    }

    constexpr uint32_t kHidden = 256u;
    constexpr uint32_t kVocab = 128u;
    constexpr uint32_t kMaxSeqLen = 512u;
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kPages = kMaxSeqLen / kPageTokens * 4u;

    shelf::qwen35::Qwen35TextConfig cfg{};
    cfg.declared_model_type = "qwen4_moe";
    cfg.hidden_size = kHidden;
    cfg.vocab_size = kVocab;
    cfg.num_hidden_layers = 1u;
    cfg.num_attention_heads = 2u;
    cfg.num_key_value_heads = 2u;
    cfg.attention_head_dim = 128u;
    cfg.partial_rotary_factor = 0.25f;
    cfg.layer_types = {1};
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 1000000.0f;
    cfg.linear_num_key_heads = 2u;
    cfg.linear_num_value_heads = 2u;
    cfg.linear_key_head_dim = 64u;
    cfg.linear_value_head_dim = 64u;
    cfg.linear_conv_kernel_dim = 4u;

    auto arena_res = gpu::GpuArena::create(0, 512ull * 1024ull * 1024ull);
    check(arena_res.ok(), "create arena");
    if (!arena_res.ok()) {
        (void)hipStreamDestroy(stream);
        return 1;
    }
    gpu::GpuArena arena = arena_res.release();

    const auto gdn_layout = shelf::qwen35::make_qwen35_gdn_state_layout(cfg);
    auto slots = st::SequenceSlotPool::create(arena, 6u, kPages);
    auto gdn = st::GdnStatePool::create(arena, 6u, gdn_layout);
    auto kv = st::PagedKVPool::create(arena, kPages, kPageTokens, 1u, 2u, 128u,
                                      shelf::kernel::KVCacheDType::BF16, {});
    check(slots.ok() && gdn.ok() && kv.ok(), "create pools");

    rt::PrimitiveGraph graph;
    const rt::ValueId tokens_id = graph.alloc_value(0u, rt::ValueDType::I32);
    const rt::ValueId ple_id = graph.alloc_value(kHidden, rt::ValueDType::BF16);
    graph.external_inputs = {tokens_id, ple_id};

    const uint32_t w_embed_idx = graph.register_weight(rt::MatrixwiseShapeKey{kVocab, kHidden});
    const uint32_t w_lm_idx = graph.register_weight(rt::MatrixwiseShapeKey{kVocab, kHidden});
    const rt::ValueId emb_id = graph.alloc_value(kHidden, rt::ValueDType::BF16);
    {
        rt::EmbeddingLookupNode en{};
        en.vocab_size = kVocab;
        en.hidden_size = kHidden;
        en.weight_shape = rt::MatrixwiseShapeKey{kVocab, kHidden};
        en.weight_index = w_embed_idx;
        shelf::models::Emitter em{graph};
        em.emit(rt::PrimitiveNode{en}, {tokens_id}, {emb_id});
    }
    const rt::ValueId sum_id = graph.alloc_value(kHidden, rt::ValueDType::BF16);
    {
        rt::ResidualAddNode rn{};
        rn.shape = rt::RowwiseShapeKey{kHidden};
        shelf::models::Emitter em{graph};
        em.emit(rt::PrimitiveNode{rn}, {emb_id, ple_id}, {sum_id});
    }
    {
        shelf::models::Emitter em{graph};
        const rt::ValueId out_hidden = em.value(
            kHidden, rt::ValueDType::BF16, rt::ValueRowDomain::OUTPUT_ROWS);
        em.emit(rt::PrimitiveNode{rt::OutputGatherNode{kHidden}}, {sum_id}, {out_hidden});
        const rt::ValueId logits_id = em.value(
            kVocab, rt::ValueDType::F32, rt::ValueRowDomain::OUTPUT_ROWS);
        rt::LinearNode ln{};
        ln.shape = rt::MatrixwiseShapeKey{kVocab, kHidden};
        ln.weight_index = w_lm_idx;
        ln.out_dtype = rt::ValueDType::F32;
        em.emit(rt::PrimitiveNode{ln}, {out_hidden}, {logits_id});
        const rt::ValueId samp_id = em.value(
            1u, rt::ValueDType::I32, rt::ValueRowDomain::OUTPUT_ROWS);
        rt::SamplingNode sn{};
        sn.vocab_size = kVocab;
        em.emit(rt::PrimitiveNode{sn}, {logits_id}, {samp_id});
        graph.external_outputs = {out_hidden, logits_id, samp_id, sum_id};
    }
    check(rt::validate_primitive_graph(graph).ok(), "validate minimal PLE graph");

    const auto embed_desc = make_matrix_desc(kVocab, kHidden);
    q35::ExecutorModelInput input{};
    input.model.geometry.hidden_size = cfg.hidden_size;
    input.model.geometry.vocab_size = cfg.vocab_size;
    input.model.geometry.num_layers = static_cast<std::uint32_t>(cfg.num_hidden_layers);
    input.model.embed_tokens = &embed_desc;
    input.lowered.graph = std::move(graph);
    input.lowered.weights.push_back(make_bf16_weight_slot(arena, kVocab, kHidden, 0.25f));
    input.lowered.weights.push_back(make_bf16_weight_slot(arena, kVocab, kHidden, 0.05f));

    q35::ExecutorConfig ec{};
    ec.max_batch_rows = 80u;
    ec.max_scheduled_requests = 4u;
    ec.max_scheduled_output_rows = 80u;
    ec.max_context_tokens = kMaxSeqLen;
    ec.external_hidden_input = true;
    ec.external_hidden_width = kHidden;
    ec.rope.rotary_dim = static_cast<std::uint32_t>(
        static_cast<double>(cfg.attention_head_dim) * cfg.partial_rotary_factor);
    ec.rope.legacy_theta = cfg.rope_theta;
    ec.kv.head_dim = static_cast<std::uint32_t>(cfg.attention_head_dim);
    ec.kv.kv_heads = static_cast<std::uint32_t>(cfg.num_key_value_heads);
    ec.kv.num_attention_layers =
        static_cast<std::uint32_t>(shelf::qwen35::count_layer_topology(cfg).attention_layers);

    auto ex_res = q35::create_executor(std::move(input), slots.value(), gdn.value(),
                                       kv.value(), arena, ec);
    if (!ex_res.ok()) {
        std::printf("FAIL create_executor: %s\n", ex_res.status().message().c_str());
        (void)hipStreamDestroy(stream);
        return 1;
    }
    q35::Executor ex = ex_res.release();

    float ple_fill = 0.5f;
    ex.external_input_preparer = [&](const rt::ScheduledBatch& b, std::vector<shelf::bf16_t>& out) {
        out.assign(static_cast<size_t>(b.num_tokens) * kHidden,
                   shelf::bf16_t{shelf::f32_to_bf16_rne(ple_fill)});
        return shelf::Status::make_ok();
    };

    auto s0_res = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeqLen, stream);
    auto s1_res = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeqLen, stream);
    check(s0_res.ok() && s1_res.ok(), "create 2 sequences");
    auto seq0 = s0_res.release();
    auto seq1 = s1_res.release();

    unsetenv("SHELF_DISABLE_HIP_GRAPH");
    setenv("SHELF_QWEN35_PERF_STATS", "1", 1);

    std::vector<rt::ScheduledRequest> requests;
    const std::vector<int32_t> tok2{3, 7};
    check(q35::execute_batch(ex, make_decode_batch({&seq0, &seq1}, tok2, requests), stream).ok(),
          "R=N=2 warmup step");
    check(q35::execute_batch(ex, make_decode_batch({&seq0, &seq1}, tok2, requests), stream).ok(),
          "R=N=2 capture step");

    shelf::gpu::Tensor ple_a = ex.input_hidden;
    const size_t ple_bytes = ple_a.allocation_bytes();
    check(ple_a.data<void>() != nullptr && ple_bytes > 0u, "ple_A valid");

#ifdef SHELF_HIP_GRAPH
    int cap_idx = -1;
    for (int i = 0; i < static_cast<int>(ex.batch_graph_cache.size()); ++i) {
        const auto& s = ex.batch_graph_cache[i];
        if (s.valid && s.request_count == 2u && s.token_count == 2u) {
            cap_idx = i;
            break;
        }
    }
    check(cap_idx >= 0, "R=N=2 Decode captured in batch_graph_cache");
    if (cap_idx >= 0) {
        check(ex.batch_graph_cache[cap_idx].input_hidden_ptr == ple_a.data<void>() &&
              ex.batch_graph_cache[cap_idx].input_hidden_bytes == ple_bytes &&
              ex.batch_graph_cache[cap_idx].external_input_ptrs[1] == ple_a.data<void>(),
              "captured batch slot tracks ple_A address and bytes");
    }

    shelf::execution::perf_stats_reset();
    check(q35::execute_batch(ex, make_decode_batch({&seq0, &seq1}, tok2, requests), stream).ok(),
          "R=N=2 replay step on ple_A");
    check(shelf::execution::perf_stats_instance().physical_kernel_launches == 0u,
          "R=N=2 replayed from batch_graph_cache (0 launches)");
#endif

    auto ple_b_view = arena.allocate_aligned(ple_bytes, 256u);
    check(ple_b_view.ok(), "allocate same-size ple_B buffer");
    if (ple_b_view.ok()) {
        auto ple_b_res = gpu::Tensor::create<shelf::bf16_t>(
            ple_b_view.value(), {static_cast<size_t>(ple_a.dim(0)), static_cast<size_t>(kHidden)},
            {static_cast<size_t>(kHidden), 1u});
        check(ple_b_res.ok(), "create ple_B tensor");
        if (ple_b_res.ok()) {
            gpu::Tensor ple_b = ple_b_res.value();
            check(ple_b.data<void>() != ple_a.data<void>() &&
                  ple_b.allocation_bytes() == ple_bytes,
                  "ple_B has distinct address and identical capacity");

            check(hipMemsetAsync(ple_a.data<void>(), 0, ple_bytes, stream) == hipSuccess,
                  "zero ple_A");
            check(hipMemsetAsync(ple_b.data<void>(), 0, ple_bytes, stream) == hipSuccess,
                  "zero ple_B");
            check(hipStreamSynchronize(stream) == hipSuccess, "sync before swap");

            ex.input_hidden = ple_b;
            ple_fill = 1.5f;

            auto r_swap = q35::execute_batch(
                ex, make_decode_batch({&seq0, &seq1}, tok2, requests), stream);
            check(r_swap.ok(), "R=N=2 after swapping ex.input_hidden to ple_B");
            check(hipStreamSynchronize(stream) == hipSuccess, "sync after swap");

            if (r_swap.ok()) {
                std::vector<uint16_t> out_h(2u * kHidden, 0u);
                check(hipMemcpy(out_h.data(), r_swap.value().final_hidden.data(),
                                out_h.size() * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess,
                      "read back final_hidden after swap");
                const float expected = 0.25f + 1.5f;
                const float actual = __bfloat162float(__ushort_as_bfloat16(out_h[0]));
                if (std::abs(actual - expected) >= 1e-2f) {
                    std::printf("  diag: final_hidden[0]=%.6f (raw=0x%04x) expected=%.6f\n",
                                actual, static_cast<unsigned>(out_h[0]), expected);
                }
                check(std::abs(actual - expected) < 1e-2f,
                      "final_hidden reflects new ple_B values");
            } else {
                std::printf("  diag: r_swap err=%s\n", r_swap.status().message().c_str());
            }

            std::vector<uint16_t> host_a(ple_bytes / sizeof(uint16_t), 0xffffu);
            std::vector<uint16_t> host_b(ple_bytes / sizeof(uint16_t), 0u);
            check(hipMemcpy(host_a.data(), ple_a.data<void>(), ple_bytes, hipMemcpyDeviceToHost) == hipSuccess,
                  "readback ple_A after swap");
            check(hipMemcpy(host_b.data(), ple_b.data<void>(), ple_bytes, hipMemcpyDeviceToHost) == hipSuccess,
                  "readback ple_B after swap");
            const bool a_all_zero = std::all_of(host_a.begin(), host_a.end(),
                                                [](uint16_t v) { return v == 0u; });
            const uint16_t want_b = shelf::f32_to_bf16_rne(1.5f);
            bool b_updated = true;
            for (size_t i = 0; i < 2u * kHidden; ++i) {
                if (host_b[i] != want_b) { b_updated = false; break; }
            }
            check(a_all_zero, "old PLE buffer A remains untouched after swap");
            check(b_updated, "new PLE buffer B is updated after swap");

            shelf::execution::perf_stats_reset();
            check(q35::execute_batch(ex, make_decode_batch({&seq0, &seq1}, tok2, requests), stream).ok(),
                  "R=N=2 replay step on ple_B");
            check(hipStreamSynchronize(stream) == hipSuccess, "sync after ple_B replay");
#ifdef SHELF_HIP_GRAPH
            check(shelf::execution::perf_stats_instance().physical_kernel_launches == 0u,
                  "re-captured graph for ple_B replays cleanly");
#endif
            check(hipMemcpy(host_a.data(), ple_a.data<void>(), ple_bytes, hipMemcpyDeviceToHost) == hipSuccess,
                  "readback ple_A after ple_B replay");
            check(std::all_of(host_a.begin(), host_a.end(), [](uint16_t v) { return v == 0u; }),
                  "old PLE buffer A remains untouched even after ple_B graph replay");
            ex.input_hidden = ple_a;
        }
    }

#ifdef SHELF_HIP_GRAPH
    // Rev1 #3 regression: SPEC_VERIFY N<=64 (R=1, N=16) captures, while N>=65
    // (both R=1, N=65 Verify and R=3, 22+22+21) with use_verify_graph=true (non-DFlash) must NOT capture a graph.
    for (auto& s : ex.graph_cache) {
        if (s.valid) { (void)hipGraphExecDestroy(s.exec); s = q35::GraphCacheSlot{}; }
    }
    for (auto& s : ex.batch_graph_cache) {
        if (s.valid) { (void)hipGraphExecDestroy(s.exec); s = q35::GraphCacheSlot{}; }
    }
    {
        auto sv0_res = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeqLen, stream);
        auto sv1_res = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeqLen, stream);
        auto sv2_res = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeqLen, stream);
        check(sv0_res.ok() && sv1_res.ok() && sv2_res.ok(), "create verify seqs");
        auto hist_res = rt::create_gdn_spec_history(arena, gdn.value(), 65u, true);
        check(hist_res.ok(), "create verify gdn_spec_history");
        if (sv0_res.ok() && sv1_res.ok() && sv2_res.ok() && hist_res.ok()) {
            auto seqv0 = sv0_res.release();
            auto seqv1 = sv1_res.release();
            auto seqv2 = sv2_res.release();
            auto gdn_hist = hist_res.release();
            q35::ExecuteBatchOptions vopts{};
            vopts.use_verify_graph = true;

            std::vector<int32_t> tok16(16u, 11);
            vopts.gdn_spec_history = rt::gdn_spec_history_view(gdn_hist, 16u);
            for (int pass = 0; pass < 2; ++pass) {
                std::vector<rt::ScheduledRequest> vreqs(1u);
                vreqs[0].sequence = &seqv0;
                vreqs[0].handle = seqv0.request_handle();
                vreqs[0].execution_class = rt::ExecutionClass::SPEC_VERIFY;
                vreqs[0].token_begin = 0u;
                vreqs[0].num_tokens = 16u;
                vreqs[0].prefix_tokens = seqv0.position;
                vreqs[0].compute_logits = true;
                vreqs[0].sample = true;
                vreqs[0].num_output_rows = 16u;
                rt::ScheduledBatch vbatch{};
                vbatch.token_ids = tok16.data();
                vbatch.requests = vreqs;
                vbatch.num_tokens = 16u;
                vbatch.num_requests = 1u;
                vbatch.num_verify_requests = 1u;
                vbatch.speculative_verify = true;
                check(q35::execute_batch(ex, vbatch, stream, vopts).ok(),
                      "R=1 N=16 verify executes cleanly");
            }
            bool r1_n16_captured = false;
            for (const auto& s : ex.batch_graph_cache) {
                if (s.valid && s.request_count == 1u && s.token_count == 16u) {
                    r1_n16_captured = true;
                }
            }
            check(r1_n16_captured, "R=1 N=16 use_verify_graph=true captures cleanly");

            std::vector<int32_t> tok65(65u, 11);
            vopts.gdn_spec_history = rt::gdn_spec_history_view(gdn_hist, 65u);
            // R=1, N=65 Verify (validate_scheduled_batch caps ExecutionClass::SPEC_VERIFY at 32 per request,
            // so pass PREFILL with batch.speculative_verify=true to exercise exec_role==Verify with R=1, N=65).
            for (int pass = 0; pass < 2; ++pass) {
                std::vector<rt::ScheduledRequest> vreqs(1u);
                vreqs[0].sequence = &seqv0;
                vreqs[0].handle = seqv0.request_handle();
                vreqs[0].execution_class = rt::ExecutionClass::PREFILL;
                vreqs[0].token_begin = 0u;
                vreqs[0].num_tokens = 65u;
                vreqs[0].prefix_tokens = seqv0.position;
                vreqs[0].compute_logits = true;
                vreqs[0].sample = true;
                vreqs[0].num_output_rows = 65u;
                rt::ScheduledBatch vbatch{};
                vbatch.token_ids = tok65.data();
                vbatch.requests = vreqs;
                vbatch.num_tokens = 65u;
                vbatch.num_requests = 1u;
                vbatch.num_prefill_requests = 1u;
                vbatch.speculative_verify = true;
                auto r1_65 = q35::execute_batch(ex, vbatch, stream, vopts);
                if (!r1_65.ok()) {
                    std::printf("  diag: R=1 N=65 err=%s\n", r1_65.status().message().c_str());
                }
                check(r1_65.ok(), "R=1 N=65 verify executes cleanly");
            }
            bool r1_n65_captured = false;
            for (const auto& s : ex.graph_cache) if (s.valid && s.token_count == 65u) r1_n65_captured = true;
            for (const auto& s : ex.batch_graph_cache) if (s.valid && s.token_count == 65u) r1_n65_captured = true;
            check(!r1_n65_captured, "R=1 N=65 use_verify_graph=true (non-DFlash) does not capture graph");

            for (int pass = 0; pass < 3; ++pass) {
                std::vector<rt::ScheduledRequest> vreqs(3u);
                st::PagedSequenceState* pseqs[3] = {&seqv0, &seqv1, &seqv2};
                const uint32_t counts[3] = {22u, 22u, 21u};
                uint32_t off = 0u;
                for (uint32_t i = 0u; i < 3u; ++i) {
                    vreqs[i].sequence = pseqs[i];
                    vreqs[i].handle = pseqs[i]->request_handle();
                    vreqs[i].execution_class = rt::ExecutionClass::SPEC_VERIFY;
                    vreqs[i].token_begin = off;
                    vreqs[i].num_tokens = counts[i];
                    vreqs[i].prefix_tokens = pseqs[i]->position;
                    vreqs[i].compute_logits = true;
                    vreqs[i].sample = true;
                    vreqs[i].num_output_rows = counts[i];
                    off += counts[i];
                }
                rt::ScheduledBatch vbatch{};
                vbatch.token_ids = tok65.data();
                vbatch.requests = vreqs;
                vbatch.num_tokens = 65u;
                vbatch.num_requests = 3u;
                vbatch.num_verify_requests = 3u;
                vbatch.speculative_verify = true;
                auto r65 = q35::execute_batch(ex, vbatch, stream, vopts);
                if (!r65.ok()) {
                    std::printf("  diag: N=65 err=%s\n", r65.status().message().c_str());
                }
                check(r65.ok(), "R=3 N=65 verify executes cleanly");
            }
            bool n65_captured = false;
            for (const auto& s : ex.graph_cache) if (s.valid && s.token_count == 65u) n65_captured = true;
            for (const auto& s : ex.batch_graph_cache) if (s.valid && s.token_count == 65u) n65_captured = true;
            check(!n65_captured, "N=65 use_verify_graph=true (non-DFlash) does not capture graph");
            (void)st::release_paged_sequence_state(seqv0, stream);
            (void)st::release_paged_sequence_state(seqv1, stream);
            (void)st::release_paged_sequence_state(seqv2, stream);
        }
    }
#endif

    unsetenv("SHELF_QWEN35_PERF_STATS");
    (void)st::release_paged_sequence_state(seq0, stream);
    (void)st::release_paged_sequence_state(seq1, stream);
    check(q35::executor_shutdown(ex).ok(), "executor shutdown");
    (void)hipStreamDestroy(stream);

    if (g_failed == 0) {
        std::printf("PASS (failures=0)\n");
        return 0;
    }
    std::printf("FAIL (failures=%d)\n", g_failed);
    return 1;
}
