#include "fixture.h"

namespace qwen4_megakernel_test {

void run_batch_decode_parity_suite(
    const char* tag,
    uint32_t m_rows,
    shelf::kernel::KVCacheDType kv_dtype,
    shelf::kernel::RotG4KVCacheFormat rot_fmt,
    hipStream_t stream) {
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kMaxSeq = 128u;
    constexpr uint32_t kPageTokens = 16u;
    const uint32_t kPagesPerSeq = kMaxSeq / kPageTokens;
    const uint32_t kTotalPages = std::max(8u, m_rows) * kPagesPerSeq;
    const auto cfg = make_qwen4_35b_synthetic_config(kVocab);

    const uint64_t arena_mib = m_rows > 16u ? 6144ull : 4096ull;
    auto arena_res = create_test_arena(0, arena_mib * 1024ull * 1024ull);
    check(arena_res.ok(), "batch decode arena create");
    if (!arena_res.ok()) return;
    shelf::gpu::GpuArena arena = arena_res.release();

    q4::Qwen4ExpRankWeights weights;
    std::mt19937 rng(20261206u + m_rows);
    build_synthetic_weights(arena, cfg, kv_dtype == shelf::kernel::KVCacheDType::ROTG4 ? 3u : 4u,
                            false, weights, rng);

    shelf::qwen4::Qwen4LowerOptions lopts;
    lopts.max_context_tokens = kMaxSeq;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, weights, lopts);
    check(lowered.ok(), "batch decode lower");
    if (!lowered.ok()) return;

    const auto gdn_layout = shelf::qwen35::make_qwen35_gdn_state_layout(cfg);

    auto run_once = [&](bool enable_mega, std::vector<float>& out_logits, uint64_t& out_launches) {
        setenv("SHELF_QWEN4_35B_MEGAKERNEL", enable_mega ? "1" : "0", 1);
        setenv("SHELF_QWEN4_35B_BATCH_MEGAKERNEL", enable_mega ? "1" : "0", 1);
        setenv("SHELF_QWEN4_35B_VERIFY_MEGAKERNEL", enable_mega ? "1" : "0", 1);
        setenv("SHELF_QWEN35_PERF_STATS", "1", 1);

        auto run_arena_res = create_test_arena(
            0, (m_rows > 16u ? 5120ull : 2048ull) * 1024ull * 1024ull);
        check(run_arena_res.ok(), "batch decode run arena");
        if (!run_arena_res.ok()) return;
        shelf::gpu::GpuArena run_arena = run_arena_res.release();

        auto slots = st::SequenceSlotPool::create(run_arena, m_rows, kPagesPerSeq);
        auto gdn = st::GdnStatePool::create(run_arena, m_rows, gdn_layout);
        auto kv = st::PagedKVPool::create(run_arena, kTotalPages, kPageTokens, 10u, 2u, 256u, kv_dtype, rot_fmt);
        check(slots.ok() && gdn.ok() && kv.ok(), "batch decode pools");

        std::vector<st::PagedSequenceState> seqs;
        seqs.reserve(m_rows);
        for (uint32_t m = 0u; m < m_rows; ++m) {
            auto s_res = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
            check(s_res.ok(), "batch decode seq");
            seqs.push_back(s_res.release());
        }

        q35::ExecutorModelInput input;
        input.model.geometry.hidden_size = cfg.hidden_size;
        input.model.geometry.vocab_size = cfg.vocab_size;
        input.model.geometry.num_layers = static_cast<std::uint32_t>(cfg.num_hidden_layers);
        input.model.embed_tokens = &weights.embed_tokens;
        input.lowered = lowered.value();
        input.uses_qsa_state = true;
        input.qsa_layers = 10u;
        input.qsa_head_dim = 128u;
        input.qsa_max_blocks = (kMaxSeq + 3u) / 4u;
        input.qsa_compress_ratio = 4u;
        input.uses_ple_conv_state = true;
        input.ple_conv_layers = 1u;
        input.ple_conv_channels = 4u * 2048u;

        q35::ExecutorConfig ec;
        apply_qwen4_config(ec, cfg, weights);
        ec.max_batch_rows = std::max(24u, m_rows);
        ec.max_scheduled_requests = std::max(16u, m_rows);
        ec.max_scheduled_output_rows = std::max(16u, m_rows);
        ec.max_context_tokens = kMaxSeq;
        ec.external_hidden_input = true;
        ec.external_hidden_width = 2048u;

        auto ex_res = q35::create_executor(std::move(input), slots.value(), gdn.value(),
                                           kv.value(), run_arena, ec);
        if (!ex_res.ok()) {
            std::fprintf(stderr, "batch decode create_executor err (mega=%d m=%u): %s\n",
                         int(enable_mega), m_rows, ex_res.status().message().c_str());
            ++context.failed;
            return;
        }
        q35::Executor ex = ex_res.release();
        ex.external_input_preparer = [&](const rt::ScheduledBatch& b, std::vector<shelf::bf16_t>& ext) {
            ext.resize(static_cast<size_t>(b.num_tokens) * 2048u);
            for (uint32_t r = 0u; r < b.num_tokens; ++r) {
                const int32_t tok = b.token_ids[r];
                for (uint32_t c = 0u; c < 2048u; ++c) {
                    const float v = 0.01f * std::sin(0.013f * float((tok * 17 + c) % 251));
                    ext[static_cast<size_t>(r) * 2048u + c] = shelf::bf16_t{shelf::f32_to_bf16_rne(v)};
                }
            }
            return shelf::Status::make_ok();
        };

        std::vector<rt::ScheduledRequest> reqs;
        for (uint32_t m = 0u; m < m_rows; ++m) {
            const uint32_t plen = 6u + (m % 5u) * 4u;
            std::vector<int32_t> ptoks(plen);
            for (uint32_t i = 0u; i < plen; ++i) ptoks[i] = static_cast<int32_t>(11u + m * 31u + i * 7u);
            auto pr = q35::execute_batch(ex, make_batch(seqs[m], reqs, ptoks), stream);
            if (!pr.ok()) {
                std::fprintf(stderr, "batch decode prefill err (mega=%d m=%u req=%u plen=%u): %s\n",
                             int(enable_mega), m_rows, m, plen, pr.status().message().c_str());
            }
            check(pr.ok(), "batch decode prefill");
        }
        check(hipStreamSynchronize(stream) == hipSuccess, "batch decode prefill sync");

        for (uint32_t step = 0u; step < 3u; ++step) {
            shelf::execution::perf_stats_reset();
            std::vector<int32_t> toks(m_rows);
            std::vector<rt::ScheduledRequest> dreqs(m_rows);
            for (uint32_t m = 0u; m < m_rows; ++m) {
                toks[m] = static_cast<int32_t>(200u + step * 50u + m * 11u);
                dreqs[m].sequence = &seqs[m];
                dreqs[m].handle = seqs[m].request_handle();
                dreqs[m].execution_class = rt::ExecutionClass::DECODE;
                dreqs[m].token_begin = m;
                dreqs[m].num_tokens = 1u;
                dreqs[m].prefix_tokens = seqs[m].position;
                dreqs[m].compute_logits = true;
                dreqs[m].sample = false;
                dreqs[m].num_output_rows = 1u;
            }
            rt::ScheduledBatch batch;
            batch.token_ids = toks.data();
            batch.token_ids_location = rt::TokenIdsLocation::Host;
            batch.requests = dreqs;
            batch.num_tokens = m_rows;
            batch.num_requests = m_rows;
            batch.num_decode_requests = m_rows;
            auto res = q35::execute_batch(ex, batch, stream);
            if (!res.ok()) {
                std::fprintf(stderr, "batch decode exec err (mega=%d m=%u): %s\n",
                             int(enable_mega), m_rows, res.status().message().c_str());
            }
            check(res.ok(), "batch decode step");
            check(hipStreamSynchronize(stream) == hipSuccess, "batch decode sync");
            if (step == 0u) out_launches = shelf::execution::perf_stats_instance().physical_kernel_launches;
            if (step == 2u) {
                const auto& lg = res.value().logits;
                out_logits.resize(static_cast<size_t>(m_rows) * kVocab);
                check(hipMemcpy(out_logits.data(), lg.data(),
                                out_logits.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                      "batch decode copy f32 logits");
            }
        }

        for (uint32_t m = 0u; m < m_rows; ++m)
            (void)st::release_paged_sequence_state(seqs[m], stream);
        (void)q35::executor_shutdown(ex);
        unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
        unsetenv("SHELF_QWEN4_35B_BATCH_MEGAKERNEL");
        unsetenv("SHELF_QWEN4_35B_VERIFY_MEGAKERNEL");
        unsetenv("SHELF_QWEN35_PERF_STATS");
    };

    std::vector<float> ref_logits, mega_logits;
    uint64_t ref_launches = 0u, mega_launches = 0u;
    run_once(false, ref_logits, ref_launches);
    run_once(true, mega_logits, mega_launches);
    std::printf("[%s M=%u] launches std=%llu mega=%llu\n", tag, m_rows,
                static_cast<unsigned long long>(ref_launches),
                static_cast<unsigned long long>(mega_launches));
    check(ref_launches > 500u, "batch decode ref launches > 500");
    check(mega_launches > 0u && mega_launches <= 8u, "batch decode mega launches <= 8");

    if (mega_logits.size() != ref_logits.size()) {
        std::fprintf(stderr, "batch decode logits size mismatch (%zu vs %zu)\n",
                     mega_logits.size(), ref_logits.size());
        ++context.failed;
        return;
    }

    double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
    for (size_t i = 0u; i < ref_logits.size(); ++i) {
        const double a = ref_logits[i], b = mega_logits[i];
        max_abs = std::max(max_abs, std::abs(a - b));
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    const double cos_sim = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 1.0;
    std::printf("[%s M=%u logits] cos=%.7f max_abs=%.6f\n", tag, m_rows, cos_sim, max_abs);
    check(cos_sim >= 0.9999 && max_abs <= 0.15, "batch decode logit parity");
}

void run_multi_verify_parity_suite(
    const char* tag,
    uint32_t num_reqs,
    uint32_t m_rows,
    shelf::kernel::KVCacheDType kv_dtype,
    shelf::kernel::RotG4KVCacheFormat rot_fmt,
    hipStream_t stream,
    const std::vector<uint32_t>& tap_layers,
    bool hybrid_hc, uint32_t bits) {
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kMaxSeq = 128u;
    constexpr uint32_t kPageTokens = 16u;
    const uint32_t kPagesPerSeq = kMaxSeq / kPageTokens;
    const uint32_t kTotalPages = std::max(8u, num_reqs) * kPagesPerSeq;
    const auto cfg = make_qwen4_35b_synthetic_config(kVocab);

    const uint64_t arena_mib = m_rows > 16u ? 6144ull : 4096ull;
    auto arena_res = create_test_arena(0, arena_mib * 1024ull * 1024ull);
    check(arena_res.ok(), "multi verify arena create");
    if (!arena_res.ok()) return;
    shelf::gpu::GpuArena arena = arena_res.release();

    q4::Qwen4ExpRankWeights weights;
    std::mt19937 rng(20261206u + m_rows * 17u + num_reqs + (hybrid_hc ? 97u : 0u));
    build_synthetic_weights(arena, cfg, bits, false, weights, rng);
    if (hybrid_hc) {
        apply_hybrid_hc_bf16_int8_w32_weights(arena, cfg, weights, rng, 0.0005f);
    }

    shelf::qwen4::Qwen4LowerOptions lopts;
    lopts.max_context_tokens = kMaxSeq;
    lopts.hidden_taps = tap_layers;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, weights, lopts);
    check(lowered.ok(), "multi verify lower");
    if (!lowered.ok()) return;

    const auto gdn_layout = shelf::qwen35::make_qwen35_gdn_state_layout(cfg);
    const size_t ple_elems = static_cast<size_t>(m_rows) * 9u * 8192u;
    const size_t qsa_partial_stride = static_cast<size_t>(m_rows) * 4u * 128u;
    const size_t qsa_count_stride = static_cast<size_t>(m_rows) * 2u;
    const uint32_t gdn_layers = 30u;
    const size_t compact_delta_stride = static_cast<size_t>(m_rows) * 32u * 128u;
    const size_t compact_k_stride = static_cast<size_t>(m_rows) * 32u * 128u;
    const size_t compact_a_stride = static_cast<size_t>(m_rows) * 32u;

    struct MultiVerifyRun {
        std::vector<float> logits;
        std::vector<std::vector<uint16_t>> tap_hidden;
        std::vector<uint16_t> ple_hist;
        std::vector<float> compact_delta;
        std::vector<float> compact_k;
        std::vector<float> compact_a;
        std::vector<uint32_t> qsa_counts;
        std::vector<uint16_t> qsa_partial;
        uint64_t launches = 0u;
    };

    auto run_once = [&](bool enable_mega) -> MultiVerifyRun {
        MultiVerifyRun out;
        auto slots = st::SequenceSlotPool::create(arena, num_reqs, kPagesPerSeq);
        auto gdn = st::GdnStatePool::create(arena, num_reqs, gdn_layout);
        auto kv = st::PagedKVPool::create(arena, kTotalPages, kPageTokens, 10u, 2u, 256u, kv_dtype, rot_fmt);
        check(slots.ok() && gdn.ok() && kv.ok(), "multi verify pools");
        if (!slots.ok() || !gdn.ok() || !kv.ok()) return out;

        std::vector<st::PagedSequenceState> seqs;
        seqs.reserve(num_reqs);
        for (uint32_t r = 0u; r < num_reqs; ++r) {
            auto s_res = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
            check(s_res.ok(), "multi verify seq");
            if (!s_res.ok()) return out;
            seqs.push_back(s_res.release());
        }

        q35::ExecutorModelInput input;
        input.model.geometry.hidden_size = cfg.hidden_size;
        input.model.geometry.vocab_size = cfg.vocab_size;
        input.model.geometry.num_layers = static_cast<std::uint32_t>(cfg.num_hidden_layers);
        input.model.embed_tokens = &weights.embed_tokens;
        input.lowered = lowered.value();
        input.uses_qsa_state = true;
        input.qsa_layers = 10u;
        input.qsa_head_dim = 128u;
        input.qsa_max_blocks = (kMaxSeq + 3u) / 4u;
        input.qsa_compress_ratio = 4u;
        input.uses_ple_conv_state = true;
        input.ple_conv_layers = 1u;
        input.ple_conv_channels = 4u * 2048u;

        q35::ExecutorConfig ec;
        apply_qwen4_config(ec, cfg, weights);
        ec.disable_head_screen = true;
        ec.max_batch_rows = std::max(64u, m_rows);
        ec.max_scheduled_requests = std::max(16u, num_reqs);
        ec.max_scheduled_output_rows = std::max(64u, m_rows);
        ec.max_context_tokens = kMaxSeq;
        ec.external_hidden_input = true;
        ec.external_hidden_width = 2048u;
        ec.target_hidden_tap_count = static_cast<uint32_t>(tap_layers.size());
        for (size_t t = 0u; t < tap_layers.size(); ++t) {
            ec.target_hidden_taps[t] = tap_layers[t];
        }

        auto ex_res = q35::create_executor(std::move(input), slots.value(), gdn.value(),
                                           kv.value(), arena, ec);
        check(ex_res.ok(), "multi verify create_executor");
        if (!ex_res.ok()) return out;
        q35::Executor ex = ex_res.release();
        ex.external_input_preparer = [&](const rt::ScheduledBatch& b, std::vector<shelf::bf16_t>& ext) {
            ext.resize(static_cast<size_t>(b.num_tokens) * 2048u);
            for (uint32_t r = 0u; r < b.num_tokens; ++r) {
                const int32_t tok = b.token_ids[r];
                for (uint32_t c = 0u; c < 2048u; ++c) {
                    const float v = 0.01f * std::sin(0.013f * float((tok * 17 + c) % 251));
                    ext[static_cast<size_t>(r) * 2048u + c] = shelf::bf16_t{shelf::f32_to_bf16_rne(v)};
                }
            }
            return shelf::Status::make_ok();
        };

        setenv("SHELF_QWEN4_35B_MEGAKERNEL", "0", 1);
        std::vector<rt::ScheduledRequest> pre_reqs;
        for (uint32_t r = 0u; r < num_reqs; ++r) {
            const uint32_t plen = 6u + (r % 5u) * 3u;
            std::vector<int32_t> ptoks(plen);
            for (uint32_t i = 0u; i < plen; ++i) ptoks[i] = static_cast<int32_t>(11u + r * 29u + i * 7u);
            check(q35::execute_batch(ex, make_batch(seqs[r], pre_reqs, ptoks), stream).ok(),
                  "multi verify prefill");
        }
        check(hipStreamSynchronize(stream) == hipSuccess, "multi verify prefill sync");

        const auto gdn_dev = gdn.value().device_view();
        auto ple_buf = upload_tensor<uint16_t>(
            arena, {ple_elems}, std::vector<uint16_t>(ple_elems, 0u)).release();
        auto gdn_hist_res = q35::create_gdn_spec_history(arena, gdn.value(), m_rows, false);
        check(gdn_hist_res.ok(), "multi verify gdn_spec_history");
        if (!gdn_hist_res.ok()) return out;
        auto gdn_hist = gdn_hist_res.release();
        auto compact_res = q35::create_gdn_compact_log(arena, gdn_dev, m_rows);
        check(compact_res.ok(), "multi verify gdn_compact_log");
        if (!compact_res.ok()) return out;
        auto compact_view = compact_res.release();
        compact_view.defer_state_store = 1u;
        auto qsa_p_buf = upload_tensor<uint16_t>(
            arena, {10u * qsa_partial_stride},
            std::vector<uint16_t>(10u * qsa_partial_stride, 0u)).release();
        auto qsa_c_buf = upload_tensor<uint32_t>(
            arena, {10u * qsa_count_stride},
            std::vector<uint32_t>(10u * qsa_count_stride, 0u)).release();

        q35::SpecVerifyStateView view;
        view.gdn_history = q35::gdn_spec_history_view(gdn_hist, m_rows);
        view.gdn_compact = compact_view;
        view.qsa_history.partial = qsa_p_buf.data<shelf::bf16_t>();
        view.qsa_history.counts = qsa_c_buf.data<uint32_t>();
        view.qsa_history.rows = m_rows;
        view.qsa_history.partial_state_stride = qsa_partial_stride;
        view.qsa_history.count_state_stride = qsa_count_stride;
        view.ple_history.store = ple_buf.data<shelf::bf16_t>();
        view.ple_history.rows = m_rows;
        view.ple_history.state_stride = ple_elems;
        q35::ExecuteBatchOptions opts = q35::make_verify_options(view, false);

        std::vector<int32_t> vtokens(m_rows);
        std::vector<rt::ScheduledRequest> vreqs(num_reqs);
        uint32_t begin = 0u;
        for (uint32_t r = 0u; r < num_reqs; ++r) {
            const uint32_t rows_per_req = m_rows / num_reqs + (r < m_rows % num_reqs ? 1u : 0u);
            for (uint32_t k = 0u; k < rows_per_req; ++k) {
                vtokens[begin + k] = static_cast<int32_t>(210u + r * 37u + k * 13u);
            }
            vreqs[r].sequence = &seqs[r];
            vreqs[r].handle = seqs[r].request_handle();
            vreqs[r].execution_class = rt::ExecutionClass::SPEC_VERIFY;
            vreqs[r].token_begin = begin;
            begin += rows_per_req;
            vreqs[r].num_tokens = rows_per_req;
            vreqs[r].prefix_tokens = seqs[r].position;
            vreqs[r].compute_logits = true;
            vreqs[r].sample = true;
            vreqs[r].sampling.temperature = 0.0f;
            vreqs[r].num_output_rows = rows_per_req;
        }
        rt::ScheduledBatch vbatch;
        vbatch.token_ids = vtokens.data();
        vbatch.token_ids_location = rt::TokenIdsLocation::Host;
        vbatch.requests = vreqs;
        vbatch.num_tokens = m_rows;
        vbatch.num_requests = num_reqs;
        vbatch.num_decode_requests = 0u;
        vbatch.num_verify_requests = num_reqs;
        vbatch.num_prefill_requests = 0u;
        vbatch.speculative_verify = true;

        setenv("SHELF_QWEN4_35B_MEGAKERNEL", enable_mega ? "1" : "0", 1);
        setenv("SHELF_QWEN4_35B_VERIFY_MEGAKERNEL", enable_mega ? "1" : "0", 1);
        setenv("SHELF_QWEN35_PERF_STATS", "1", 1);
        shelf::execution::perf_stats_reset();
        auto vr = q35::execute_batch(ex, vbatch, stream, opts);
        if (!vr.ok()) {
            std::fprintf(stderr, "multi verify err (mega=%d R=%u M=%u): %s\n",
                         int(enable_mega), num_reqs, m_rows, vr.status().message().c_str());
        }
        check(vr.ok(), "multi verify execute_batch");
        check(hipStreamSynchronize(stream) == hipSuccess, "multi verify sync");
        out.launches = shelf::execution::perf_stats_instance().physical_kernel_launches;

        if (vr.ok()) {
            out.logits.resize(static_cast<size_t>(m_rows) * kVocab);
            check(hipMemcpy(out.logits.data(), vr.value().logits.data(),
                            out.logits.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                  "copy multi verify logits");
            out.tap_hidden.resize(tap_layers.size());
            for (size_t t = 0u; t < tap_layers.size(); ++t) {
                out.tap_hidden[t].resize(static_cast<size_t>(m_rows) * 2048u);
                check(hipMemcpy(out.tap_hidden[t].data(),
                                ex.dflash_target_hidden[t].data<uint16_t>(),
                                out.tap_hidden[t].size() * sizeof(uint16_t),
                                hipMemcpyDeviceToHost) == hipSuccess,
                      "copy multi verify taps");
            }
        }
        out.ple_hist.resize(ple_elems);
        check(hipMemcpy(out.ple_hist.data(), ple_buf.data(), ple_elems * sizeof(uint16_t),
                        hipMemcpyDeviceToHost) == hipSuccess, "copy multi ple_hist");
        out.compact_delta.resize(gdn_layers * compact_delta_stride);
        check(hipMemcpy(out.compact_delta.data(), compact_view.delta,
                        out.compact_delta.size() * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess, "copy multi compact_delta");
        out.compact_k.resize(gdn_layers * compact_k_stride);
        check(hipMemcpy(out.compact_k.data(), compact_view.k,
                        out.compact_k.size() * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess, "copy multi compact_k");
        out.compact_a.resize(gdn_layers * compact_a_stride);
        check(hipMemcpy(out.compact_a.data(), compact_view.a,
                        out.compact_a.size() * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess, "copy multi compact_a");
        out.qsa_partial.resize(10u * qsa_partial_stride);
        check(hipMemcpy(out.qsa_partial.data(), qsa_p_buf.data(),
                        out.qsa_partial.size() * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess,
              "copy multi qsa_partial");
        out.qsa_counts.resize(10u * qsa_count_stride);
        check(hipMemcpy(out.qsa_counts.data(), qsa_c_buf.data(),
                        out.qsa_counts.size() * sizeof(uint32_t),
                        hipMemcpyDeviceToHost) == hipSuccess, "copy multi qsa_counts");

#ifdef SHELF_HIP_GRAPH
        if (enable_mega && num_reqs == 8u && m_rows == 24u) {
            auto has_verify_graph = [&] {
                return std::any_of(ex.batch_graph_cache.begin(), ex.batch_graph_cache.end(),
                                   [&](const auto& entry) {
                                       return entry.valid && entry.custom_program_active &&
                                           entry.verify_request_count == num_reqs && entry.token_count == m_rows;
                                   });
            };
            opts.use_verify_graph = true;
            for (bool adaptive : {true, true, false, false}) {
                opts.adaptive_dflash2_verify = adaptive;
                for (auto& req : vreqs) req.prefix_tokens = req.sequence->position;
                auto step = q35::execute_batch(ex, vbatch, stream, opts);
                check(step.ok() && hipStreamSynchronize(stream) == hipSuccess, "multi verify graph policy step");
                if (adaptive) check(!has_verify_graph(), "adaptive multi verify uses eager megakernel");
            }
            check(has_verify_graph(), "fixed multi verify captures megakernel graph");
        }
#endif
        check(q35::shutdown_gdn_spec_history(gdn_hist).ok(), "multi verify history shutdown");
        for (uint32_t r = 0u; r < num_reqs; ++r)
            check(st::release_paged_sequence_state(seqs[r], stream).ok(), "multi verify release sequence");
        check(q35::executor_shutdown(ex).ok(), "multi verify executor shutdown");
        unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
        unsetenv("SHELF_QWEN4_35B_VERIFY_MEGAKERNEL");
        unsetenv("SHELF_QWEN35_PERF_STATS");
        return out;
    };

    const auto weights_end = arena.used();
    auto ref_res = run_once(false);
    if (!context.check(arena.rewind(weights_end, stream).ok(), "multi verify release reference workspace")) return;
    auto mega_res = run_once(true);
    check(arena.shutdown().ok(), "multi verify arena shutdown");
    std::printf("[%s R=%u M=%u] launches std=%llu mega=%llu\n", tag, num_reqs, m_rows,
                static_cast<unsigned long long>(ref_res.launches),
                static_cast<unsigned long long>(mega_res.launches));
    check(ref_res.launches > 500u, "multi verify ref launches > 500");
    check(mega_res.launches > 0u && mega_res.launches <= 8u, "multi verify mega launches <= 8");

    auto check_vec = [&](const char* name, const auto& a, const auto& b, auto as_float,
                         double min_cos, double max_err) {
        if (a.empty() || a.size() != b.size()) { check(false, name); return; }
        double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
        for (size_t i = 0u; i < a.size(); ++i) {
            const double av = as_float(a[i]);
            const double bv = as_float(b[i]);
            if (!std::isfinite(av) || !std::isfinite(bv)) { check(false, name); return; }
            max_abs = std::max(max_abs, std::abs(av - bv));
            dot += av * bv;
            na += av * av;
            nb += bv * bv;
        }
        const double cos_sim = na > 0.0 && nb > 0.0 ? dot / std::sqrt(na * nb) : double(na == nb);
        std::printf("[%s R=%u M=%u %s] cos=%.7f max_abs=%.6f\n", tag, num_reqs, m_rows, name, cos_sim, max_abs);
        check(cos_sim >= min_cos && max_abs <= max_err, name);
    };
    auto f32 = [](float v) { return v; };
    auto bf16 = [](uint16_t v) { return __bfloat162float(__ushort_as_bfloat16(v)); };
    check_vec("logits", ref_res.logits, mega_res.logits, f32, 0.9999, 0.15);
    check_vec("compact_delta", ref_res.compact_delta, mega_res.compact_delta, f32, 0.9999, 0.05);
    check_vec("compact_k", ref_res.compact_k, mega_res.compact_k, f32, 0.9999, 0.05);
    check_vec("compact_a", ref_res.compact_a, mega_res.compact_a, f32, 0.9999, hybrid_hc ? 0.08 : 0.05);
    check_vec("ple_hist", ref_res.ple_hist, mega_res.ple_hist, bf16, 0.9999, 0.05);
    check(ref_res.qsa_counts == mega_res.qsa_counts, "multi verify qsa_counts match");
    if (ref_res.qsa_counts.size() != 10u * qsa_count_stride ||
        ref_res.qsa_partial.size() != 10u * qsa_partial_stride ||
        mega_res.qsa_partial.size() != ref_res.qsa_partial.size()) {
        check(false, "multi verify QSA history size");
        return;
    }
    for (size_t row = 0; row < 10u * m_rows; ++row) {
        const uint32_t count = ref_res.qsa_counts[row * 2u + 1u];
        if (count >= 4u) { check(false, "multi verify QSA partial count"); return; }
        const size_t end = (row + 1u) * 4u * 128u;
        const size_t unused = row * 4u * 128u + count * 128u;
        std::fill(ref_res.qsa_partial.begin() + unused, ref_res.qsa_partial.begin() + end, 0u);
        std::fill(mega_res.qsa_partial.begin() + unused, mega_res.qsa_partial.begin() + end, 0u);
    }
    check_vec("qsa_partial", ref_res.qsa_partial, mega_res.qsa_partial, bf16, 0.9998, 0.05);
    if (ref_res.tap_hidden.size() != tap_layers.size() || mega_res.tap_hidden.size() != tap_layers.size()) {
        check(false, "multi verify tap count");
        return;
    }
    for (size_t t = 0u; t < tap_layers.size(); ++t) {
        char tap_name[64];
        std::snprintf(tap_name, sizeof(tap_name), "tap_%u", tap_layers[t]);
        check_vec(tap_name, ref_res.tap_hidden[t], mega_res.tap_hidden[t], bf16, 0.9998, 0.10);
    }
}

}
