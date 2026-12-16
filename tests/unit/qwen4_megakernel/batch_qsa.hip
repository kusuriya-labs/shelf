#include "fixture.h"

namespace qwen4_megakernel_test {

void test_batch_qsa_sparse_over_512_blocks_parity(
    const char* tag,
    uint32_t num_seqs,
    uint32_t verify_seqs,
    shelf::kernel::KVCacheDType kv_dtype,
    shelf::kernel::RotG4KVCacheFormat rot_fmt,
    hipStream_t stream,
    bool test_boundaries) {
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kMaxSeq = 2304u;
    constexpr uint32_t kPageTokens = 16u;
    const uint32_t kPagesPerSeq = (kMaxSeq + kPageTokens - 1u) / kPageTokens;
    const uint32_t kTotalPages = num_seqs * kPagesPerSeq;
    const uint32_t kVerifyLen = 3u;
    const uint32_t kVerifyRows = verify_seqs * kVerifyLen;
    const auto cfg = make_qwen4_35b_synthetic_config(kVocab);

    auto arena_res = create_test_arena(0, 4096ull * 1024ull * 1024ull);
    check(arena_res.ok(), "batch qsa sparse arena create");
    if (!arena_res.ok()) return;
    shelf::gpu::GpuArena arena = arena_res.release();

    q4::Qwen4ExpRankWeights weights;
    std::mt19937 rng(20261207u + num_seqs + static_cast<uint32_t>(kv_dtype));
    build_synthetic_weights(arena, cfg, 4u, false, weights, rng);

    shelf::qwen4::Qwen4LowerOptions lopts;
    lopts.max_context_tokens = kMaxSeq;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, weights, lopts);
    check(lowered.ok(), "batch qsa sparse lower");
    if (!lowered.ok()) return;

    const auto gdn_layout = shelf::qwen35::make_qwen35_gdn_state_layout(cfg);

    auto run_once = [&](bool enable_mega, std::vector<float>& ar_logits,
                        std::vector<float>& verify_logits, uint64_t& ar_launches,
                        uint64_t& verify_launches) {
        setenv("SHELF_QWEN4_35B_MEGAKERNEL", enable_mega ? "1" : "0", 1);
        setenv("SHELF_QWEN4_35B_BATCH_MEGAKERNEL", enable_mega ? "1" : "0", 1);
        setenv("SHELF_QWEN4_35B_VERIFY_MEGAKERNEL", enable_mega ? "1" : "0", 1);
        setenv("SHELF_QWEN35_PERF_STATS", "1", 1);

        auto run_arena_res = create_test_arena(0, 4096ull * 1024ull * 1024ull);
        check(run_arena_res.ok(), "batch qsa sparse run arena");
        if (!run_arena_res.ok()) return;
        shelf::gpu::GpuArena run_arena = run_arena_res.release();

        auto slots = st::SequenceSlotPool::create(run_arena, num_seqs, kPagesPerSeq);
        auto gdn = st::GdnStatePool::create(run_arena, num_seqs, gdn_layout);
        auto kv = st::PagedKVPool::create(run_arena, kTotalPages, kPageTokens, 10u, 2u, 256u, kv_dtype, rot_fmt);
        check(slots.ok() && gdn.ok() && kv.ok(), "batch qsa sparse pools");
        if (!slots.ok() || !gdn.ok() || !kv.ok()) return;

        std::vector<st::PagedSequenceState> seqs;
        seqs.reserve(num_seqs);
        for (uint32_t s_i = 0u; s_i < num_seqs; ++s_i) {
            auto s_res = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
            check(s_res.ok(), "batch qsa sparse seq");
            if (!s_res.ok()) return;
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
        ec.max_batch_rows = 1024u;
        ec.max_scheduled_requests = std::max(16u, num_seqs);
        ec.max_scheduled_output_rows = std::max(64u, kVerifyRows);
        ec.max_context_tokens = kMaxSeq;
        ec.external_hidden_input = true;
        ec.external_hidden_width = 2048u;

        auto ex_res = q35::create_executor(std::move(input), slots.value(), gdn.value(),
                                           kv.value(), run_arena, ec);
        if (!ex_res.ok()) {
            std::fprintf(stderr, "batch qsa sparse create_executor err (mega=%d): %s\n",
                         int(enable_mega), ex_res.status().message().c_str());
            ++context.failed;
            return;
        }
        q35::Executor ex = ex_res.release();
        ex.external_input_preparer = [&](const rt::ScheduledBatch& b, std::vector<shelf::bf16_t>& ext) {
            ext.resize(static_cast<size_t>(b.num_tokens) * 2048u);
            for (uint32_t r = 0u; r < b.num_tokens; ++r) {
                const int32_t tok = b.token_ids[r];
                for (uint32_t c = 0u; c < 2048u; ++c) {
                    const float v = 0.01f * std::sin(0.017f * float((tok * 29 + c) % 257));
                    ext[static_cast<size_t>(r) * 2048u + c] = shelf::bf16_t{shelf::f32_to_bf16_rne(v)};
                }
            }
            return shelf::Status::make_ok();
        };

        std::vector<rt::ScheduledRequest> pre_reqs;
        constexpr uint32_t prompt_lengths[] = {2047u, 2076u, 2051u, 2048u, 2133u};
        for (uint32_t s_i = 0u; s_i < num_seqs; ++s_i) {
            const uint32_t plen = test_boundaries ? prompt_lengths[s_i % std::size(prompt_lengths)]
                : (s_i + 2u < num_seqs ? 2080u + (s_i % 4u) * 20u + s_i % 3u
                                       : 512u + (s_i % 4u) * 16u);
            for (uint32_t off = 0u; off < plen; off += 1024u) {
                const uint32_t n = std::min<uint32_t>(1024u, plen - off);
                std::vector<int32_t> ptoks(n);
                for (uint32_t i = 0u; i < n; ++i) {
                    ptoks[i] = static_cast<int32_t>((s_i * 97u + off + i * 13u + 5u) % (kVocab - 1u));
                }
                auto pr = q35::execute_batch(ex, make_batch(seqs[s_i], pre_reqs, ptoks), stream);
                check(pr.ok(), "batch qsa sparse prefill");
                if (!pr.ok()) return;
            }
        }
        check(hipStreamSynchronize(stream) == hipSuccess, "batch qsa sparse prefill sync");

        {
            shelf::execution::perf_stats_reset();
            std::vector<int32_t> toks(num_seqs);
            std::vector<rt::ScheduledRequest> dreqs(num_seqs);
            for (uint32_t s_i = 0u; s_i < num_seqs; ++s_i) {
                toks[s_i] = static_cast<int32_t>(300u + s_i * 19u);
                dreqs[s_i].sequence = &seqs[s_i];
                dreqs[s_i].handle = seqs[s_i].request_handle();
                dreqs[s_i].execution_class = rt::ExecutionClass::DECODE;
                dreqs[s_i].token_begin = s_i;
                dreqs[s_i].num_tokens = 1u;
                dreqs[s_i].prefix_tokens = seqs[s_i].position;
                dreqs[s_i].compute_logits = true;
                dreqs[s_i].sample = false;
                dreqs[s_i].num_output_rows = 1u;
            }
            rt::ScheduledBatch batch;
            batch.token_ids = toks.data();
            batch.token_ids_location = rt::TokenIdsLocation::Host;
            batch.requests = dreqs;
            batch.num_tokens = num_seqs;
            batch.num_requests = num_seqs;
            batch.num_decode_requests = num_seqs;
            auto res = q35::execute_batch(ex, batch, stream);
            check(res.ok(), "batch qsa sparse ar step");
            check(hipStreamSynchronize(stream) == hipSuccess, "batch qsa sparse ar sync");
            ar_launches = shelf::execution::perf_stats_instance().physical_kernel_launches;
            if (res.ok()) {
                ar_logits.resize(static_cast<size_t>(num_seqs) * kVocab);
                check(hipMemcpy(ar_logits.data(), res.value().logits.data(),
                                ar_logits.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                      "batch qsa sparse ar copy logits");
            }
        }

        {
            const auto gdn_dev = gdn.value().device_view();
            const size_t ple_elems = static_cast<size_t>(kVerifyRows) * 9u * 8192u;
            const uint64_t qsa_partial_stride = static_cast<uint64_t>(kVerifyRows) * 4u * 128u;
            const uint64_t qsa_count_stride = static_cast<uint64_t>(kVerifyRows) * 2u;
            auto ple_buf = upload_tensor<uint16_t>(
                run_arena, {ple_elems}, std::vector<uint16_t>(ple_elems, 0u));
            auto gdn_hist_res = q35::create_gdn_spec_history(run_arena, gdn.value(), kVerifyRows, false);
            check(gdn_hist_res.ok(), "batch qsa sparse gdn_spec_history");
            auto compact_res = q35::create_gdn_compact_log(run_arena, gdn_dev, kVerifyRows);
            check(compact_res.ok(), "batch qsa sparse gdn_compact_log");
            auto qsa_p_buf = upload_tensor<uint16_t>(
                run_arena, {10u * qsa_partial_stride},
                std::vector<uint16_t>(10u * qsa_partial_stride, 0u));
            auto qsa_c_buf = upload_tensor<uint32_t>(
                run_arena, {10u * qsa_count_stride},
                std::vector<uint32_t>(10u * qsa_count_stride, 0u));
            check(ple_buf.ok() && qsa_p_buf.ok() && qsa_c_buf.ok(), "batch qsa sparse history buffers");
            if (gdn_hist_res.ok() && compact_res.ok() && ple_buf.ok() && qsa_p_buf.ok() && qsa_c_buf.ok()) {
                auto gdn_hist = gdn_hist_res.release();
                auto compact_view = compact_res.release();
                compact_view.defer_state_store = 1u;
                q35::SpecVerifyStateView view;
                view.gdn_history = q35::gdn_spec_history_view(gdn_hist, kVerifyRows);
                view.gdn_compact = compact_view;
                view.qsa_history.partial = qsa_p_buf.value().data<shelf::bf16_t>();
                view.qsa_history.counts = qsa_c_buf.value().data<uint32_t>();
                view.qsa_history.rows = kVerifyRows;
                view.qsa_history.partial_state_stride = qsa_partial_stride;
                view.qsa_history.count_state_stride = qsa_count_stride;
                view.ple_history.store = ple_buf.value().data<shelf::bf16_t>();
                view.ple_history.rows = kVerifyRows;
                view.ple_history.state_stride = ple_elems;
                q35::ExecuteBatchOptions opts = q35::make_verify_options(view, false);

                shelf::execution::perf_stats_reset();
                std::vector<int32_t> vtoks(kVerifyRows);
                std::vector<rt::ScheduledRequest> vreqs(verify_seqs);
                for (uint32_t s_i = 0u; s_i < verify_seqs; ++s_i) {
                    for (uint32_t k_i = 0u; k_i < kVerifyLen; ++k_i) {
                        vtoks[s_i * kVerifyLen + k_i] =
                            static_cast<int32_t>(700u + s_i * 23u + k_i * 7u);
                    }
                    vreqs[s_i].sequence = &seqs[s_i];
                    vreqs[s_i].handle = seqs[s_i].request_handle();
                    vreqs[s_i].execution_class = rt::ExecutionClass::SPEC_VERIFY;
                    vreqs[s_i].token_begin = s_i * kVerifyLen;
                    vreqs[s_i].num_tokens = kVerifyLen;
                    vreqs[s_i].prefix_tokens = seqs[s_i].position;
                    vreqs[s_i].compute_logits = true;
                    vreqs[s_i].sample = true;
                    vreqs[s_i].sampling.temperature = 0.0f;
                    vreqs[s_i].num_output_rows = kVerifyLen;
                }
                rt::ScheduledBatch batch;
                batch.token_ids = vtoks.data();
                batch.token_ids_location = rt::TokenIdsLocation::Host;
                batch.requests = vreqs;
                batch.num_tokens = kVerifyRows;
                batch.num_requests = verify_seqs;
                batch.num_decode_requests = 0u;
                batch.num_verify_requests = verify_seqs;
                batch.num_prefill_requests = 0u;
                batch.speculative_verify = true;
                auto res = q35::execute_batch(ex, batch, stream, opts);
                check(res.ok(), "batch qsa sparse verify step");
                check(hipStreamSynchronize(stream) == hipSuccess, "batch qsa sparse verify sync");
                verify_launches = shelf::execution::perf_stats_instance().physical_kernel_launches;
                if (res.ok()) {
                    verify_logits.resize(static_cast<size_t>(kVerifyRows) * kVocab);
                    check(hipMemcpy(verify_logits.data(), res.value().logits.data(),
                                    verify_logits.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                          "batch qsa sparse verify copy logits");
                }
            }
        }

        for (uint32_t s_i = 0u; s_i < num_seqs; ++s_i) {
            (void)st::release_paged_sequence_state(seqs[s_i], stream);
        }
        (void)q35::executor_shutdown(ex);
    };

    std::vector<float> ref_ar, mega_ar, ref_ver, mega_ver;
    uint64_t ref_ar_l = 0u, mega_ar_l = 0u, ref_ver_l = 0u, mega_ver_l = 0u;
    run_once(false, ref_ar, ref_ver, ref_ar_l, ref_ver_l);
    run_once(true, mega_ar, mega_ver, mega_ar_l, mega_ver_l);
    unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
    unsetenv("SHELF_QWEN4_35B_BATCH_MEGAKERNEL");
    unsetenv("SHELF_QWEN4_35B_VERIFY_MEGAKERNEL");
    unsetenv("SHELF_QWEN35_PERF_STATS");

    auto verify_logits_match = [&](const char* phase, uint32_t rows,
                                   const std::vector<float>& ref,
                                   const std::vector<float>& got,
                                   uint64_t ref_l, uint64_t mega_l) {
        check(ref_l > 500u, "batch qsa sparse ref launches > 500");
        check(mega_l > 0u && mega_l <= 8u, "batch qsa sparse mega launches <= 8");
        const size_t expected = static_cast<size_t>(rows) * kVocab;
        check(ref.size() == expected && got.size() == expected,
              "batch qsa sparse logits size");
        if (ref.size() != expected || got.size() != expected) return;
        double min_cos = 1.0;
        double max_abs = 0.0;
        uint32_t top1_match = 0u;
        uint32_t top1_tie_ok = 0u;
        bool finite = true;
        for (uint32_t r = 0u; r < rows; ++r) {
            double dot = 0.0, na = 0.0, nb = 0.0;
            double row_max_abs = 0.0;
            uint32_t arg_r = 0u, arg_g = 0u;
            const size_t base = static_cast<size_t>(r) * kVocab;
            for (uint32_t v = 0u; v < kVocab; ++v) {
                const float a = ref[base + v];
                const float b = got[base + v];
                if (!std::isfinite(a) || !std::isfinite(b)) finite = false;
                const double diff = std::abs(double(a) - double(b));
                row_max_abs = std::max(row_max_abs, diff);
                max_abs = std::max(max_abs, diff);
                dot += double(a) * double(b);
                na += double(a) * double(a);
                nb += double(b) * double(b);
                if (a > ref[base + arg_r]) arg_r = v;
                if (b > got[base + arg_g]) arg_g = v;
            }
            const double c = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
            min_cos = std::min(min_cos, c);
            if (arg_r == arg_g) {
                ++top1_match;
                ++top1_tie_ok;
            } else {
                const double gap_ref = double(ref[base + arg_r]) - double(ref[base + arg_g]);
                const double gap_got = double(got[base + arg_g]) - double(got[base + arg_r]);
                if (gap_ref <= 0.002 && gap_got <= 0.004 && row_max_abs <= 0.008 && c >= 0.9999) {
                    ++top1_tie_ok;
                }
            }
        }
        std::printf("[%s %s rows=%u] launches=(%llu,%llu) min_cos=%.7f max_abs=%.6f top1=%u/%u (tie_ok=%u/%u)\n",
                    tag, phase, rows, static_cast<unsigned long long>(ref_l),
                    static_cast<unsigned long long>(mega_l), min_cos, max_abs,
                    top1_match, rows, top1_tie_ok, rows);
        check(finite && min_cos >= 0.9997 && max_abs <= 0.15 &&
                  top1_tie_ok == rows && rows - top1_match <= 2u,
              "batch qsa sparse >512 blocks parity");
    };

    verify_logits_match("AR", num_seqs, ref_ar, mega_ar, ref_ar_l, mega_ar_l);
    verify_logits_match("MultiVerify", kVerifyRows, ref_ver, mega_ver, ref_ver_l, mega_ver_l);
}

}
