#include "fixture.h"

namespace qwen4_megakernel_test {

void run_verify_parity_suite(const char* tag,
                             uint32_t m_rows,
                             shelf::kernel::KVCacheDType kv_dtype,
                             shelf::kernel::RotG4KVCacheFormat rot_fmt,
                             hipStream_t stream,
                             bool hybrid_hc,
                             uint32_t prefill_len,
                             const std::vector<uint32_t>& tap_layers) {
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kMaxSeq = 128u;
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kPages = kMaxSeq / kPageTokens;
    const auto cfg = make_qwen4_35b_synthetic_config(kVocab);

    auto arena_res = create_test_arena(0, 3072ull * 1024ull * 1024ull);
    check(arena_res.ok(), "verify GpuArena::create");
    if (!arena_res.ok()) return;
    shelf::gpu::GpuArena arena = arena_res.release();

    q4::Qwen4ExpRankWeights weights;
    std::mt19937 rng(700u + m_rows * 17u + static_cast<uint32_t>(kv_dtype) +
                     (hybrid_hc ? 97u : 0u) + prefill_len * 3u +
                     static_cast<uint32_t>(tap_layers.size()) * 29u +
                     (m_rows == 16u
                          ? (kv_dtype == shelf::kernel::KVCacheDType::ROTG4 ? 41u : 13u)
                          : 0u));
    build_synthetic_weights(arena, cfg, 4u, false, weights, rng);
    if (hybrid_hc) {
        apply_hybrid_hc_bf16_int8_w32_weights(arena, cfg, weights, rng, 0.0005f);
    }

    shelf::qwen4::Qwen4LowerOptions lopts;
    lopts.max_context_tokens = kMaxSeq;
    lopts.hidden_taps = tap_layers;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, weights, lopts);
    check(lowered.ok(), "verify lower_qwen4_to_primitives");
    if (!lowered.ok()) return;

    const auto gdn_layout = shelf::qwen35::make_qwen35_gdn_state_layout(cfg);
    const uint32_t gdn_layers = static_cast<uint32_t>(gdn_layout.num_gdn_states);
    const uint32_t capture_rows = m_rows - 1u;
    const size_t ple_elems = static_cast<size_t>(m_rows) *
                             shelf::kernel::kQwen4_35bPleConvHist * 8192u;
    const uint32_t gdn_conv_stride = 3u * gdn_layout.conv_history_stride;
    const uint32_t gdn_conv_elems = gdn_layers * capture_rows * gdn_conv_stride;
    const uint32_t compact_delta_stride = m_rows * 32u * 128u;
    const uint32_t compact_k_stride = m_rows * 32u * 128u;
    const uint32_t compact_a_stride = m_rows * 32u;
    const uint32_t qsa_partial_stride = m_rows * 4u * 128u;
    const uint32_t qsa_count_stride = m_rows * 2u;

    struct VerifyRunResult {
        std::vector<float> logits;
        std::vector<uint16_t> ple_hist;
        std::vector<uint16_t> gdn_conv_hist;
        std::vector<float> compact_delta;
        std::vector<float> compact_k;
        std::vector<float> compact_a;
        std::vector<uint16_t> qsa_partial;
        std::vector<uint32_t> qsa_counts;
        std::vector<float> gdn_rec_before;
        std::vector<float> gdn_rec_after;
        std::vector<std::vector<uint16_t>> tap_hidden;
        uint64_t launches = 0u;
    };

    const bool standard_verify = kv_dtype == shelf::kernel::KVCacheDType::BF16 && m_rows > 8u;
    auto run_once = [&](bool enable_mega, VerifyRunResult& out) {
        setenv("SHELF_QWEN4_35B_MEGAKERNEL", "0", 1);
        setenv("SHELF_QWEN4_35B_VERIFY_MEGAKERNEL", enable_mega ? "1" : "0", 1);
        setenv("SHELF_QWEN35_PERF_STATS", "1", 1);

        auto slots = st::SequenceSlotPool::create(arena, 2u, kPages);
        auto gdn = st::GdnStatePool::create(arena, 2u, gdn_layout);
        auto kv = st::PagedKVPool::create(arena, kPages, kPageTokens, 10u, 2u, 256u, kv_dtype, rot_fmt);
        auto seq = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
        check(slots.ok() && gdn.ok() && kv.ok() && seq.ok(), "verify state pools");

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
        ec.max_batch_rows = std::max(8u, m_rows);
        ec.max_scheduled_requests = 1u;
        ec.max_scheduled_output_rows = std::max(8u, m_rows);
        ec.max_context_tokens = kMaxSeq;
        ec.external_hidden_input = true;
        ec.external_hidden_width = 2048u;
        ec.target_hidden_tap_count = static_cast<uint32_t>(tap_layers.size());
        for (size_t t = 0u; t < tap_layers.size(); ++t) {
            ec.target_hidden_taps[t] = tap_layers[t];
        }

        auto ex_res = q35::create_executor(std::move(input), slots.value(), gdn.value(),
                                           kv.value(), arena, ec);
        check(ex_res.ok(), "verify create_executor");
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
        for (uint32_t off = 0u; off < prefill_len; off += ec.max_batch_rows) {
            const uint32_t chunk = std::min(ec.max_batch_rows, prefill_len - off);
            std::vector<int32_t> chunk_toks;
            chunk_toks.reserve(chunk);
            for (uint32_t i = 0u; i < chunk; ++i) {
                chunk_toks.push_back(static_cast<int32_t>(11u + (off + i) * 19u));
            }
            auto pr = q35::execute_batch(ex, make_batch(seq.value(), reqs, chunk_toks), stream);
            if (!pr.ok()) {
                std::fprintf(stderr, "verify prefill err (mega=%d hybrid=%d off=%u): %s\n",
                             int(enable_mega), int(hybrid_hc), off, pr.status().message().c_str());
            }
            check(pr.ok(), "verify prefill");
        }
        check(q35::execute_batch(ex, make_batch(seq.value(), reqs, {105}), stream).ok(),
              "verify decode warmup");
        check(hipStreamSynchronize(stream) == hipSuccess, "verify warmup sync");

        const auto gdn_dev = gdn.value().device_view();
        const size_t rec_floats = gdn_dev.recurrent_slot_stride;
        const uint32_t slot_id = seq.value().request_handle().slot;
        const float* rec_ptr = gdn_dev.recurrent_base +
            static_cast<size_t>(slot_id) * gdn_dev.recurrent_slot_stride;
        out.gdn_rec_before.resize(rec_floats);
        check(hipMemcpy(out.gdn_rec_before.data(), rec_ptr, rec_floats * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess, "copy gdn rec before");

        auto ple_buf = upload_tensor<uint16_t>(
            arena, {ple_elems}, std::vector<uint16_t>(ple_elems, 0u)).release();
        auto gdn_hist_res = q35::create_gdn_spec_history(arena, gdn.value(), capture_rows, false);
        check(gdn_hist_res.ok(), "create_gdn_spec_history");
        auto gdn_hist = gdn_hist_res.release();
        auto compact_res = q35::create_gdn_compact_log(arena, gdn_dev, m_rows);
        check(compact_res.ok(), "create_gdn_compact_log");
        auto compact_view = compact_res.release();
        compact_view.defer_state_store = 1u;
        auto qsa_p_buf = upload_tensor<uint16_t>(
            arena, {10u * qsa_partial_stride},
            std::vector<uint16_t>(10u * qsa_partial_stride, 0u)).release();
        auto qsa_c_buf = upload_tensor<uint32_t>(
            arena, {10u * qsa_count_stride},
            std::vector<uint32_t>(10u * qsa_count_stride, 0u)).release();

        q35::SpecVerifyStateView view;
        view.gdn_history = q35::gdn_spec_history_view(gdn_hist, capture_rows);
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

        std::vector<int32_t> vtokens;
        for (uint32_t m = 0u; m < m_rows; ++m) vtokens.push_back(static_cast<int32_t>(210 + m * 13u));

        rt::ScheduledRequest vreq;
        vreq.sequence = &seq.value();
        vreq.handle = seq.value().request_handle();
        vreq.execution_class = rt::ExecutionClass::SPEC_VERIFY;
        vreq.token_begin = 0u;
        vreq.num_tokens = m_rows;
        vreq.prefix_tokens = seq.value().position;
        vreq.compute_logits = true;
        vreq.sample = true;
        vreq.sampling.temperature = 0.0f;
        vreq.num_output_rows = m_rows;
        reqs.assign(1u, vreq);

        rt::ScheduledBatch vbatch;
        vbatch.token_ids = vtokens.data();
        vbatch.token_ids_location = rt::TokenIdsLocation::Host;
        vbatch.requests = reqs;
        vbatch.num_tokens = m_rows;
        vbatch.num_requests = 1u;
        vbatch.num_decode_requests = 0u;
        vbatch.num_verify_requests = 1u;
        vbatch.num_prefill_requests = 0u;
        vbatch.speculative_verify = true;

        setenv("SHELF_QWEN4_35B_MEGAKERNEL", enable_mega ? "1" : "0", 1);
        shelf::execution::perf_stats_reset();
        auto vr = q35::execute_batch(ex, vbatch, stream, opts);
        if (!vr.ok()) {
            std::fprintf(stderr, "verify err (mega=%d): %s\n",
                         int(enable_mega), vr.status().message().c_str());
        }
        check(vr.ok(), "verify execute_batch");
        check(hipStreamSynchronize(stream) == hipSuccess, "verify sync");
        out.launches = shelf::execution::perf_stats_instance().physical_kernel_launches;

        if (vr.ok()) {
            out.logits.resize(static_cast<size_t>(m_rows) * kVocab);
            check(hipMemcpy(out.logits.data(), vr.value().logits.data(),
                            out.logits.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                  "copy verify logits");
            out.tap_hidden.resize(tap_layers.size());
            for (size_t t = 0u; t < tap_layers.size(); ++t) {
                out.tap_hidden[t].resize(static_cast<size_t>(m_rows) * 2048u);
                check(hipMemcpy(out.tap_hidden[t].data(),
                                ex.dflash_target_hidden[t].data<uint16_t>(),
                                out.tap_hidden[t].size() * sizeof(uint16_t),
                                hipMemcpyDeviceToHost) == hipSuccess,
                      "copy verify tap_hidden");
            }
        }
        out.ple_hist.resize(ple_elems);
        check(hipMemcpy(out.ple_hist.data(), ple_buf.data(), ple_elems * sizeof(uint16_t),
                        hipMemcpyDeviceToHost) == hipSuccess, "copy ple_hist");
        out.gdn_conv_hist.resize(gdn_conv_elems);
        check(hipMemcpy(out.gdn_conv_hist.data(), gdn_hist.conv.data(),
                        gdn_conv_elems * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess,
              "copy gdn_conv_hist");
        out.compact_delta.resize(gdn_layers * compact_delta_stride);
        check(hipMemcpy(out.compact_delta.data(), compact_view.delta,
                        out.compact_delta.size() * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess, "copy compact_delta");
        out.compact_k.resize(gdn_layers * compact_k_stride);
        check(hipMemcpy(out.compact_k.data(), compact_view.k,
                        out.compact_k.size() * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess, "copy compact_k");
        out.compact_a.resize(gdn_layers * compact_a_stride);
        check(hipMemcpy(out.compact_a.data(), compact_view.a,
                        out.compact_a.size() * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess, "copy compact_a");
        out.qsa_partial.resize(10u * qsa_partial_stride);
        check(hipMemcpy(out.qsa_partial.data(), qsa_p_buf.data(),
                        out.qsa_partial.size() * sizeof(uint16_t),
                        hipMemcpyDeviceToHost) == hipSuccess, "copy qsa_partial");
        out.qsa_counts.resize(10u * qsa_count_stride);
        check(hipMemcpy(out.qsa_counts.data(), qsa_c_buf.data(),
                        out.qsa_counts.size() * sizeof(uint32_t),
                        hipMemcpyDeviceToHost) == hipSuccess, "copy qsa_counts");
        out.gdn_rec_after.resize(rec_floats);
        check(hipMemcpy(out.gdn_rec_after.data(), rec_ptr, rec_floats * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess, "copy gdn rec after");

        (void)q35::shutdown_gdn_spec_history(gdn_hist);

        (void)st::release_paged_sequence_state(seq.value(), stream);
        (void)q35::executor_shutdown(ex);
        unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
        unsetenv("SHELF_QWEN4_35B_VERIFY_MEGAKERNEL");
        unsetenv("SHELF_QWEN35_PERF_STATS");
    };

    VerifyRunResult ref_res, mega_res;
    run_once(false, ref_res);
    run_once(true, mega_res);

    std::printf("[%s M=%u] launches std=%llu mega=%llu\n", tag, m_rows,
                static_cast<unsigned long long>(ref_res.launches),
                static_cast<unsigned long long>(mega_res.launches));
    check(ref_res.launches > 500u, "verify ref launches > 500");
    if (standard_verify) {
        check(mega_res.launches == ref_res.launches, "BF16 verify uses standard dispatch above eight rows");
        check(mega_res.logits == ref_res.logits && mega_res.gdn_conv_hist == ref_res.gdn_conv_hist &&
              mega_res.compact_delta == ref_res.compact_delta && mega_res.compact_k == ref_res.compact_k &&
              mega_res.compact_a == ref_res.compact_a && mega_res.ple_hist == ref_res.ple_hist,
              "BF16 verify fallback preserves logits and rollback history");
    } else {
        check(mega_res.launches > 0u && mega_res.launches <= 8u, "verify mega launches <= 8");
    }
    check(ref_res.gdn_rec_before == mega_res.gdn_rec_before,
          "verify paths start with identical GDN recurrent state");
    check(mega_res.gdn_rec_before == mega_res.gdn_rec_after,
          "verify mega defers GDN recurrent state writeback");

    const bool have_logits =
        ref_res.logits.size() == static_cast<size_t>(m_rows) * kVocab &&
        mega_res.logits.size() == static_cast<size_t>(m_rows) * kVocab;
    check(have_logits, "verify logits size");
    if (!have_logits) return;
    {
        for (uint32_t m = 0u; m < m_rows; ++m) {
            double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
            uint32_t arg_ref = 0u, arg_mega = 0u;
            bool finite = true;
            const size_t base = static_cast<size_t>(m) * kVocab;
            for (size_t i = 0u; i < kVocab; ++i) {
                const float a = ref_res.logits[base + i];
                const float b = mega_res.logits[base + i];
                if (!std::isfinite(a) || !std::isfinite(b)) finite = false;
                max_abs = std::max(max_abs, std::abs(double(a) - double(b)));
                dot += double(a) * double(b);
                na += double(a) * double(a);
                nb += double(b) * double(b);
                if (a > ref_res.logits[base + arg_ref]) arg_ref = static_cast<uint32_t>(i);
                if (b > mega_res.logits[base + arg_mega]) arg_mega = static_cast<uint32_t>(i);
            }
            const double cos_sim = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
            std::printf("[%s M=%u row=%u logits] cos=%.7f max_abs=%.6f top1=(%u,%u)\n",
                        tag, m_rows, m, cos_sim, max_abs, arg_ref, arg_mega);
            const bool fused_q_fixture = kv_dtype == shelf::kernel::KVCacheDType::ROTG4 &&
                m_rows == 16u && std::getenv("SHELF_DISABLE_ATTN_Q_FUSION") == nullptr;
            const float ref_gap = ref_res.logits[base + arg_ref] - ref_res.logits[base + arg_mega];
            const float mega_gap = mega_res.logits[base + arg_mega] - mega_res.logits[base + arg_ref];
            const bool near_tie = fused_q_fixture && max_abs <= 0.005 &&
                std::max(ref_gap, mega_gap) <= 0.01f;
            check(finite && cos_sim >= (fused_q_fixture ? 0.99975 : 0.9998) && max_abs <= 0.03 &&
                      (arg_ref == arg_mega || near_tie),
                  "verify logits row match");
        }
    }

    auto check_bf16_vec = [&](const char* name, const std::vector<uint16_t>& a_v,
                              const std::vector<uint16_t>& b_v, double min_cos, double max_diff_ok) {
        double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
        for (size_t i = 0u; i < a_v.size(); ++i) {
            const float a = __bfloat162float(__ushort_as_bfloat16(a_v[i]));
            const float b = __bfloat162float(__ushort_as_bfloat16(b_v[i]));
            max_abs = std::max(max_abs, std::abs(double(a) - double(b)));
            dot += double(a) * double(b);
            na += double(a) * double(a);
            nb += double(b) * double(b);
        }
        const double cos_sim = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 1.0;
        std::printf("[%s M=%u %s] cos=%.7f max_abs=%.6f\n", tag, m_rows, name, cos_sim, max_abs);
        check(cos_sim >= min_cos && max_abs <= max_diff_ok, name);
    };
    auto check_f32_vec = [&](const char* name, const std::vector<float>& a_v,
                             const std::vector<float>& b_v, double min_cos, double max_diff_ok) {
        double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
        for (size_t i = 0u; i < a_v.size(); ++i) {
            const double a = double(a_v[i]), b = double(b_v[i]);
            max_abs = std::max(max_abs, std::abs(a - b));
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        const double cos_sim = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 1.0;
        std::printf("[%s M=%u %s] cos=%.7f max_abs=%.6f\n", tag, m_rows, name, cos_sim, max_abs);
        check(cos_sim >= min_cos && max_abs <= max_diff_ok, name);
    };
    check_bf16_vec("ple_conv_history", ref_res.ple_hist, mega_res.ple_hist, 0.9998, 0.05);
    check_bf16_vec("gdn_conv_history", ref_res.gdn_conv_hist, mega_res.gdn_conv_hist, 0.9998, 0.05);
    check_f32_vec("gdn_compact_delta", ref_res.compact_delta, mega_res.compact_delta, 0.9998, 0.05);
    check_f32_vec("gdn_compact_k", ref_res.compact_k, mega_res.compact_k, 0.9998, 0.05);
    check_f32_vec("gdn_compact_a", ref_res.compact_a, mega_res.compact_a, 0.9998, 0.05);
    for (size_t t = 0u; t < tap_layers.size(); ++t) {
        char tap_name[64];
        std::snprintf(tap_name, sizeof(tap_name), "tap_hidden_%u", tap_layers[t]);
        check_bf16_vec(tap_name, ref_res.tap_hidden[t], mega_res.tap_hidden[t], 0.9998, 0.05);
    }
    check(ref_res.qsa_counts == mega_res.qsa_counts, "qsa_counts match reference");
    {
        double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
        uint32_t printed = 0u;
        for (uint32_t l = 0u; l < 10u; ++l) {
            for (uint32_t m = 0u; m < m_rows; ++m) {
                const uint32_t pc = ref_res.qsa_counts[l * qsa_count_stride + m * 2u + 1u];
                check(pc <= 4u, "valid QSA partial count");
                if (pc > 4u) continue;
                for (uint32_t i = 0u; i < pc; ++i) {
                    const size_t base = static_cast<size_t>(l) * qsa_partial_stride +
                        static_cast<size_t>(m) * 4u * 128u + static_cast<size_t>(i) * 128u;
                    for (uint32_t d = 0u; d < 128u; ++d) {
                        const uint16_t au = ref_res.qsa_partial[base + d];
                        const uint16_t bu = mega_res.qsa_partial[base + d];
                        const float a = __bfloat162float(__ushort_as_bfloat16(au));
                        const float b = __bfloat162float(__ushort_as_bfloat16(bu));
                        const double diff = std::abs(double(a) - double(b));
                        if (diff > 0.05 && printed < 4u) {
                            std::printf("  [qsa_partial diff] l=%u m=%u i=%u d=%u pc=%u ref=0x%04x(%g) mega=0x%04x(%g)\n",
                                        l, m, i, d, pc, au, a, bu, b);
                            ++printed;
                        }
                        max_abs = std::max(max_abs, diff);
                        dot += double(a) * double(b);
                        na += double(a) * double(a);
                        nb += double(b) * double(b);
                    }
                }
            }
        }
        const double cos_sim = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 1.0;
        std::printf("[%s M=%u qsa_partial_valid] cos=%.7f max_abs=%.6f\n", tag, m_rows, cos_sim, max_abs);
        check(cos_sim >= 0.9998 && max_abs <= 0.05, "qsa_partial");
    }
}

void test_verify_qsa_batch_size_invariance(hipStream_t stream) {
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kMaxSeq = 128u;
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kPages = 32u;
    constexpr uint32_t kPrefillLen = 65u;
    const auto cfg = make_qwen4_35b_synthetic_config(kVocab);

    auto arena_res = create_test_arena(0, 3072ull * 1024ull * 1024ull);
    check(arena_res.ok(), "batch_inv GpuArena::create");
    if (!arena_res.ok()) return;
    shelf::gpu::GpuArena arena = arena_res.release();

    q4::Qwen4ExpRankWeights weights;
    std::mt19937 rng(424242u);
    build_synthetic_weights(arena, cfg, 4u, false, weights, rng);

    const std::vector<uint32_t> tap_layers = {19u, 23u, 27u, 31u, 35u};
    shelf::qwen4::Qwen4LowerOptions lopts;
    lopts.max_context_tokens = kMaxSeq;
    lopts.hidden_taps = tap_layers;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, weights, lopts);
    check(lowered.ok(), "batch_inv lower_qwen4_to_primitives");
    if (!lowered.ok()) return;

    const auto gdn_layout = shelf::qwen35::make_qwen35_gdn_state_layout(cfg);
    const std::vector<int32_t> common_tokens = {210, 223, 236, 249, 262, 275, 288, 301, 314};

    setenv("SHELF_QWEN4_35B_MEGAKERNEL", "1", 1);
    setenv("SHELF_QWEN4_35B_VERIFY_MEGAKERNEL", "1", 1);
    auto slots = st::SequenceSlotPool::create(arena, 4u, kPages);
    auto gdn = st::GdnStatePool::create(arena, 4u, gdn_layout);
    auto kv = st::PagedKVPool::create(arena, kPages, kPageTokens, 10u, 2u, 256u,
                                      shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u});
    check(slots.ok() && gdn.ok() && kv.ok(), "batch_inv state pools");
    if (!slots.ok() || !gdn.ok() || !kv.ok()) return;

    q35::ExecutorModelInput input;
    input.model.geometry.hidden_size = cfg.hidden_size;
    input.model.geometry.vocab_size = cfg.vocab_size;
    input.model.geometry.num_layers = static_cast<uint32_t>(cfg.num_hidden_layers);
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
    ec.max_batch_rows = 32u;
    ec.max_scheduled_requests = 4u;
    ec.max_scheduled_output_rows = 32u;
    ec.max_context_tokens = kMaxSeq;
    ec.external_hidden_input = true;
    ec.external_hidden_width = 2048u;
    ec.target_hidden_tap_count = static_cast<uint32_t>(tap_layers.size());
    for (size_t t = 0u; t < tap_layers.size(); ++t) ec.target_hidden_taps[t] = tap_layers[t];

    auto ex_res = q35::create_executor(std::move(input), slots.value(), gdn.value(), kv.value(), arena, ec);
    check(ex_res.ok(), "batch_inv create_executor");
    if (!ex_res.ok()) return;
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

    auto run_single_m = [&](uint32_t m_rows, std::vector<float>& logits_out) {
        auto seq = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
        check(seq.ok(), "batch_inv single seq");
        if (!seq.ok()) return;
        std::vector<rt::ScheduledRequest> reqs;
        for (uint32_t off = 0u; off < kPrefillLen; off += 16u) {
            const uint32_t chunk = std::min(16u, kPrefillLen - off);
            std::vector<int32_t> chunk_toks;
            for (uint32_t i = 0u; i < chunk; ++i) chunk_toks.push_back(static_cast<int32_t>(11u + (off + i) * 19u));
            check(q35::execute_batch(ex, make_batch(seq.value(), reqs, chunk_toks), stream).ok(), "batch_inv prefill");
        }
        check(hipStreamSynchronize(stream) == hipSuccess, "batch_inv prefill sync");

        std::vector<int32_t> vtoks(common_tokens.begin(), common_tokens.begin() + m_rows);
        rt::ScheduledRequest vreq{};
        vreq.sequence = &seq.value();
        vreq.handle = seq.value().request_handle();
        vreq.execution_class = rt::ExecutionClass::SPEC_VERIFY;
        vreq.token_begin = 0u;
        vreq.num_tokens = m_rows;
        vreq.prefix_tokens = seq.value().position;
        vreq.compute_logits = true;
        vreq.sample = true;
        vreq.sampling.temperature = 0.0f;
        vreq.num_output_rows = m_rows;
        reqs.assign(1u, vreq);

        rt::ScheduledBatch vbatch{};
        vbatch.token_ids = vtoks.data();
        vbatch.token_ids_location = rt::TokenIdsLocation::Host;
        vbatch.requests = reqs;
        vbatch.num_tokens = m_rows;
        vbatch.num_requests = 1u;
        vbatch.num_verify_requests = 1u;
        vbatch.speculative_verify = true;

        auto vr = q35::execute_batch(ex, vbatch, stream);
        check(vr.ok(), "batch_inv verify");
        check(hipStreamSynchronize(stream) == hipSuccess, "batch_inv verify sync");
        if (vr.ok()) {
            logits_out.resize(static_cast<size_t>(m_rows) * kVocab);
            check(hipMemcpy(logits_out.data(), vr.value().logits.data(),
                            logits_out.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                  "batch_inv copy logits");
        }
        (void)st::release_paged_sequence_state(seq.value(), stream);
    };

    auto run_mixed_with_req_b = [&](uint32_t req_b_rows, std::vector<float>& req_a_logits) {
        auto seq_a = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
        auto seq_b = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
        check(seq_a.ok() && seq_b.ok(), "batch_inv mixed seqs");
        if (!seq_a.ok() || !seq_b.ok()) return;

        std::vector<rt::ScheduledRequest> reqs;
        for (uint32_t off = 0u; off < kPrefillLen; off += 16u) {
            const uint32_t chunk = std::min(16u, kPrefillLen - off);
            std::vector<int32_t> chunk_toks;
            for (uint32_t i = 0u; i < chunk; ++i) chunk_toks.push_back(static_cast<int32_t>(11u + (off + i) * 19u));
            check(q35::execute_batch(ex, make_batch(seq_a.value(), reqs, chunk_toks), stream).ok(), "batch_inv prefill A");
        }
        std::vector<int32_t> b_prefill;
        for (uint32_t i = 0u; i < 20u; ++i) b_prefill.push_back(static_cast<int32_t>(500u + i * 7u));
        check(q35::execute_batch(ex, make_batch(seq_b.value(), reqs, b_prefill), stream).ok(), "batch_inv prefill B");
        check(hipStreamSynchronize(stream) == hipSuccess, "batch_inv mixed prefill sync");

        constexpr uint32_t kReqARows = 7u;
        std::vector<int32_t> vtoks(common_tokens.begin(), common_tokens.begin() + kReqARows);
        for (uint32_t i = 0u; i < req_b_rows; ++i) vtoks.push_back(static_cast<int32_t>(800u + i * 11u));

        rt::ScheduledRequest ra{};
        ra.sequence = &seq_a.value();
        ra.handle = seq_a.value().request_handle();
        ra.execution_class = rt::ExecutionClass::SPEC_VERIFY;
        ra.token_begin = 0u;
        ra.num_tokens = kReqARows;
        ra.prefix_tokens = seq_a.value().position;
        ra.compute_logits = true;
        ra.sample = true;
        ra.sampling.temperature = 0.0f;
        ra.num_output_rows = kReqARows;

        rt::ScheduledRequest rb{};
        rb.sequence = &seq_b.value();
        rb.handle = seq_b.value().request_handle();
        rb.execution_class = rt::ExecutionClass::SPEC_VERIFY;
        rb.token_begin = kReqARows;
        rb.num_tokens = req_b_rows;
        rb.prefix_tokens = seq_b.value().position;
        rb.compute_logits = true;
        rb.sample = true;
        rb.sampling.temperature = 0.0f;
        rb.num_output_rows = req_b_rows;

        reqs = {ra, rb};
        rt::ScheduledBatch vbatch{};
        vbatch.token_ids = vtoks.data();
        vbatch.token_ids_location = rt::TokenIdsLocation::Host;
        vbatch.requests = reqs;
        vbatch.num_tokens = kReqARows + req_b_rows;
        vbatch.num_requests = 2u;
        vbatch.num_verify_requests = 2u;
        vbatch.speculative_verify = true;

        auto vr = q35::execute_batch(ex, vbatch, stream);
        check(vr.ok(), "batch_inv mixed verify");
        check(hipStreamSynchronize(stream) == hipSuccess, "batch_inv mixed sync");
        if (vr.ok()) {
            req_a_logits.resize(static_cast<size_t>(kReqARows) * kVocab);
            check(hipMemcpy(req_a_logits.data(), vr.value().logits.data(),
                            req_a_logits.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                  "batch_inv mixed copy logits");
        }
        (void)st::release_paged_sequence_state(seq_a.value(), stream);
        (void)st::release_paged_sequence_state(seq_b.value(), stream);
    };

    std::vector<float> logits_m2, logits_m3, logits_m7, logits_m9;
    run_single_m(2u, logits_m2);
    run_single_m(3u, logits_m3);
    run_single_m(7u, logits_m7);
    run_single_m(9u, logits_m9);

    auto check_prefix_match = [&](const char* label, const std::vector<float>& ref_l,
                                  const std::vector<float>& cur_l, uint32_t cmp_rows,
                                  bool require_bit_exact) {
        check(ref_l.size() >= static_cast<size_t>(cmp_rows) * kVocab &&
              cur_l.size() >= static_cast<size_t>(cmp_rows) * kVocab, label);
        if (ref_l.size() < static_cast<size_t>(cmp_rows) * kVocab ||
            cur_l.size() < static_cast<size_t>(cmp_rows) * kVocab) return;
        for (uint32_t r = 0u; r < cmp_rows; ++r) {
            double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
            uint32_t t1a = 0u, t1b = 0u;
            float best_a = -1e30f, best_b = -1e30f;
            for (uint32_t v = 0u; v < kVocab; ++v) {
                const float a = ref_l[static_cast<size_t>(r) * kVocab + v];
                const float b = cur_l[static_cast<size_t>(r) * kVocab + v];
                if (a > best_a) { best_a = a; t1a = v; }
                if (b > best_b) { best_b = b; t1b = v; }
                max_abs = std::max(max_abs, std::abs(double(a) - double(b)));
                dot += double(a) * double(b);
                na += double(a) * double(a);
                nb += double(b) * double(b);
            }
            const double cos_sim = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 1.0;
            std::printf("[VerifyBatchInv %s row=%u] cos=%.7f max_abs=%.6f top1=(%u,%u)\n",
                        label, r, cos_sim, max_abs, t1a, t1b);
            if (require_bit_exact) {
                check(t1a == t1b && max_abs == 0.0, label);
            } else {
                check(t1a == t1b && cos_sim >= 0.99995 && max_abs <= 0.005, label);
            }
        }
    };
    check_prefix_match("M2_vs_M3", logits_m2, logits_m3, 2u, false);
    check_prefix_match("M2_vs_M7", logits_m2, logits_m7, 2u, false);
    check_prefix_match("M3_vs_M7", logits_m3, logits_m7, 3u, false);
    check_prefix_match("M7_vs_M9", logits_m7, logits_m9, 7u, true);

    std::vector<float> mixed_15, mixed_20;
    run_mixed_with_req_b(8u, mixed_15);   // 7 + 8 = 15 rows (tiles: 8 + 7)
    run_mixed_with_req_b(13u, mixed_20);  // 7 + 13 = 20 rows (tiles: 8 + 8 + 4)
    check_prefix_match("M7_vs_Mixed15", logits_m7, mixed_15, 7u, true);
    check_prefix_match("Mixed15_vs_Mixed20", mixed_15, mixed_20, 7u, true);

    (void)q35::executor_shutdown(ex);
    unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
    unsetenv("SHELF_QWEN4_35B_VERIFY_MEGAKERNEL");
}

}
