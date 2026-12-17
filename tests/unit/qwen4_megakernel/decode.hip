#include "fixture.h"

namespace qwen4_megakernel_test {

void run_parity_suite(const char* tag,
                      uint32_t exl3_ka, bool exl3_half,
                      shelf::kernel::KVCacheDType kv_dtype,
                      shelf::kernel::RotG4KVCacheFormat rot_fmt,
                      bool measure_perf,
                      hipStream_t stream,
                      bool mixed_grouped_exl3,
                      float rope_attention_factor,
                      bool use_alt_rope_positions,
                      float rms_norm_eps,
                      bool enable_cvec) {
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kMaxSeq = 128u;
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kPages = kMaxSeq / kPageTokens;
    auto cfg = make_qwen4_35b_synthetic_config(kVocab);
    cfg.rms_norm_eps = rms_norm_eps;

    auto arena_res = create_test_arena(0, 3072ull * 1024ull * 1024ull);
    check(arena_res.ok(), "GpuArena::create");
    if (!arena_res.ok()) return;
    shelf::gpu::GpuArena arena = arena_res.release();

    q4::Qwen4ExpRankWeights weights;
    std::mt19937 rng(42u + exl3_ka * 10u + static_cast<uint32_t>(kv_dtype) +
                     (mixed_grouped_exl3 ? 1000u : 0u));
    build_synthetic_weights(arena, cfg, exl3_ka, exl3_half, weights, rng, mixed_grouped_exl3);

    shelf::qwen4::Qwen4LowerOptions lopts;
    lopts.max_context_tokens = kMaxSeq;
    lopts.enable_cvec = enable_cvec;
    lopts.rope_attention_factor = rope_attention_factor;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, weights, lopts);
    check(lowered.ok(), "lower_qwen4_to_primitives");
    if (!lowered.ok()) return;

    const auto gdn_layout = shelf::qwen35::make_qwen35_gdn_state_layout(cfg);

    auto run_mode = [&](bool enable_mega, std::vector<std::vector<float>>& step_logits,
                        std::vector<float>& qsa_pooled_out,
                        uint64_t& decode_launches, double& decode_ms) {
        setenv("SHELF_QWEN4_35B_MEGAKERNEL", enable_mega ? "1" : "0", 1);
        setenv("SHELF_QWEN35_PERF_STATS", "1", 1);

        auto slots = st::SequenceSlotPool::create(arena, 2u, kPages);
        auto gdn = st::GdnStatePool::create(arena, 2u, gdn_layout);
        auto kv = st::PagedKVPool::create(arena, kPages, kPageTokens, 10u, 2u, 256u, kv_dtype, rot_fmt);
        check(slots.ok() && gdn.ok() && kv.ok(), "create state pools");
        auto seq = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
        check(seq.ok(), "create_paged_sequence_state");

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
        ec.max_batch_rows = 8u;
        ec.max_scheduled_requests = 1u;
        ec.max_scheduled_output_rows = 1u;
        ec.max_context_tokens = kMaxSeq;
        ec.external_hidden_input = true;
        ec.external_hidden_width = 2048u;

        auto ex_res = q35::create_executor(std::move(input), slots.value(), gdn.value(),
                                           kv.value(), arena, ec);
        if (!ex_res.ok()) {
            std::fprintf(stderr, "FAIL create_executor (%s mega=%d): %s\n",
                         tag, int(enable_mega), ex_res.status().message().c_str());
            ++context.failed;
            return;
        }
        q35::Executor ex = ex_res.release();
        if (enable_cvec) {
            const auto view = ex.cvec_device.view();
            check(view.covers(1u, 2048u) && view.covers(39u, 2048u), "control vectors on device");
        }
        ex.external_input_preparer = [&](const rt::ScheduledBatch& b, std::vector<shelf::bf16_t>& out) {
            out.resize(static_cast<size_t>(b.num_tokens) * 2048u);
            for (uint32_t r = 0u; r < b.num_tokens; ++r) {
                const int32_t tok = b.token_ids[r];
                for (uint32_t c = 0u; c < 2048u; ++c) {
                    const float v = 0.01f * std::sin(0.013f * float((tok * 17 + c) % 251));
                    out[static_cast<size_t>(r) * 2048u + c] = shelf::bf16_t{shelf::f32_to_bf16_rne(v)};
                }
            }
            return shelf::Status::make_ok();
        };

        // Prefill 4 prompt tokens (crosses QSA compress_ratio=4 boundary)
        std::vector<rt::ScheduledRequest> reqs;
        const std::vector<int32_t> prompt{11, 27, 45, 89};
        auto pr = q35::execute_batch(ex, make_batch(seq.value(), reqs, prompt), stream);
        check(pr.ok(), "prefill execute_batch");
        if (!pr.ok()) {
            std::fprintf(stderr, "  err: %s\n", pr.status().message().c_str());
            return;
        }

        // 6 decode steps (crossing next compress_ratio=4 & page boundaries)
        step_logits.resize(6u);
        decode_launches = 0u;
        std::vector<uint32_t> host_rp(1u, 0u);
        auto dev_rp_res = upload_tensor<uint32_t>(arena, {1u}, host_rp);
        check(dev_rp_res.ok(), "alloc dev_rope_pos");
        auto dev_rp = dev_rp_res.release();

        for (uint32_t step = 0u; step < 6u; ++step) {
            const std::vector<int32_t> tok{static_cast<int32_t>(100 + step * 7)};
            if (step == 0u) shelf::execution::perf_stats_reset();
            q35::ExecuteBatchOptions opts{};
            if (use_alt_rope_positions) {
                host_rp[0] = seq.value().position + 17u;
                check(hipMemcpy(dev_rp.data<uint32_t>(), host_rp.data(), sizeof(uint32_t),
                                hipMemcpyHostToDevice) == hipSuccess,
                      "upload rope_positions");
                opts.rope_positions = dev_rp.data<uint32_t>();
            }
            auto dr = q35::execute_batch(ex, make_batch(seq.value(), reqs, tok), stream, opts);
            check(dr.ok(), "decode execute_batch");
            if (!dr.ok()) {
                std::fprintf(stderr, "  decode step %u err: %s\n", step, dr.status().message().c_str());
                (void)st::release_paged_sequence_state(seq.value(), stream);
                (void)q35::executor_shutdown(ex);
                return;
            }
            if (step == 0u) {
                decode_launches = shelf::execution::perf_stats_instance().physical_kernel_launches;
            }
            step_logits[step].resize(kVocab);
            check(hipMemcpy(step_logits[step].data(), dr.value().logits.data(),
                            kVocab * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                  "copy logits");
        }

        const auto& qsa_view = ex.host_model_state.qsa;
        const uint32_t seq_slot = seq.value().request_handle().slot;
        if (qsa_view.pooled_base != nullptr && qsa_view.max_blocks >= 2u) {
            qsa_pooled_out.resize(10u * 2u * 128u);
            if (qsa_view.index_dtype == shelf::state::QsaIndexDType::BF16) {
                std::vector<uint16_t> raw_bf16(256u);
                for (uint32_t l = 0u; l < 10u; ++l) {
                    const shelf::bf16_t* src = qsa_view.pooled_base +
                        static_cast<size_t>(seq_slot) * qsa_view.pooled_slot_stride +
                        static_cast<size_t>(l) * qsa_view.pooled_layer_stride;
                    check(hipMemcpy(raw_bf16.data(), src,
                                    256u * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess,
                          "copy qsa pooled keys");
                    for (size_t i = 0u; i < 256u; ++i) {
                        qsa_pooled_out[static_cast<size_t>(l) * 256u + i] =
                            __bfloat162float(__ushort_as_bfloat16(raw_bf16[i]));
                    }
                }
            } else {
                std::vector<int8_t> raw_i8(256u);
                std::vector<uint16_t> raw_sc(2u);
                for (uint32_t l = 0u; l < 10u; ++l) {
                    const uint8_t* src = reinterpret_cast<const uint8_t*>(qsa_view.pooled_base) +
                        static_cast<size_t>(seq_slot) * qsa_view.pooled_slot_stride +
                        static_cast<size_t>(l) * qsa_view.pooled_layer_stride;
                    const uint16_t* sc_src = qsa_view.pooled_scales_base +
                        static_cast<size_t>(seq_slot) * qsa_view.scale_slot_stride() +
                        static_cast<size_t>(l) * qsa_view.scale_layer_stride();
                    check(hipMemcpy(raw_i8.data(), src, 256u, hipMemcpyDeviceToHost) == hipSuccess &&
                          hipMemcpy(raw_sc.data(), sc_src, 2u * sizeof(uint16_t),
                                    hipMemcpyDeviceToHost) == hipSuccess,
                          "copy qsa pooled keys int8");
                    for (size_t b = 0u; b < 2u; ++b) {
                        const float sf = __half2float(__ushort_as_half(raw_sc[b]));
                        for (size_t d = 0u; d < 128u; ++d) {
                            qsa_pooled_out[static_cast<size_t>(l) * 256u + b * 128u + d] =
                                static_cast<float>(raw_i8[b * 128u + d]) * sf;
                        }
                    }
                }
            }
        }

        decode_ms = 0.0;
        if (measure_perf) {
            constexpr uint32_t kPerfIters = 16u;
            check(hipStreamSynchronize(stream) == hipSuccess, "sync before bench");
            const auto t0 = std::chrono::steady_clock::now();
            for (uint32_t it = 0u; it < kPerfIters; ++it) {
                const std::vector<int32_t> tok{static_cast<int32_t>(200 + it)};
                auto dr = q35::execute_batch(ex, make_batch(seq.value(), reqs, tok), stream);
                check(dr.ok(), "bench execute_batch");
            }
            check(hipStreamSynchronize(stream) == hipSuccess, "sync after bench");
            decode_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count() /
                        double(kPerfIters);
        }
        (void)st::release_paged_sequence_state(seq.value(), stream);
        (void)q35::executor_shutdown(ex);
    };

    std::vector<std::vector<float>> ref_logits, mega_logits;
    std::vector<float> ref_pooled, mega_pooled;
    uint64_t ref_launches = 0u, mega_launches = 0u;
    double ref_ms = 0.0, mega_ms = 0.0;
    run_mode(false, ref_logits, ref_pooled, ref_launches, ref_ms);
    run_mode(true, mega_logits, mega_pooled, mega_launches, mega_ms);

    if (!ref_pooled.empty() && ref_pooled.size() == mega_pooled.size()) {
        double max_pool_diff = 0.0, pdot = 0.0, pna = 0.0, pnb = 0.0;
        for (size_t i = 0u; i < ref_pooled.size(); ++i) {
            const float a = ref_pooled[i];
            const float b = mega_pooled[i];
            max_pool_diff = std::max(max_pool_diff, std::abs(double(a) - double(b)));
            pdot += double(a) * double(b);
            pna += double(a) * double(a);
            pnb += double(b) * double(b);
        }
        const double pcos = (pna > 0.0 && pnb > 0.0) ? pdot / (std::sqrt(pna) * std::sqrt(pnb)) : 0.0;
        std::printf("[%s] QSA pooled keys cos=%.7f max_abs_diff=%.6f\n", tag, pcos, max_pool_diff);
        check(pcos >= 0.9998 && max_pool_diff <= 0.1, "QSA pooled keys match reference");
    }

    std::printf("[%s] launches/step: std=%llu mega=%llu\n", tag,
                static_cast<unsigned long long>(ref_launches),
                static_cast<unsigned long long>(mega_launches));
    check(mega_launches > 0u && mega_launches <= 8u, "megakernel reduced launch count <= 8/step");
    check(ref_launches > 500u, "standard path emits >500 launches/step");
    if (measure_perf && mega_ms > 0.0 && ref_ms > 0.0) {
        std::printf("[%s] B=1 decode latency: std=%.3f ms/tok (%.1f tok/s), mega=%.3f ms/tok (%.1f tok/s), speedup=%.2fx\n",
                    tag, ref_ms, 1000.0 / ref_ms, mega_ms, 1000.0 / mega_ms, ref_ms / mega_ms);
    }

    const bool cvec_rotg4 = enable_cvec && kv_dtype == shelf::kernel::KVCacheDType::ROTG4;
    size_t reversals = 0;
    check(ref_logits.size() == 6 && mega_logits.size() == 6, "all decode steps present");
    for (size_t s = 0u; s < ref_logits.size() && s < mega_logits.size(); ++s) {
        if (!context.check(ref_logits[s].size() == kVocab && mega_logits[s].size() == kVocab,
                           "complete vocabulary on both paths")) continue;
        double max_abs = 0.0, dot = 0.0, n_ref = 0.0, n_mega = 0.0, l2_diff = 0.0;
        uint32_t arg_ref = 0u, arg_mega = 0u;
        bool finite = true;
        for (size_t i = 0u; i < kVocab; ++i) {
            const float a = ref_logits[s][i];
            const float b = mega_logits[s][i];
            if (!std::isfinite(a) || !std::isfinite(b)) finite = false;
            const double d = double(a) - double(b);
            max_abs = std::max(max_abs, std::abs(d));
            l2_diff += d * d;
            dot += double(a) * double(b);
            n_ref += double(a) * double(a);
            n_mega += double(b) * double(b);
            if (a > ref_logits[s][arg_ref]) arg_ref = static_cast<uint32_t>(i);
            if (b > mega_logits[s][arg_mega]) arg_mega = static_cast<uint32_t>(i);
        }
        const double cos_sim = (n_ref > 0.0 && n_mega > 0.0) ? dot / (std::sqrt(n_ref) * std::sqrt(n_mega)) : 0.0;
        std::printf("[%s] step=%zu max_abs=%.6f rms_ref=%.6f rms_diff=%.6f cos=%.7f top1=(%u,%u)\n",
                    tag, s, max_abs, std::sqrt(n_ref / double(kVocab)),
                    std::sqrt(l2_diff / double(kVocab)), cos_sim, arg_ref, arg_mega);
        check(finite, "logits finite");
        check(cos_sim >= (use_alt_rope_positions ? 0.9997 : 0.9998), "cosine similarity >= threshold");
        check(max_abs <= 0.05, "max_abs_diff <= 0.05");
        if (cvec_rotg4) {
            const double rms = std::sqrt(l2_diff / double(kVocab));
            check(max_abs <= 0.008 && rms <= 0.0015 && cos_sim >= 0.9999, "RotG4 cvec logits");
            if (arg_ref != arg_mega) {
                ++reversals;
                auto isolated_pair = [&](const auto& logits, uint32_t first, uint32_t second) {
                    double third = -INFINITY;
                    for (uint32_t i = 0; i < kVocab; ++i) {
                        if (i != first && i != second) third = std::max(third, double(logits[i]));
                    }
                    const double gap = double(logits[first]) - logits[second];
                    const double separation = double(logits[second]) - third;
                    std::printf("[%s] step=%zu first=%u second=%u gap=%.9g separation=%.9g\n",
                                tag, s, first, second, gap, separation);
                    return gap <= std::min(0.001, rms) && separation > max_abs;
                };
                check(isolated_pair(ref_logits[s], arg_ref, arg_mega) &&
                      isolated_pair(mega_logits[s], arg_mega, arg_ref), "only an isolated near tie may reverse");
            }
        } else if (!use_alt_rope_positions) {
            check(arg_ref == arg_mega, "top1 token matches reference");
        }
    }
    check(reversals <= 1, "at most one near tie reversal");
    unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
    unsetenv("SHELF_QWEN35_PERF_STATS");
}

void test_wide_hidden_and_tap_rejection(hipStream_t stream) {
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kMaxSeq = 128u;
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kPages = kMaxSeq / kPageTokens;
    const auto cfg = make_qwen4_35b_synthetic_config(kVocab);

    auto arena_res = create_test_arena(0, 3072ull * 1024ull * 1024ull);
    check(arena_res.ok(), "wide hidden test arena");
    if (!arena_res.ok()) return;
    shelf::gpu::GpuArena arena = arena_res.release();

    q4::Qwen4ExpRankWeights weights;
    std::mt19937 rng(901u);
    build_synthetic_weights(arena, cfg, 4u, false, weights, rng);
    const auto gdn_layout = shelf::qwen35::make_qwen35_gdn_state_layout(cfg);

    auto check_wide_for_weights = [&](uint32_t seed, q4::Qwen4ExpRankWeights& w) {
        shelf::qwen4::Qwen4LowerOptions lopts;
        lopts.max_context_tokens = kMaxSeq;
        lopts.expose_wide_hidden = true;
        auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, w, lopts);
        check(lowered.ok(), "wide hidden lower");
        if (!lowered.ok()) return;

        auto run_wide = [&](bool enable_mega, std::vector<uint16_t>& wide_out,
                            std::vector<float>& logits_out) {
            setenv("SHELF_QWEN4_35B_MEGAKERNEL", enable_mega ? "1" : "0", 1);
            auto run_arena_res = create_test_arena(0, 1024ull * 1024ull * 1024ull);
            check(run_arena_res.ok(), "wide hidden run arena");
            if (!run_arena_res.ok()) return;
            shelf::gpu::GpuArena run_arena = run_arena_res.release();
            auto slots = st::SequenceSlotPool::create(run_arena, 2u, kPages);
            auto gdn = st::GdnStatePool::create(run_arena, 2u, gdn_layout);
            auto kv = st::PagedKVPool::create(run_arena, kPages, kPageTokens, 10u, 2u, 256u,
                                              shelf::kernel::KVCacheDType::BF16, {});
            auto seq = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
            check(seq.ok(), "wide hidden seq");

            q35::ExecutorModelInput input;
            input.model.geometry.hidden_size = cfg.hidden_size;
            input.model.geometry.vocab_size = cfg.vocab_size;
            input.model.geometry.num_layers = static_cast<std::uint32_t>(cfg.num_hidden_layers);
            input.model.embed_tokens = &w.embed_tokens;
            input.lowered = lowered.value();
            input.uses_qsa_state = true;
            input.qsa_layers = 10u;
            input.qsa_head_dim = 128u;
            input.qsa_max_blocks = kMaxSeq / 4u;
            input.qsa_compress_ratio = 4u;
            input.uses_ple_conv_state = true;
            input.ple_conv_layers = 1u;
            input.ple_conv_channels = 4u * 2048u;

            q35::ExecutorConfig ec;
            apply_qwen4_config(ec, cfg, w);
            ec.max_batch_rows = 8u;
            ec.max_scheduled_requests = 1u;
            ec.max_scheduled_output_rows = 1u;
            ec.max_context_tokens = kMaxSeq;
            ec.external_hidden_input = true;
            ec.external_hidden_width = 2048u;
            ec.emit_normed_token_hidden = true;
            ec.normed_token_hidden_width = 8192u;

            auto ex_res = q35::create_executor(std::move(input), slots.value(), gdn.value(),
                                               kv.value(), run_arena, ec);
            if (!ex_res.ok()) {
                std::fprintf(stderr, "wide hidden create_executor failed: %s\n",
                             ex_res.status().message().c_str());
            }
            check(ex_res.ok(), "wide hidden create_executor");
            if (!ex_res.ok()) return;
            q35::Executor ex = ex_res.release();
            ex.external_input_preparer = [&](const rt::ScheduledBatch& b, std::vector<shelf::bf16_t>& out) {
                out.assign(static_cast<size_t>(b.num_tokens) * 2048u, shelf::bf16_t{0});
                return shelf::Status::make_ok();
            };

            std::vector<rt::ScheduledRequest> reqs;
            const std::vector<int32_t> prompt{5, 19, 33, 47};
            check(q35::execute_batch(ex, make_batch(seq.value(), reqs, prompt), stream).ok(),
                  "wide hidden prefill");
            const std::vector<int32_t> tok1{61};
            auto dr = q35::execute_batch(ex, make_batch(seq.value(), reqs, tok1), stream);
            check(dr.ok(), "wide hidden decode");
            if (dr.ok()) {
                check(hipStreamSynchronize(stream) == hipSuccess, "wide hidden decode sync");
                wide_out.resize(8192u);
                check(hipMemcpy(wide_out.data(), ex.normed_token_hidden.data<uint16_t>(),
                                8192u * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess,
                      "copy normed_token_hidden");
                logits_out.resize(kVocab);
                check(hipMemcpy(logits_out.data(), dr.value().logits.data(),
                                kVocab * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                      "copy wide hidden decode logits");
            }
            (void)st::release_paged_sequence_state(seq.value(), stream);
            check(q35::executor_shutdown(ex).ok(), "wide hidden executor_shutdown");
            unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
        };

        std::vector<uint16_t> ref_wide, mega_wide;
        std::vector<float> ref_logits, mega_logits;
        run_wide(false, ref_wide, ref_logits);
        run_wide(true, mega_wide, mega_logits);

        check(ref_wide.size() == 8192u && mega_wide.size() == 8192u, "wide_hidden size == 8192");
        if (ref_wide.size() == 8192u && mega_wide.size() == 8192u) {
            double max_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0u; i < 8192u; ++i) {
                const float a = __bfloat162float(__ushort_as_bfloat16(ref_wide[i]));
                const float b = __bfloat162float(__ushort_as_bfloat16(mega_wide[i]));
                max_abs = std::max(max_abs, std::abs(double(a) - double(b)));
                dot += double(a) * double(b);
                na += double(a) * double(a);
                nb += double(b) * double(b);
            }
            const double cos_sim = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
            std::printf("[wide_hidden 8192 seed=%u] cos=%.7f max_abs_diff=%.6f\n",
                        seed, cos_sim, max_abs);
            check(cos_sim >= 0.9999 && max_abs <= 0.05 && na > 0.0,
                  "wide_hidden 8192 elements match reference and are non-zero");
        }
    };

    check_wide_for_weights(901u, weights);
    {
        auto arena904_res = create_test_arena(0, 2048ull * 1024ull * 1024ull);
        check(arena904_res.ok(), "wide hidden 904 arena");
        if (arena904_res.ok()) {
            shelf::gpu::GpuArena arena904 = arena904_res.release();
            q4::Qwen4ExpRankWeights w904;
            std::mt19937 rng904(904u);
            build_synthetic_weights(arena904, cfg, 4u, false, w904, rng904);
            check_wide_for_weights(904u, w904);
        }
    }

    // DFlash2 target_hidden_taps (`external_output_count == 5`, non-hyper slot 4) executes via megakernel.
    const std::array<uint32_t, 1> tap_layers{5u};
    shelf::qwen4::Qwen4LowerOptions tap_opts;
    tap_opts.max_context_tokens = kMaxSeq;
    tap_opts.hidden_taps = tap_layers;
    auto tap_lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, weights, tap_opts);
    check(tap_lowered.ok(), "tap lower");
    if (tap_lowered.ok()) {
        auto tap_arena_res = create_test_arena(0, 1024ull * 1024ull * 1024ull);
        check(tap_arena_res.ok(), "tap run arena");
        if (!tap_arena_res.ok()) return;
        shelf::gpu::GpuArena tap_arena = tap_arena_res.release();
        auto slots = st::SequenceSlotPool::create(tap_arena, 2u, kPages);
        auto gdn = st::GdnStatePool::create(tap_arena, 2u, gdn_layout);
        auto kv = st::PagedKVPool::create(tap_arena, kPages, kPageTokens, 10u, 2u, 256u,
                                          shelf::kernel::KVCacheDType::BF16, {});
        q35::ExecutorModelInput tinput;
        tinput.model.geometry.hidden_size = cfg.hidden_size;
        tinput.model.geometry.vocab_size = cfg.vocab_size;
        tinput.model.geometry.num_layers = static_cast<std::uint32_t>(cfg.num_hidden_layers);
        tinput.model.embed_tokens = &weights.embed_tokens;
        tinput.lowered = tap_lowered.value();
        tinput.uses_qsa_state = true;
        tinput.qsa_layers = 10u;
        tinput.qsa_head_dim = 128u;
        tinput.qsa_max_blocks = kMaxSeq / 4u;
        tinput.qsa_compress_ratio = 4u;
        tinput.uses_ple_conv_state = true;
        tinput.ple_conv_layers = 1u;
        tinput.ple_conv_channels = 4u * 2048u;
        q35::ExecutorConfig tec;
        apply_qwen4_config(tec, cfg, weights);
        tec.max_batch_rows = 8u;
        tec.max_scheduled_requests = 1u;
        tec.max_scheduled_output_rows = 1u;
        tec.max_context_tokens = kMaxSeq;
        tec.external_hidden_input = true;
        tec.external_hidden_width = 2048u;
        tec.target_hidden_taps[0] = tap_layers[0];
        tec.target_hidden_tap_count = 1u;
        auto tex_res = q35::create_executor(std::move(tinput), slots.value(), gdn.value(),
                                            kv.value(), tap_arena, tec);
        if (!tex_res.ok()) {
            std::fprintf(stderr, "tap create_executor failed: %s\n",
                         tex_res.status().message().c_str());
        }
        check(tex_res.ok(), "tap create_executor");
        if (tex_res.ok()) {
            q35::Executor tex = tex_res.release();
            const rt::Program* tprog = tex.program_set.resolve(rt::RowBucket::R16);
            check(tprog != nullptr && tprog->external_output_count == 5u,
                  "tap program has external_output_count=5");
            if (tprog != nullptr) {
                shelf::execution::HostExecutionContext tctx{};
                tctx.role = rt::ExecutionRole::Decode;
                tctx.actual_rows = 1u;
                tctx.num_requests = 1u;
                tctx.num_decode_requests = 1u;
                tctx.model_state = tex.host_model_state;
                tctx.weights = tex.host_weight_slots.data();
                tctx.device_weights = tex.host_weight_table;
                tctx.weight_count = tprog->weight_slot_count;
                tctx.parameters = tex.host_parameter_table;
                tctx.parameter_count = tprog->parameter_slot_count;
                tctx.host_parameters = tex.host_parameter_slots.data();
                tctx.host_parameter_count = static_cast<uint32_t>(tex.host_parameter_slots.size());
                tctx.row_positions = tex.batch_context_storage.row_positions.data<uint32_t>();
                tctx.row_sequence_slots = tex.batch_context_storage.row_sequence_slots.data<uint32_t>();
                tctx.external_input_count = tprog->external_input_count;
                tctx.external_output_count = tprog->external_output_count;
                tctx.external_input_storage[0] = tex.input_ids.data<void>();
                tctx.external_input_storage[1] = tex.input_hidden.data<void>();
                tctx.external_inputs = tctx.external_input_storage;
                tctx.external_output_storage[0] = tex.output_hidden.data<void>();
                tctx.external_output_storage[1] = tex.logits.data<void>();
                tctx.external_output_storage[2] = tex.sampled_tokens.data<void>();
                tctx.external_output_storage[3] = tex.token_hidden.data<void>();
                tctx.external_output_storage[4] = tex.dflash_target_hidden[0].data<void>();
                tctx.external_outputs = tctx.external_output_storage;
                tctx.error_word = tex.execution_status.data<uint32_t>();
                tctx.batch_context = tex.batch_context;
                tctx.workspace = tex.execution_workspace.data<uint8_t>();
                tctx.workspace_bytes = tex.execution_workspace.allocation_bytes();
                tctx.custom_decode_cache = &tex.custom_decode_cache;
                auto tres = shelf::qwen4::try_qwen4_35b_megakernel(*tprog, tctx, stream);
                check(tres.ok() && tres.value(), "target_hidden_taps executes on megakernel");
                check(hipStreamSynchronize(stream) == hipSuccess, "tap sync");
            }
            check(q35::executor_shutdown(tex).ok(), "tap executor_shutdown");
        }
    }
}

void test_invalid_token_id_bounds(hipStream_t stream) {
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kMaxSeq = 128u;
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kPages = kMaxSeq / kPageTokens;
    const auto cfg = make_qwen4_35b_synthetic_config(kVocab);

    auto arena_res = create_test_arena(0, 3072ull * 1024ull * 1024ull);
    check(arena_res.ok(), "oob token test arena");
    if (!arena_res.ok()) return;
    shelf::gpu::GpuArena arena = arena_res.release();

    q4::Qwen4ExpRankWeights weights;
    std::mt19937 rng(313u);
    build_synthetic_weights(arena, cfg, 4u, false, weights, rng);

    shelf::qwen4::Qwen4LowerOptions lopts;
    lopts.max_context_tokens = kMaxSeq;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, weights, lopts);
    check(lowered.ok(), "oob token lower");
    if (!lowered.ok()) return;

    const auto gdn_layout = shelf::qwen35::make_qwen35_gdn_state_layout(cfg);
    auto slots = st::SequenceSlotPool::create(arena, 4u, kPages);
    auto gdn = st::GdnStatePool::create(arena, 4u, gdn_layout);
    auto kv = st::PagedKVPool::create(arena, kPages, kPageTokens, 10u, 2u, 256u,
                                      shelf::kernel::KVCacheDType::BF16, {});
    auto seq = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
    check(seq.ok(), "oob token seq");

    q35::ExecutorModelInput input;
    input.model.geometry.hidden_size = cfg.hidden_size;
    input.model.geometry.vocab_size = cfg.vocab_size;
    input.model.geometry.num_layers = static_cast<std::uint32_t>(cfg.num_hidden_layers);
    input.model.embed_tokens = &weights.embed_tokens;
    input.lowered = lowered.value();
    input.uses_qsa_state = true;
    input.qsa_layers = 10u;
    input.qsa_head_dim = 128u;
    input.qsa_max_blocks = kMaxSeq / 4u;
    input.qsa_compress_ratio = 4u;
    input.uses_ple_conv_state = true;
    input.ple_conv_layers = 1u;
    input.ple_conv_channels = 4u * 2048u;

    q35::ExecutorConfig ec;
    apply_qwen4_config(ec, cfg, weights);
    ec.max_batch_rows = 8u;
    ec.max_scheduled_requests = 1u;
    ec.max_scheduled_output_rows = 1u;
    ec.max_context_tokens = kMaxSeq;
    ec.external_hidden_input = true;
    ec.external_hidden_width = 2048u;

    auto ex_res = q35::create_executor(std::move(input), slots.value(), gdn.value(),
                                       kv.value(), arena, ec);
    check(ex_res.ok(), "oob token create_executor");
    if (!ex_res.ok()) return;
    q35::Executor ex = ex_res.release();
    ex.external_input_preparer = [&](const rt::ScheduledBatch& b, std::vector<shelf::bf16_t>& out) {
        out.assign(static_cast<size_t>(b.num_tokens) * 2048u, shelf::bf16_t{0});
        return shelf::Status::make_ok();
    };

    setenv("SHELF_QWEN4_35B_MEGAKERNEL", "1", 1);
    std::vector<rt::ScheduledRequest> reqs;
    check(q35::execute_batch(ex, make_batch(seq.value(), reqs, {7}), stream).ok(),
          "oob test valid pre-step");
    check(ex.custom_decode_cache != nullptr, "oob test megakernel active");

    auto r_oob = q35::execute_batch(ex, make_batch(seq.value(), reqs, {static_cast<int32_t>(kVocab)}), stream);
    check(!r_oob.ok() && r_oob.status().message().find("status=3") != std::string::npos,
          "token_id == vocab_size returns GPU INVALID_BINDING (status=3) instead of OOB read");
    std::printf("[oob_token] token=%u status=%s\n", kVocab, r_oob.status().message().c_str());

    // Rev3 #5: negative token_id = -1 must hit GPU INVALID_BINDING (status=3) on a FRESH healthy sequence.
    auto seq_neg = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
    check(seq_neg.ok(), "oob token fresh seq_neg");
    if (seq_neg.ok()) {
        auto r_neg = q35::execute_batch(ex, make_batch(seq_neg.value(), reqs, {-1}), stream);
        check(!r_neg.ok() && r_neg.status().message().find("status=3") != std::string::npos,
              "negative token_id=-1 reaches GPU and returns INVALID_BINDING (status=3)");
        std::printf("[neg_token] token=-1 status=%s\n", r_neg.status().message().c_str());
        (void)st::release_paged_sequence_state(seq_neg.value(), stream);
    }

    // complete_batch poisons seq/seq_neg on error; create another fresh sequence on the SAME Executor + dev_ctrl
    // to prove the ctrl barrier epoch remained uncorrupted across both OOB early-return paths.
    auto seq2 = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
    check(seq2.ok(), "oob test recovery seq2");
    if (seq2.ok()) {
        auto r_after = q35::execute_batch(ex, make_batch(seq2.value(), reqs, {19}), stream);
        if (!r_after.ok()) {
            std::fprintf(stderr, "post-oob decode failed: %s\n", r_after.status().message().c_str());
        }
        check(r_after.ok(), "valid decode succeeds cleanly after OOB error return");
        if (r_after.ok()) {
            std::vector<float> logits(kVocab, 0.0f);
            check(hipMemcpy(logits.data(), r_after.value().logits.data(),
                            kVocab * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                  "copy post-oob logits");
            bool all_finite = true;
            for (float v : logits) {
                if (!std::isfinite(v)) { all_finite = false; break; }
            }
            check(all_finite, "post-oob decode logits finite");
        }
        (void)st::release_paged_sequence_state(seq2.value(), stream);
    }

    (void)st::release_paged_sequence_state(seq.value(), stream);
    check(q35::executor_shutdown(ex).ok(), "oob executor_shutdown");
    unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
}

}
