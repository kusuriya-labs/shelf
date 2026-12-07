#include "fixture.h"

namespace qwen4_megakernel_test {

void test_int8_w32_embed_tokens_megakernel(hipStream_t stream) {
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kMaxSeq = 128u;
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kPages = kMaxSeq / kPageTokens;
    const auto cfg = make_qwen4_35b_synthetic_config(kVocab);

    auto arena_res = shelf::gpu::GpuArena::create(0, 3072ull * 1024ull * 1024ull);
    check(arena_res.ok(), "int8_w32 fallback arena");
    if (!arena_res.ok()) return;
    shelf::gpu::GpuArena arena = arena_res.release();

    q4::Qwen4ExpRankWeights weights;
    std::mt19937 rng(2026u);
    build_synthetic_weights(arena, cfg, 4u, false, weights, rng);
    weights.embed_tokens = make_int8_w32_matrix_gpu(arena, kVocab, cfg.hidden_size, rng);

    shelf::qwen4::Qwen4LowerOptions lopts;
    lopts.max_context_tokens = kMaxSeq;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, weights, lopts);
    check(lowered.ok(), "int8_w32 fallback lower");
    if (!lowered.ok()) return;

    const auto gdn_layout = shelf::qwen35::make_qwen35_gdn_state_layout(cfg);
    auto run_once = [&](bool mega_env, std::vector<float>& logits_out, uint64_t& launches_out) {
        setenv("SHELF_QWEN4_35B_MEGAKERNEL", mega_env ? "1" : "0", 1);
        setenv("SHELF_QWEN35_PERF_STATS", "1", 1);
        auto slots = st::SequenceSlotPool::create(arena, 2u, kPages);
        auto gdn = st::GdnStatePool::create(arena, 2u, gdn_layout);
        auto kv = st::PagedKVPool::create(arena, kPages, kPageTokens, 10u, 2u, 256u,
                                          shelf::kernel::KVCacheDType::BF16, {});
        auto seq = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
        check(seq.ok(), "int8_w32 fallback seq");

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
        if (!ex_res.ok()) {
            std::fprintf(stderr, "int8_w32 create_executor err: %s\n", ex_res.status().message().c_str());
        }
        check(ex_res.ok(), "int8_w32 create_executor");
        if (!ex_res.ok()) return;
        q35::Executor ex = ex_res.release();
        ex.external_input_preparer = [&](const rt::ScheduledBatch& b, std::vector<shelf::bf16_t>& out) {
            out.assign(static_cast<size_t>(b.num_tokens) * 2048u, shelf::bf16_t{0});
            return shelf::Status::make_ok();
        };

        std::vector<rt::ScheduledRequest> reqs;
        check(q35::execute_batch(ex, make_batch(seq.value(), reqs, {11, 27, 45, 89}), stream).ok(),
              "int8_w32 prefill");
        shelf::execution::perf_stats_reset();
        auto dr = q35::execute_batch(ex, make_batch(seq.value(), reqs, {105}), stream);
        check(dr.ok(), "int8_w32 B=1 decode");
        check(hipStreamSynchronize(stream) == hipSuccess, "int8_w32 sync");
        launches_out = shelf::execution::perf_stats_instance().physical_kernel_launches;
        if (dr.ok()) {
            logits_out.resize(kVocab);
            check(hipMemcpy(logits_out.data(), dr.value().logits.data(),
                            kVocab * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                  "int8_w32 copy logits");
        }
        (void)st::release_paged_sequence_state(seq.value(), stream);
        (void)q35::executor_shutdown(ex);
    };

    std::vector<float> ref_l, mega_l;
    uint64_t ref_launches = 0u, mega_launches = 0u;
    run_once(false, ref_l, ref_launches);
    run_once(true, mega_l, mega_launches);
    check(ref_launches > 500u, "Int8W32 standard path uses >500 launches");
    check(mega_launches <= 8u && mega_launches > 0u,
          "Int8W32 embed_tokens executes inside megakernel (launches <= 8)");
    check(ref_l.size() == kVocab && mega_l.size() == kVocab, "Int8W32 logits size");
    if (ref_l.size() == kVocab && mega_l.size() == kVocab) {
        double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
        uint32_t arg_ref = 0u, arg_mega = 0u;
        bool finite = true;
        for (size_t i = 0u; i < kVocab; ++i) {
            if (!std::isfinite(ref_l[i]) || !std::isfinite(mega_l[i])) finite = false;
            dot += double(ref_l[i]) * double(mega_l[i]);
            na += double(ref_l[i]) * double(ref_l[i]);
            nb += double(mega_l[i]) * double(mega_l[i]);
            max_abs = std::max(max_abs, std::abs(double(ref_l[i]) - double(mega_l[i])));
            if (ref_l[i] > ref_l[arg_ref]) arg_ref = static_cast<uint32_t>(i);
            if (mega_l[i] > mega_l[arg_mega]) arg_mega = static_cast<uint32_t>(i);
        }
        const double cos_sim = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
        std::printf("[Int8W32 embed] ref_launches=%llu mega_launches=%llu cos=%.8f max_abs=%.6f top1=(%u,%u)\n",
                    static_cast<unsigned long long>(ref_launches),
                    static_cast<unsigned long long>(mega_launches), cos_sim, max_abs, arg_ref, arg_mega);
        check(finite && cos_sim >= 0.9998 && max_abs <= 0.02 && arg_ref == arg_mega,
              "Int8W32 embed_tokens megakernel matches standard path (cos >= 0.9998, top1 match)");
    }
    unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
    unsetenv("SHELF_QWEN35_PERF_STATS");
}

void apply_hybrid_hc_bf16_int8_w32_weights(
    shelf::gpu::GpuArena& arena,
    const shelf::qwen4::Qwen4TextConfig& cfg,
    q4::Qwen4ExpRankWeights& weights,
    std::mt19937& rng,
    float bf16_scale) {
    const uint32_t W = cfg.hc_count * cfg.hidden_size;
    const uint32_t L = cfg.hc_lowrank;
    const auto hc_bf_dn = make_bf16_matrix_gpu(arena, L, W, rng, bf16_scale);
    const auto hc_bf_up = make_bf16_matrix_gpu(arena, W, L, rng, bf16_scale);
    auto make_scaled_int8_w32 = [&](uint32_t rows, uint32_t cols) {
        shelf::weights::MatrixWeight w;
        w.quant_spec = shelf::quantization::QuantSpecId::BF16_V1;
        w.compute_spec = shelf::quantization::ComputeSpecId::BF16_F32_BF16;
        w.encoding = shelf::weights::MatrixEncoding::Int8W32;
        w.preshuffled = false;
        w.rows = rows;
        w.cols = cols;
        w.k_padded = cols;
        w.experts = 1u;
        w.codes_row_stride_bytes = cols;
        w.scale_row_stride_bytes = (cols / 32u) * sizeof(uint16_t);
        std::vector<uint8_t> codes_host(static_cast<size_t>(rows) * cols);
        std::vector<uint16_t> scales_host(static_cast<size_t>(rows) * (cols / 32u));
        constexpr uint16_t kGroupScales[6] = {0x0C00u, 0x0E00u, 0x1000u, 0x1200u, 0x1400u, 0x1600u};
        for (uint8_t& c : codes_host) c = static_cast<uint8_t>(static_cast<int8_t>(int32_t(rng() % 201u) - 100));
        for (size_t idx = 0u; idx < scales_host.size(); ++idx) {
            scales_host[idx] = kGroupScales[(idx + rng()) % 6u];
        }
        w.codes = upload_tensor<uint8_t>(arena, {rows, cols}, codes_host).release();
        w.scales = upload_tensor<uint16_t>(arena, {rows, cols / 32u}, scales_host).release();
        return w;
    };
    const auto hc_i8_dn = make_scaled_int8_w32(L, W);
    const auto hc_i8_up = make_scaled_int8_w32(W, L);
    for (uint32_t li = 0u; li < 40u; ++li) {
        const auto& dn = (li < 20u) ? hc_bf_dn : hc_i8_dn;
        const auto& up = (li < 20u) ? hc_bf_up : hc_i8_up;
        weights.layers[li].attn_hyper_connection.input_mix_down = dn;
        weights.layers[li].attn_hyper_connection.input_mix_up = up;
        weights.layers[li].mlp_hyper_connection.input_mix_down = dn;
        weights.layers[li].mlp_hyper_connection.input_mix_up = up;
    }
    weights.mixer.input_mix_down = hc_i8_dn;
    weights.mixer.input_mix_up = hc_i8_up;
}

void test_hybrid_hc_bf16_int8_w32_megakernel(hipStream_t stream) {
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kMaxSeq = 128u;
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kPages = kMaxSeq / kPageTokens;
    const auto cfg = make_qwen4_35b_synthetic_config(kVocab);

    auto arena_res = shelf::gpu::GpuArena::create(0, 3072ull * 1024ull * 1024ull);
    check(arena_res.ok(), "hybrid hc arena");
    if (!arena_res.ok()) return;
    shelf::gpu::GpuArena arena = arena_res.release();

    q4::Qwen4ExpRankWeights weights;
    std::mt19937 rng(777u);
    build_synthetic_weights(arena, cfg, 4u, false, weights, rng);
    apply_hybrid_hc_bf16_int8_w32_weights(arena, cfg, weights, rng);

    shelf::qwen4::Qwen4LowerOptions lopts;
    lopts.max_context_tokens = kMaxSeq;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, weights, lopts);
    check(lowered.ok(), "hybrid hc lower");
    if (!lowered.ok()) return;

    const auto gdn_layout = shelf::qwen35::make_qwen35_gdn_state_layout(cfg);
    auto run_once = [&](bool mega_env, std::vector<std::vector<float>>& logits_steps,
                        uint64_t& launches_out, uint64_t& fallbacks_out) {
        setenv("SHELF_QWEN4_35B_MEGAKERNEL", mega_env ? "1" : "0", 1);
        setenv("SHELF_QWEN35_PERF_STATS", "1", 1);
        auto slots = st::SequenceSlotPool::create(arena, 2u, kPages);
        auto gdn = st::GdnStatePool::create(arena, 2u, gdn_layout);
        auto kv = st::PagedKVPool::create(arena, kPages, kPageTokens, 10u, 2u, 256u,
                                          shelf::kernel::KVCacheDType::BF16, {});
        auto seq = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
        check(seq.ok(), "hybrid hc seq");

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
        check(ex_res.ok(), "hybrid hc create_executor");
        if (!ex_res.ok()) return;
        q35::Executor ex = ex_res.release();
        ex.external_input_preparer = [&](const rt::ScheduledBatch& b, std::vector<shelf::bf16_t>& out) {
            out.resize(static_cast<size_t>(b.num_tokens) * 2048u);
            for (uint32_t r = 0u; r < b.num_tokens; ++r) {
                const int32_t tok = b.token_ids[r];
                for (uint32_t c = 0u; c < 2048u; ++c) {
                    const float v = 0.01f * std::sin(0.011f * float((tok * 13 + c) % 251));
                    out[static_cast<size_t>(r) * 2048u + c] = shelf::bf16_t{shelf::f32_to_bf16_rne(v)};
                }
            }
            return shelf::Status::make_ok();
        };

        std::vector<rt::ScheduledRequest> reqs;
        check(q35::execute_batch(ex, make_batch(seq.value(), reqs, {11, 27, 45, 89}), stream).ok(),
              "hybrid hc prefill");
        logits_steps.resize(4u);
        launches_out = 0u;
        fallbacks_out = 0u;
        for (uint32_t s = 0u; s < 4u; ++s) {
            shelf::execution::perf_stats_reset();
            auto dr = q35::execute_batch(ex, make_batch(seq.value(), reqs, {static_cast<int32_t>(105 + s)}), stream);
            check(dr.ok(), "hybrid hc B=1 decode");
            check(hipStreamSynchronize(stream) == hipSuccess, "hybrid hc sync");
            const auto& ps = shelf::execution::perf_stats_instance();
            if (s == 0u) launches_out = ps.physical_kernel_launches;
            const uint32_t samp_slot = shelf::execution::kernel_slot(shelf::runtime::KernelId::SAMPLING);
            const uint64_t samp_fb = (samp_slot < shelf::execution::kKernelIdCount) ? ps.kernels[samp_slot].fallback : 0u;
            fallbacks_out += (ps.correctness_fallbacks - samp_fb);
            if (dr.ok()) {
                logits_steps[s].resize(kVocab);
                check(hipMemcpy(logits_steps[s].data(), dr.value().logits.data(),
                                kVocab * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                      "hybrid hc copy logits");
            }
        }
        (void)st::release_paged_sequence_state(seq.value(), stream);
        (void)q35::executor_shutdown(ex);
    };

    std::vector<std::vector<float>> ref_steps, mega_steps;
    uint64_t ref_launches = 0u, mega_launches = 0u, ref_fb = 0u, mega_fb = 0u;
    run_once(false, ref_steps, ref_launches, ref_fb);
    run_once(true, mega_steps, mega_launches, mega_fb);
    check(ref_launches > 500u, "hybrid hc m0 uses standard dispatch");
    check(mega_launches > 0u && mega_launches <= 8u, "hybrid hc m1 runs inside megakernel");
    check(ref_fb == 0u && mega_fb == 0u, "hybrid hc zero correctness fallbacks");
    for (uint32_t s = 0u; s < 4u; ++s) {
        if (ref_steps[s].size() != kVocab || mega_steps[s].size() != kVocab) continue;
        double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
        uint32_t arg_ref = 0u, arg_mega = 0u;
        bool finite = true;
        for (size_t i = 0u; i < kVocab; ++i) {
            if (!std::isfinite(ref_steps[s][i]) || !std::isfinite(mega_steps[s][i])) finite = false;
            dot += double(ref_steps[s][i]) * double(mega_steps[s][i]);
            na += double(ref_steps[s][i]) * double(ref_steps[s][i]);
            nb += double(mega_steps[s][i]) * double(mega_steps[s][i]);
            max_abs = std::max(max_abs, std::abs(double(ref_steps[s][i]) - double(mega_steps[s][i])));
            if (ref_steps[s][i] > ref_steps[s][arg_ref]) arg_ref = static_cast<uint32_t>(i);
            if (mega_steps[s][i] > mega_steps[s][arg_mega]) arg_mega = static_cast<uint32_t>(i);
        }
        const double cos_sim = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
        std::printf("[hybrid HC step=%u] ref_launches=%llu mega_launches=%llu fb=(%llu,%llu) cos=%.8f max_abs=%.6f top1=(%u,%u)\n",
                    s,
                    static_cast<unsigned long long>(ref_launches),
                    static_cast<unsigned long long>(mega_launches),
                    static_cast<unsigned long long>(ref_fb),
                    static_cast<unsigned long long>(mega_fb),
                    cos_sim, max_abs, arg_ref, arg_mega);
        check(finite && cos_sim >= 0.9995 && max_abs <= 0.02 && arg_ref == arg_mega,
              "hybrid HC megakernel matches m0 standard path");
    }
    unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
    unsetenv("SHELF_QWEN35_PERF_STATS");
}

}
