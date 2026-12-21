#include "fixture.h"

namespace qwen4_megakernel_test {

void test_contract_fallbacks_result_and_vram_cleanup(hipStream_t stream) {
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kMaxSeq = 128u;
    constexpr uint32_t kQsaTokens = 16u;
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kPages = kMaxSeq / kPageTokens;
    const auto cfg = make_qwen4_35b_synthetic_config(kVocab);

    auto arena_res = create_test_arena(0, 3072ull * 1024ull * 1024ull);
    check(arena_res.ok(), "contract test arena");
    if (!arena_res.ok()) return;
    shelf::gpu::GpuArena arena = arena_res.release();

    q4::Qwen4ExpRankWeights weights;
    std::mt19937 rng(777u);
    build_synthetic_weights(arena, cfg, 4u, false, weights, rng);

    auto lowered = shelf::qwen4::build_qwen4_direct_forward(
        cfg, weights, make_qwen4_direct_opts(kQsaTokens, 16u, 16u));
    check(lowered.ok(), "contract lower");
    if (!lowered.ok()) return;

    const auto gdn_layout = shelf::qwen4::make_gdn_state_layout(cfg);
    auto slots = st::SequenceSlotPool::create(arena, 4u, kPages);
    auto gdn = st::GdnStatePool::create(arena, 4u, gdn_layout);
    auto kv = st::PagedKVPool::create(arena, kPages, kPageTokens, 10u, 2u, 256u,
                                      shelf::kernel::KVCacheDType::BF16, {});
    auto seq = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
    check(seq.ok(), "contract seq");

    q35::ExecutorModelInput input;
    input.model.geometry.hidden_size = cfg.hidden_size;
    input.model.geometry.vocab_size = cfg.vocab_size;
    input.model.geometry.num_layers = static_cast<std::uint32_t>(cfg.num_hidden_layers);
    input.model.embed_tokens = &weights.embed_tokens;
    input.uses_qsa_state = true;
    input.qsa_layers = 10u;
    input.qsa_head_dim = 128u;
    input.qsa_max_blocks = kQsaTokens / 4u;
    input.qsa_compress_ratio = 4u;
    input.uses_ple_conv_state = true;
    input.ple_conv_layers = 1u;
    input.ple_conv_channels = 4u * 2048u;

    q35::ExecutorConfig ec;
    apply_qwen4_config(ec, cfg, weights);
    apply_direct_build(input, ec, lowered.value());
    ec.max_batch_rows = 8u;
    ec.max_scheduled_requests = 1u;
    ec.max_scheduled_output_rows = 2u;
    ec.max_context_tokens = kQsaTokens;
    ec.external_hidden_input = true;
    ec.external_hidden_width = 2048u;

    auto ex_res = q35::create_executor(std::move(input), slots.value(), gdn.value(),
                                       kv.value(), arena, ec);
    check(ex_res.ok(), "contract create_executor");
    if (!ex_res.ok()) return;
    q35::Executor ex = ex_res.release();
    ex.external_input_preparer = [&](const rt::ScheduledBatch& b, std::vector<shelf::bf16_t>& out) {
        out.assign(static_cast<size_t>(b.num_tokens) * 2048u, shelf::bf16_t{0});
        return shelf::Status::make_ok();
    };

    size_t vram_free_before = 0u, vram_total = 0u;
    check(hipMemGetInfo(&vram_free_before, &vram_total) == hipSuccess, "hipMemGetInfo before");

    std::vector<rt::ScheduledRequest> reqs;
    const std::vector<int32_t> tok1{11};
    unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
    auto exec_r = q35::execute_batch(ex, make_batch(seq.value(), reqs, tok1), stream);
    check(exec_r.ok(), "contract decode step");
    check(ex.custom_decode_cache != nullptr,
          "executor owns custom_decode_cache after decode");

    size_t vram_free_active = 0u;
    check(hipMemGetInfo(&vram_free_active, &vram_total) == hipSuccess, "hipMemGetInfo active");
    check(vram_free_active < vram_free_before,
          "megakernel cache allocated device memory while executor alive");

    {
        rt::Program empty_prog{};
        shelf::execution::HostExecutionContext dctx{};
        dctx.role = rt::ExecutionRole::Decode;
        dctx.actual_rows = 1u;
        dctx.num_requests = 1u;
        dctx.num_decode_requests = 1u;
        dctx.model_state = ex.host_model_state;
        dctx.direct_model_state = ex.config.direct_forward.state.get();
        dctx.weights = ex.host_weight_slots.data();
        dctx.device_weights = ex.host_weight_table;
        dctx.weight_count = static_cast<uint32_t>(ex.host_weight_slots.size());
        dctx.parameters = ex.host_parameter_table;
        dctx.parameter_count = static_cast<uint32_t>(ex.host_parameter_slots.size());
        dctx.host_parameters = ex.host_parameter_slots.data();
        dctx.host_parameter_count = static_cast<uint32_t>(ex.host_parameter_slots.size());
        dctx.row_positions = ex.batch_context_storage.row_positions.data<uint32_t>();
        dctx.rope_inv_freq = ex.rope_inv_freq.data<double>();
        dctx.rope_table_stride = ex.rope_table_stride;
        dctx.rope_table_count = ex.rope_table_count;
        dctx.row_sequence_slots = ex.batch_context_storage.row_sequence_slots.data<uint32_t>();
        dctx.external_input_count = ex.config.direct_forward.plan_spec.external_input_count;
        dctx.external_output_count = ex.config.direct_forward.plan_spec.external_output_count;
        dctx.external_input_storage[0] = ex.input_ids.data<void>();
        dctx.external_input_storage[1] = ex.input_hidden.data<void>();
        dctx.external_inputs = dctx.external_input_storage;
        dctx.external_output_storage[0] = ex.output_hidden.data<void>();
        dctx.external_output_storage[1] = ex.logits.data<void>();
        dctx.external_output_storage[2] = ex.sampled_tokens.data<void>();
        dctx.external_output_storage[3] = ex.token_hidden.data<void>();
        dctx.external_outputs = dctx.external_output_storage;
        dctx.error_word = ex.execution_status.data<uint32_t>();
        dctx.batch_context = ex.batch_context;
        dctx.workspace = ex.execution_workspace.data<uint8_t>();
        dctx.workspace_bytes = ex.execution_workspace.allocation_bytes();
        dctx.custom_decode_cache = &ex.custom_decode_cache;

        {
            auto scratch_ctx = dctx;
            const auto fingerprint = [&] {
                return shelf::qwen4::qwen4_35b_megakernel_program_fingerprint(empty_prog, scratch_ctx);
            };
            const uint64_t fallback = fingerprint();
            constexpr uint32_t required = shelf::kernel::kQwen4_35bVerifyTotalFixedScratchBytes;
            const auto base = reinterpret_cast<uintptr_t>(scratch_ctx.workspace);
            uint8_t* aligned = scratch_ctx.workspace + ((uintptr_t{0} - base) & 255u) + 256u;
            scratch_ctx.decode_attn_partials = aligned;
            scratch_ctx.decode_attn_partial_bytes = required;
            const uint64_t reused = fingerprint();
            check(reused != fallback, "aligned verify scratch participates in fingerprint");
            scratch_ctx.decode_attn_partials -= 128u;
            scratch_ctx.decode_attn_partial_bytes += 128u;
            check(fingerprint() == reused, "128B shifted scratch reuses aligned inner region");
            --scratch_ctx.decode_attn_partial_bytes;
            check(fingerprint() == fallback, "1B short scratch excluded after alignment");
        }

        auto missing_bound = shelf::qwen4::try_qwen4_35b_megakernel(empty_prog, dctx, stream);
        check(!missing_bound.ok() && missing_bound.status().code() == shelf::Status::Code::invalid_state,
              "reject unbound visible length exceeding QSA pool");
        dctx.spec.max_visible_tokens = kQsaTokens + 1u;
        auto too_long = shelf::qwen4::try_qwen4_35b_megakernel(empty_prog, dctx, stream);
        check(!too_long.ok() && too_long.status().code() == shelf::Status::Code::invalid_state,
              "reject visible length exceeding QSA pool by 1 token");
        dctx.spec.max_visible_tokens = kQsaTokens;
        auto direct_res = shelf::qwen4::try_qwen4_35b_megakernel(empty_prog, dctx, stream);
        check(direct_res.ok() && direct_res.value(),
              "try_qwen4_35b_megakernel direct returns Result<bool>{ok=true, val=true}");
        check(hipStreamSynchronize(stream) == hipSuccess, "sync after direct try_qwen4_35b_megakernel");

        auto mut_weights = ex.host_weight_slots;
        dctx.weights = mut_weights.data();
        mut_weights[0].vocab_sharded = true;
        auto r_sharded = shelf::qwen4::try_qwen4_35b_megakernel(empty_prog, dctx, stream);
        check(r_sharded.ok() && !r_sharded.value(), "vocab_sharded=true rejected");
        mut_weights[0].vocab_sharded = false;
        mut_weights[0].vocab_offset = 16u;
        auto r_voff = shelf::qwen4::try_qwen4_35b_megakernel(empty_prog, dctx, stream);
        check(r_voff.ok() && !r_voff.value(), "vocab_offset!=0 rejected");
        dctx.weights = ex.host_weight_slots.data();

        {
            auto int8_weights = ex.host_weight_slots;
            const void* embed_ptr = int8_weights[0].payload.bf16.data;
            int8_weights[0].format = shelf::quantization::WeightFormat::Int8W32;
            int8_weights[0].compute = shelf::quantization::ComputePolicy::Default;
            int8_weights[0].payload = {};
            int8_weights[0].payload.block.codes = embed_ptr;
            int8_weights[0].payload.block.scales = embed_ptr;
            int8_weights[0].k_padded = shelf::kernel::kQwen4_35bHidden;
            int8_weights[0].payload.block.codes_row_stride_bytes = shelf::kernel::kQwen4_35bHidden;
            int8_weights[0].payload.block.scale_row_stride_bytes = (shelf::kernel::kQwen4_35bHidden >> 5u) * 2u;
            int8_weights[0].payload.block.weight_scale_group = 32u;
            dctx.weights = int8_weights.data();
            const uint64_t fp_valid = shelf::qwen4::qwen4_35b_megakernel_program_fingerprint(empty_prog, dctx);
            check(shelf::qwen4::qwen4_35b_megakernel_graph_compatible(empty_prog, dctx, fp_valid),
                  "Int8W32 embed_tokens accepted by graph_compatible");
            auto r_i8 = shelf::qwen4::try_qwen4_35b_megakernel(empty_prog, dctx, stream);
            check(r_i8.ok() && r_i8.value(), "Int8W32 embed_tokens runs in megakernel");
            check(hipStreamSynchronize(stream) == hipSuccess, "sync after Int8W32 embed eligibility test");

            auto expect_i8_reject = [&](auto mutator, const char* msg) {
                auto bad_weights = int8_weights;
                mutator(bad_weights[0]);
                dctx.weights = bad_weights.data();
                const uint64_t bad_fp =
                    shelf::qwen4::qwen4_35b_megakernel_program_fingerprint(empty_prog, dctx);
                check(!shelf::qwen4::qwen4_35b_megakernel_graph_compatible(
                          empty_prog, dctx, bad_fp),
                      msg);
                auto bad_r = shelf::qwen4::try_qwen4_35b_megakernel(empty_prog, dctx, stream);
                check(bad_r.ok() && !bad_r.value(), msg);
            };
            expect_i8_reject([](auto& s) { s.payload.block.codes = nullptr; }, "Int8W32 null codes rejected");
            expect_i8_reject([](auto& s) { s.payload.block.scales = nullptr; }, "Int8W32 null scales rejected");
            expect_i8_reject([](auto& s) { s.k_padded = 1024u; }, "Int8W32 bad k_padded rejected");
            expect_i8_reject([](auto& s) { s.payload.block.codes_row_stride_bytes = shelf::kernel::kQwen4_35bHidden * 2u; },
                             "Int8W32 bad codes_row_stride_bytes rejected");
            expect_i8_reject([](auto& s) { s.payload.block.scale_row_stride_bytes = 64u; },
                             "Int8W32 bad scale_row_stride_bytes rejected");
            expect_i8_reject([](auto& s) { s.payload.block.weight_scale_group = 64u; },
                             "Int8W32 bad weight_scale_group rejected");
            expect_i8_reject([](auto& s) { s.vocab_sharded = true; },
                             "Int8W32 vocab_sharded rejected");
            expect_i8_reject([](auto& s) { s.vocab_offset = 128u; },
                             "Int8W32 vocab_offset rejected");
            expect_i8_reject([](auto& s) { s.payload.block.preshuffled = true; },
                             "Int8W32 preshuffled rejected");
            expect_i8_reject(
                [](auto& s) {
                    s.format = shelf::quantization::WeightFormat::Fp8PerChannel;
                },
                "unsupported Fp8PerChannel embed_tokens rejected");
            void* short_codes = nullptr;
            void* short_scales = nullptr;
            check(check_allocation(hipMalloc(&short_codes, 1u), 1u), "alloc short Int8W32 codes");
            check(check_allocation(hipMalloc(&short_scales, 2u), 2u), "alloc short Int8W32 scales");
            if (short_codes != nullptr) {
                expect_i8_reject([&](auto& s) { s.payload.block.codes = short_codes; },
                                 "Int8W32 short codes buffer (1B) rejected");
                check(hipFree(short_codes) == hipSuccess, "free short Int8W32 codes");
            }
            if (short_scales != nullptr) {
                expect_i8_reject([&](auto& s) { s.payload.block.scales = short_scales; },
                                 "Int8W32 short scales buffer (2B) rejected");
                check(hipFree(short_scales) == hipSuccess, "free short Int8W32 scales");
            }
            dctx.weights = ex.host_weight_slots.data();
        }
    }

    {
        auto seq_g = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
        check(seq_g.ok(), "hip graph invalidation seq");
        if (seq_g.ok()) {
            unsetenv("SHELF_DISABLE_HIP_GRAPH");
            setenv("SHELF_QWEN4_35B_MEGAKERNEL", "1", 1);
            setenv("SHELF_QWEN35_PERF_STATS", "1", 1);
            check(q35::execute_batch(ex, make_batch(seq_g.value(), reqs, {21}), stream).ok(),
                  "graph test warmup step 1");
            check(q35::execute_batch(ex, make_batch(seq_g.value(), reqs, {22}), stream).ok(),
                  "graph test capture step 2");

            int captured_slot = -1;
            for (int si = 0; si < static_cast<int>(ex.graph_cache.size()); ++si) {
                if (ex.graph_cache[si].valid && ex.graph_cache[si].custom_program_active) {
                    captured_slot = si;
                    break;
                }
            }
#ifdef SHELF_HIP_GRAPH
            check(captured_slot >= 0 &&
                  ex.graph_cache[captured_slot].custom_program_fingerprint != 0u,
                  "B=1 decode captured megakernel HIP Graph with non-zero fingerprint");

            shelf::execution::perf_stats_reset();
            check(q35::execute_batch(ex, make_batch(seq_g.value(), reqs, {23}), stream).ok(),
                  "graph test replay step 3");
            check(shelf::execution::perf_stats_instance().physical_kernel_launches == 0u,
                  "step 3 replayed captured megakernel HIP Graph (0 program launches)");
#else
            check(captured_slot < 0, "SHELF_HIP_GRAPH=OFF does not capture HIP Graph");
            shelf::execution::perf_stats_reset();
            check(q35::execute_batch(ex, make_batch(seq_g.value(), reqs, {23}), stream).ok(),
                  "SHELF_HIP_GRAPH=OFF step 3 decode succeeds");
            check(shelf::execution::perf_stats_instance().physical_kernel_launches > 0u &&
                  shelf::execution::perf_stats_instance().physical_kernel_launches <= 8u,
                  "SHELF_HIP_GRAPH=OFF runs megakernel directly");
#endif
            auto& sequence = seq_g.value();
            for (uint32_t pos = sequence.position; pos + 1u < kQsaTokens; ++pos) {
                check(q35::execute_batch(ex, make_batch(sequence, reqs, {30}), stream).ok(),
                      "decode up to QSA pool boundary");
            }
            const std::vector<int32_t> candidates{31, 32};
            auto verify = make_batch(sequence, reqs, candidates);
            reqs[0].execution_class = rt::ExecutionClass::SPEC_VERIFY;
            reqs[0].sample = true;
            reqs[0].num_output_rows = 2u;
            verify.num_prefill_requests = 0u;
            verify.num_verify_requests = 1u;
            auto rejected_verify = q35::execute_batch(ex, verify, stream);
            check(!rejected_verify.ok() && rejected_verify.status().code() == shelf::Status::Code::invalid_state &&
                      sequence.position == kQsaTokens - 1u && sequence.is_usable(),
                  "verify exceeding QSA capacity rejected without advancing state");

            shelf::execution::perf_stats_reset();
            check(q35::execute_batch(ex, make_batch(sequence, reqs, {31}), stream).ok() &&
                      sequence.position == kQsaTokens,
                  "decode at exact QSA pool boundary succeeds");
#ifdef SHELF_HIP_GRAPH
            check(shelf::execution::perf_stats_instance().physical_kernel_launches == 0u,
                  "decode at QSA boundary replays captured graph");
#endif
            auto rejected_decode = q35::execute_batch(ex, make_batch(sequence, reqs, {32}), stream);
            check(!rejected_decode.ok() && rejected_decode.status().code() == shelf::Status::Code::invalid_state &&
                      sequence.position == kQsaTokens && sequence.is_usable(),
                  "decode exceeding QSA pool by 1 rejected without advancing state");
#ifdef SHELF_HIP_GRAPH
            {
                auto seq_std1 = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
                auto seq_std2 = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
                const size_t ws_bytes = ex.execution_workspace.allocation_bytes();
                auto ws_b_view = allocate_test_buffer(arena, ws_bytes, 256u);
                check(seq_std1.ok() && seq_std2.ok() && ws_b_view.ok() && ws_bytes > 0u,
                      "alloc second workspace for standard-path HIP Graph test");
                if (seq_std1.ok() && seq_std2.ok() && ws_b_view.ok() && ws_bytes > 0u) {
                    auto ws_b_res = shelf::gpu::Tensor::create<uint8_t>(
                        ws_b_view.value(), {ws_bytes}, {1u});
                    check(ws_b_res.ok(), "create ws_B tensor");
                    if (ws_b_res.ok()) {
                        shelf::gpu::Tensor ws_a = ex.execution_workspace;
                        shelf::gpu::Tensor ws_b = ws_b_res.value();
                        auto saved_preparer = std::move(ex.external_input_preparer);
                        ex.external_input_preparer = nullptr;
                        if (ex.input_hidden.data<void>() != nullptr) {
                            check(hipMemsetAsync(ex.input_hidden.data<void>(), 0,
                                                 ex.input_hidden.allocation_bytes(), stream) == hipSuccess,
                                  "zero input_hidden for std graph test");
                        }

                        for (auto& s : ex.graph_cache) {
                            if (s.valid) {
                                (void)hipGraphExecDestroy(s.exec);
                                s = q35::GraphCacheSlot{};
                            }
                        }

                        setenv("SHELF_QWEN4_35B_MEGAKERNEL", "0", 1);
                        check(q35::execute_batch(ex, make_batch(seq_std1.value(), reqs, {31}), stream).ok(),
                              "std graph warmup step 1");
                        check(q35::execute_batch(ex, make_batch(seq_std1.value(), reqs, {32}), stream).ok(),
                              "std graph capture step 2");

                        int std_slot = -1;
                        for (int si = 0; si < static_cast<int>(ex.graph_cache.size()); ++si) {
                            if (ex.graph_cache[si].valid && !ex.graph_cache[si].custom_program_active) {
                                std_slot = si;
                                break;
                            }
                        }
                        check(std_slot >= 0 &&
                              ex.graph_cache[std_slot].workspace_ptr == ws_a.data<void>() &&
                              ex.graph_cache[std_slot].workspace_bytes == ws_bytes,
                              "standard path captured HIP Graph tracking ws_A");

                        auto r_ref = q35::execute_batch(ex, make_batch(seq_std1.value(), reqs, {33}), stream);
                        check(r_ref.ok(), "std graph reference step 3 on ws_A");
                        std::vector<float> logits_ref(kVocab, 0.0f);
                        if (r_ref.ok()) {
                            check(hipMemcpy(logits_ref.data(), r_ref.value().logits.data(),
                                            kVocab * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                                  "copy std ws_A logits");
                        }

                        check(q35::execute_batch(ex, make_batch(seq_std2.value(), reqs, {31}), stream).ok(),
                              "std seq2 step 1");
                        check(q35::execute_batch(ex, make_batch(seq_std2.value(), reqs, {32}), stream).ok(),
                              "std seq2 step 2");

                        check(hipMemsetAsync(ws_a.data<void>(), 0, ws_bytes, stream) == hipSuccess, "zero ws_A");
                        check(hipMemsetAsync(ws_b.data<void>(), 0, ws_bytes, stream) == hipSuccess, "zero ws_B");
                        check(hipStreamSynchronize(stream) == hipSuccess, "sync zero workspaces");

                        ex.execution_workspace = ws_b;
                        auto r_swapped = q35::execute_batch(ex, make_batch(seq_std2.value(), reqs, {33}), stream);
                        check(r_swapped.ok(), "std step 3 after swapping execution_workspace to ws_B");
                        check(hipStreamSynchronize(stream) == hipSuccess, "sync after ws_B step 3");

                        std::vector<float> logits_b(kVocab, 0.0f);
                        if (r_swapped.ok()) {
                            check(hipMemcpy(logits_b.data(), r_swapped.value().logits.data(),
                                            kVocab * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                                  "copy std ws_B logits");
                            float max_diff = 0.0f;
                            for (size_t i = 0u; i < kVocab; ++i) {
                                max_diff = std::max(max_diff, std::fabs(logits_ref[i] - logits_b[i]));
                            }
                            check(max_diff < 1e-4f, "std ws_B logits match ws_A reference");
                        }

                        check(q35::execute_batch(ex, make_batch(seq_std2.value(), reqs, {34}), stream).ok(),
                              "std step 4 on ws_B captures");
                        shelf::execution::perf_stats_reset();
                        check(q35::execute_batch(ex, make_batch(seq_std2.value(), reqs, {35}), stream).ok(),
                              "std step 5 on ws_B replays");
                        check(hipStreamSynchronize(stream) == hipSuccess, "sync after ws_B step 5");

                        check(std_slot >= 0 &&
                              ex.graph_cache[std_slot].valid &&
                              !ex.graph_cache[std_slot].custom_program_active &&
                              ex.graph_cache[std_slot].workspace_ptr == ws_b.data<void>() &&
                              ex.graph_cache[std_slot].workspace_bytes == ws_bytes,
                              "std graph cache invalidated old ws_A and recaptured tracking ws_B");
                        check(shelf::execution::perf_stats_instance().physical_kernel_launches == 0u,
                              "std step 5 replayed newly captured ws_B graph");

                        std::vector<uint8_t> host_ws_a(ws_bytes, 0xffu);
                        std::vector<uint8_t> host_ws_b(ws_bytes, 0u);
                        check(hipMemcpy(host_ws_a.data(), ws_a.data<void>(), ws_bytes, hipMemcpyDeviceToHost) == hipSuccess,
                              "read back ws_A");
                        check(hipMemcpy(host_ws_b.data(), ws_b.data<void>(), ws_bytes, hipMemcpyDeviceToHost) == hipSuccess,
                              "read back ws_B");
                        const bool ws_a_still_zero = std::all_of(host_ws_a.begin(), host_ws_a.end(),
                                                                 [](uint8_t b) { return b == 0u; });
                        const bool ws_b_written = std::any_of(host_ws_b.begin(), host_ws_b.end(),
                                                              [](uint8_t b) { return b != 0u; });
                        check(ws_a_still_zero, "old workspace ws_A untouched after swap");
                        check(ws_b_written, "new workspace ws_B written after swap");

                        ex.execution_workspace = ws_a;
                        ex.external_input_preparer = std::move(saved_preparer);
                    }
                }
                if (seq_std1.ok()) (void)st::release_paged_sequence_state(seq_std1.value(), stream);
                if (seq_std2.ok()) (void)st::release_paged_sequence_state(seq_std2.value(), stream);
            }
#endif
            unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
            unsetenv("SHELF_QWEN35_PERF_STATS");
            (void)st::release_paged_sequence_state(seq_g.value(), stream);
        }
    }

    check(shelf::qwen4::destroy_qwen4_35b_megakernel_cache(nullptr).ok(),
          "destroy_qwen4_35b_megakernel_cache(nullptr) returns ok");

    (void)st::release_paged_sequence_state(seq.value(), stream);
    size_t vram_free_pre_shutdown = 0u;
    check(hipMemGetInfo(&vram_free_pre_shutdown, &vram_total) == hipSuccess, "hipMemGetInfo pre-shutdown");
    check(ex.custom_decode_cache != nullptr,
          "cache still attached after rejected fallback checks");
    check(q35::executor_shutdown(ex).ok(), "contract executor_shutdown");
    check(ex.custom_decode_cache == nullptr,
          "executor_shutdown clears custom_decode_cache");

    size_t vram_free_after = 0u;
    check(hipMemGetInfo(&vram_free_after, &vram_total) == hipSuccess, "hipMemGetInfo after");
    std::printf("[vram] before=%.2f MiB active=%.2f MiB pre_shutdown=%.2f MiB after=%.2f MiB\n",
                double(vram_free_before) / (1024.0 * 1024.0),
                double(vram_free_active) / (1024.0 * 1024.0),
                double(vram_free_pre_shutdown) / (1024.0 * 1024.0),
                double(vram_free_after) / (1024.0 * 1024.0));
    check(vram_free_after >= vram_free_pre_shutdown,
          "executor_shutdown does not leak megakernel GPU cache allocations");
}

}
