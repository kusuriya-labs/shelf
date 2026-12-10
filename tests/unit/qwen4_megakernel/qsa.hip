#include "fixture.h"

namespace qwen4_megakernel_test {

void test_qsa_long_context_rope_and_over_512_blocks(hipStream_t stream) {
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kMaxSeq = 2104u;       // Exactly 526 QSA blocks (> 512)
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kPages = (kMaxSeq + kPageTokens - 1u) / kPageTokens;  // 132 pages
    constexpr uint32_t kPrefillTokens = 2100u;  // 525 blocks > 512
    constexpr uint32_t kLongQsaPos = 1048572u;  // Actual row_positions ~1M (pooled start = 1048569)
    const auto cfg = make_qwen4_35b_synthetic_config(kVocab);

    auto arena_res = shelf::gpu::GpuArena::create(0, 2560ull * 1024ull * 1024ull);
    check(arena_res.ok(), "long-ctx >512 arena");
    if (!arena_res.ok()) return;
    shelf::gpu::GpuArena arena = arena_res.release();

    q4::Qwen4ExpRankWeights weights;
    std::mt19937 rng(5150u);
    build_synthetic_weights(arena, cfg, 4u, false, weights, rng);

    shelf::qwen4::Qwen4LowerOptions lopts;
    lopts.max_context_tokens = kMaxSeq;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, weights, lopts);
    check(lowered.ok(), "long-ctx >512 lower");
    if (!lowered.ok()) return;

    const auto gdn_layout = shelf::qwen35::make_qwen35_gdn_state_layout(cfg);

    auto run_long = [&](bool enable_mega, std::vector<float>& logits_e2e,
                        std::vector<float>& logits_1m,
                        std::vector<float>& block_525_1m,
                        std::vector<uint32_t>& mask_1m) {
        setenv("SHELF_QWEN4_35B_MEGAKERNEL", enable_mega ? "1" : "0", 1);
        auto run_arena_res = shelf::gpu::GpuArena::create(0, 1280ull * 1024ull * 1024ull);
        check(run_arena_res.ok(), "long-ctx >512 run arena");
        if (!run_arena_res.ok()) return;
        shelf::gpu::GpuArena run_arena = run_arena_res.release();

        auto slots = st::SequenceSlotPool::create(run_arena, 4u, kPages);
        auto gdn = st::GdnStatePool::create(run_arena, 4u, gdn_layout);
        auto kv = st::PagedKVPool::create(run_arena, kPages * 2u, kPageTokens, 10u, 2u, 256u,
                                          shelf::kernel::KVCacheDType::BF16, {});
        auto seq = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
        check(seq.ok(), "long-ctx >512 seq");

        q35::ExecutorModelInput input;
        input.model.geometry.hidden_size = cfg.hidden_size;
        input.model.geometry.vocab_size = cfg.vocab_size;
        input.model.geometry.num_layers = static_cast<std::uint32_t>(cfg.num_hidden_layers);
        input.model.embed_tokens = &weights.embed_tokens;
        input.lowered = lowered.value();
        input.uses_qsa_state = true;
        input.qsa_layers = 10u;
        input.qsa_head_dim = 128u;
        input.qsa_max_blocks = kMaxSeq / 4u;  // 526 blocks > 512
        input.qsa_compress_ratio = 4u;
        input.uses_ple_conv_state = true;
        input.ple_conv_layers = 1u;
        input.ple_conv_channels = 4u * 2048u;

        q35::ExecutorConfig ec;
        apply_qwen4_config(ec, cfg, weights);
        ec.max_batch_rows = 128u;
        ec.max_scheduled_requests = 1u;
        ec.max_scheduled_output_rows = 1u;
        ec.max_context_tokens = kMaxSeq;
        ec.external_hidden_input = true;
        ec.external_hidden_width = 2048u;

        auto ex_res = q35::create_executor(std::move(input), slots.value(), gdn.value(),
                                           kv.value(), run_arena, ec);
        check(ex_res.ok(), "long-ctx >512 create_executor");
        if (!ex_res.ok()) return;
        q35::Executor ex = ex_res.release();
        ex.external_input_preparer = [&](const rt::ScheduledBatch& b, std::vector<shelf::bf16_t>& out) {
            out.resize(static_cast<size_t>(b.num_tokens) * 2048u);
            for (uint32_t r = 0u; r < b.num_tokens; ++r) {
                const int32_t tok = b.token_ids[r];
                for (uint32_t c = 0u; c < 2048u; ++c) {
                    const float v = 0.01f * std::sin(0.017f * float((tok * 29 + c) % 257));
                    out[static_cast<size_t>(r) * 2048u + c] = shelf::bf16_t{shelf::f32_to_bf16_rne(v)};
                }
            }
            return shelf::Status::make_ok();
        };

        auto prefill_to_2103 = [&](st::PagedSequenceState& target_seq) -> bool {
            std::vector<rt::ScheduledRequest> reqs;
            for (uint32_t off = 0u; off < kPrefillTokens; off += 105u) {
                std::vector<int32_t> chunk(105u);
                for (uint32_t i = 0u; i < 105u; ++i) {
                    chunk[i] = static_cast<int32_t>((off + i * 13u + 7u) % (kVocab - 1u));
                }
                auto pr = q35::execute_batch(ex, make_batch(target_seq, reqs, chunk), stream);
                if (!pr.ok()) {
                    std::fprintf(stderr, "long-ctx prefill chunk off=%u failed: %s\n",
                                 off, pr.status().message().c_str());
                }
                check(pr.ok(), "long-ctx prefill chunk");
                if (!pr.ok()) return false;
            }
            // 3 decode tokens -> 2103 tokens (pool_count = 525, partial_count = 3) + 1-row staging populated.
            for (uint32_t s = 0u; s < 3u; ++s) {
                const std::vector<int32_t> tok{static_cast<int32_t>(300u + s * 11u)};
                auto dr = q35::execute_batch(ex, make_batch(target_seq, reqs, tok), stream);
                if (!dr.ok()) {
                    std::fprintf(stderr, "long-ctx pre-step decode s=%u failed: %s\n",
                                 s, dr.status().message().c_str());
                }
                check(dr.ok(), "long-ctx pre-step decode");
                if (!dr.ok()) return false;
            }
            return true;
        };

        // Part A: normal E2E decode crossing block 525 -> 526 (> 512 blocks).
        if (seq.ok() && prefill_to_2103(seq.value())) {
            std::vector<rt::ScheduledRequest> reqs;
            const std::vector<int32_t> tok{333};
            auto dr = q35::execute_batch(ex, make_batch(seq.value(), reqs, tok), stream);
            check(dr.ok(), "long-ctx E2E >512 block 526 decode");
            if (dr.ok()) {
                logits_e2e.resize(kVocab);
                check(hipMemcpy(logits_e2e.data(), dr.value().logits.data(),
                                kVocab * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                      "long-ctx E2E copy logits");
            }
        }
        if (seq.ok()) (void)st::release_paged_sequence_state(seq.value(), stream);

        // Part B: Direct actual row_positions = kLongQsaPos (1,048,572) through both standard path and megakernel,
        // comparing exact layer-39 QSA block_mask (512 selected of 526 blocks), pooled K[525] (start=1,048,569), and logits.
        auto seq_1m = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
        check(seq_1m.ok(), "long-ctx 1M seq");
        if (seq_1m.ok() && prefill_to_2103(seq_1m.value())) {
            const rt::Program* base_prog = ex.program_set.resolve(rt::RowBucket::R16);
            check(base_prog != nullptr, "long-ctx 1M resolved R16 program");
            if (base_prog != nullptr) {
                const uint32_t seq1m_slot = seq_1m.value().request_handle().slot;
                // Upload extended block_table up to pos 1,048,572 (65536 pages -> real pages 0..131, unused valid page for 132+ so paged_decode's valid-page guard never aborts while QSA mask still hides 526+).
                constexpr uint32_t kBt1mPages = 65536u;
                std::vector<uint32_t> host_bt(ex.host_model_state.block_table.block_table_stride);
                const uint32_t* bt_dev = ex.host_model_state.block_table.block_tables +
                    static_cast<size_t>(seq1m_slot) * ex.host_model_state.block_table.block_table_stride;
                check(hipMemcpy(host_bt.data(), bt_dev, host_bt.size() * sizeof(uint32_t),
                                hipMemcpyDeviceToHost) == hipSuccess,
                      "copy seq_1m block_table");
                const uint32_t num_kv_pages = kv.value().num_pages();
                std::vector<uint8_t> page_used(num_kv_pages, 0u);
                for (uint32_t p = 0u; p < host_bt.size(); ++p) {
                    if (host_bt[p] < num_kv_pages) page_used[host_bt[p]] = 1u;
                }
                uint32_t dummy_phys = num_kv_pages;
                for (uint32_t cand = 0u; cand < num_kv_pages; ++cand) {
                    if (page_used[cand] == 0u) {
                        dummy_phys = cand;
                        break;
                    }
                }
                check(dummy_phys < num_kv_pages, "found unused KV page for 1M block_table tail");
                std::vector<uint32_t> ext_bt(
                    static_cast<size_t>(ex.host_model_state.block_table.max_sequences) * kBt1mPages,
                    dummy_phys);
                for (uint32_t p = 0u; p < host_bt.size() && p < kBt1mPages; ++p) {
                    if (host_bt[p] < num_kv_pages) {
                        ext_bt[static_cast<size_t>(seq1m_slot) * kBt1mPages + p] = host_bt[p];
                    }
                }
                auto dev_bt_res = upload_tensor<uint32_t>(run_arena, {ext_bt.size()}, ext_bt);
                check(dev_bt_res.ok(), "upload extended 1M block_table");

                if (dev_bt_res.ok() && dummy_phys < num_kv_pages) {
                    const int32_t tok_1m_val = 333;
                    const uint32_t pos_1m_val = kLongQsaPos;
                    const uint32_t out_row_val = 0u;
                    check(hipMemcpy(ex.batch_context_storage.token_ids.data<int32_t>(),
                                    &tok_1m_val, sizeof(tok_1m_val), hipMemcpyHostToDevice) == hipSuccess,
                          "upload 1M batch token_id");
                    check(hipMemcpy(ex.batch_context_storage.row_positions.data<uint32_t>(),
                                    &pos_1m_val, sizeof(pos_1m_val), hipMemcpyHostToDevice) == hipSuccess,
                          "upload 1M batch row_position");
                    check(hipMemcpy(ex.batch_context_storage.row_sequence_slots.data<uint32_t>(),
                                    &seq1m_slot, sizeof(seq1m_slot), hipMemcpyHostToDevice) == hipSuccess,
                          "upload 1M batch row_sequence_slot");
                    check(hipMemcpy(ex.batch_context_storage.output_rows.data<uint32_t>(),
                                    &out_row_val, sizeof(out_row_val), hipMemcpyHostToDevice) == hipSuccess,
                          "upload 1M batch output_rows");

                    std::vector<shelf::bf16_t> host_ext_in(2048u);
                    for (uint32_t c = 0u; c < 2048u; ++c) {
                        const float v = 0.01f * std::sin(0.017f * float((333 * 29 + c) % 257));
                        host_ext_in[c] = shelf::bf16_t{shelf::f32_to_bf16_rne(v)};
                    }
                    check(hipMemcpy(ex.input_hidden.data<shelf::bf16_t>(), host_ext_in.data(),
                                    2048u * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess,
                          "upload 1M ple input hidden");

                    // Ensure 1-row DeviceRequestDescriptor carries visible sequence length = 2104 (526 blocks).
                    rt::DeviceRequestDescriptor req_desc{};
                    req_desc.request_handle = seq_1m.value().request_handle();
                    req_desc.row_begin = 0u;
                    req_desc.row_count = 1u;
                    req_desc.prefix_length = 2103u;
                    req_desc.sequence_length = 2104u;
                    req_desc.output_index = 0u;
                    req_desc.execution_class = rt::ExecutionClass::DECODE;
                    req_desc.compute_logits = 1u;
                    req_desc.output_count = 1u;
                    check(hipMemcpy(ex.batch_context_storage.requests.data<rt::DeviceRequestDescriptor>(),
                                    &req_desc, sizeof(req_desc), hipMemcpyHostToDevice) == hipSuccess,
                          "upload 1M device request descriptor");
                    check(ex.host_request_staging != nullptr, "1M host_request_staging ready");
                    if (ex.host_request_staging != nullptr) {
                        std::memcpy(ex.host_request_staging, &req_desc, sizeof(req_desc));
                    }
                    check(hipMemset(ex.execution_status.data<uint32_t>(), 0, sizeof(uint32_t)) == hipSuccess,
                          "zero execution status");

                    auto ws_base = ex.execution_workspace.data<uint8_t>();
                    const uint64_t ws_bytes = ex.execution_workspace.allocation_bytes();
                    const uint64_t scratch_off =
                        (static_cast<uint64_t>(base_prog->workspace.total_bytes) + 255ull) & ~255ull;
                    const uint64_t attn_off =
                        (scratch_off + 3145728ull * sizeof(float) + 255ull) & ~255ull;
                    const uint64_t score_bytes =
                        static_cast<uint64_t>(shelf::kernel::kQsaScoreRowTile) *
                        shelf::kernel::kQsaScoreBlockTile * sizeof(float);
                    const uint64_t state_bytes =
                        static_cast<uint64_t>(shelf::kernel::kQsaScoreRowTile) * 2u *
                        shelf::kernel::kQsaSelectMaxTopK * sizeof(float);
                    const uint64_t qsa_total = score_bytes + 2u * state_bytes;
                    const uint64_t qsa_base =
                        (attn_off + shelf::runtime::kDecodeAttnPartialBytes + 255ull) & ~255ull;
                    const uint64_t qsa_end = (qsa_base + qsa_total + 255ull) & ~255ull;
                    constexpr uint64_t kCtrlBytes = (sizeof(shelf::kernel::MoePersistentCtrl) + 255ull) & ~255ull;
                    const uint64_t ctrl_off = (ws_bytes - kCtrlBytes) & ~255ull;
                    const uint64_t exl3_wspace_end = ctrl_off;
                    const auto exl3 = rt::exl3_workspace_bytes(ec.max_batch_rows, ec.exl3_linear_shape);
                    const uint64_t exl3_xrot_bytes = exl3.xrot;
                    const uint64_t exl3_dense_bytes = exl3.dense;
                    const uint64_t exl3_accum_bytes = exl3.accum;

                    shelf::execution::HostExecutionContext dctx{};
                    dctx.role = rt::ExecutionRole::Decode;
                    dctx.actual_rows = 1u;
                    dctx.actual_outputs = 1u;
                    dctx.num_requests = 1u;
                    dctx.num_decode_requests = 1u;
                    dctx.model_state = ex.host_model_state;
                    dctx.model_state.block_table.block_tables = dev_bt_res.value().data<uint32_t>();
                    dctx.model_state.block_table.block_table_stride = kBt1mPages;
                    dctx.weights = ex.host_weight_slots.data();
                    dctx.device_weights = ex.host_weight_table;
                    dctx.weight_count = base_prog->weight_slot_count;
                    dctx.parameters = ex.host_parameter_table;
                    dctx.parameter_count = base_prog->parameter_slot_count;
                    dctx.host_parameters = ex.host_parameter_slots.data();
                    dctx.host_parameter_count = static_cast<uint32_t>(ex.host_parameter_slots.size());
                    dctx.row_positions = ex.batch_context_storage.row_positions.data<uint32_t>();
                    dctx.rope_positions = nullptr;
                    dctx.rope_inv_freq = ex.rope_inv_freq.data<double>();
                    dctx.rope_table_stride = ex.rope_table_stride;
                    dctx.rope_table_count = ex.rope_table_count;
                    dctx.row_sequence_slots = ex.batch_context_storage.row_sequence_slots.data<uint32_t>();
                    dctx.external_input_count = base_prog->external_input_count;
                    dctx.external_output_count = base_prog->external_output_count;
                    dctx.external_input_storage[0] = ex.batch_context_storage.token_ids.data<void>();
                    dctx.external_input_storage[1] = ex.input_hidden.data<void>();
                    dctx.external_inputs = dctx.external_input_storage;
                    dctx.external_output_storage[0] = ex.output_hidden.data<void>();
                    dctx.external_output_storage[1] = ex.logits.data<void>();
                    dctx.external_output_storage[2] = ex.sampled_tokens.data<void>();
                    dctx.external_output_storage[3] = ex.token_hidden.data<void>();
                    dctx.external_outputs = dctx.external_output_storage;
                    dctx.error_word = ex.execution_status.data<uint32_t>();
                    dctx.bucket_m = static_cast<uint32_t>(base_prog->row_bucket);
                    dctx.staging = ex.dispatch_staging;
                    dctx.staging_bytes = ex.dispatch_staging_bytes;
                    dctx.host_staging = ex.host_dispatch_staging;
                    dctx.staging_pool = &ex.staging_pool;
                    const size_t meta_idx = static_cast<size_t>(base_prog - &ex.program_set.programs[0]);
                    dctx.program_meta =
                        (meta_idx < ex.program_staging_meta.size())
                            ? &ex.program_staging_meta[meta_idx]
                            : nullptr;
                    dctx.batch_context = ex.batch_context;
                    dctx.staged_requests =
                        static_cast<const rt::DeviceRequestDescriptor*>(ex.host_request_staging);
                    dctx.staged_request_count = 1u;
                    dctx.device_requests = ex.batch_context_storage.requests.data<rt::DeviceRequestDescriptor>();
                    dctx.output_sampling_params =
                        ex.batch_context_storage.output_sampling_params.data<rt::DeviceSamplingParams>();
                    dctx.device_output_rows =
                        ex.batch_context_storage.output_rows.data<uint32_t>();
                    dctx.workspace = ws_base;
                    dctx.workspace_bytes = ws_bytes;
                    dctx.scratch = reinterpret_cast<float*>(ws_base + scratch_off);
                    dctx.scratch_floats = 3145728u;
                    dctx.decode_attn_partials = ws_base + attn_off;
                    dctx.decode_attn_partial_bytes = static_cast<uint32_t>(shelf::runtime::kDecodeAttnPartialBytes);
                    dctx.qsa_scores = reinterpret_cast<float*>(ws_base + qsa_base);
                    dctx.qsa_topk_scores = reinterpret_cast<float*>(
                        reinterpret_cast<uint8_t*>(dctx.qsa_scores) + score_bytes);
                    dctx.qsa_topk_indices = reinterpret_cast<int32_t*>(
                        reinterpret_cast<uint8_t*>(dctx.qsa_topk_scores) + state_bytes);
                    dctx.moe_persistent_ctrl = ws_base + ctrl_off;
                    dctx.moe_persistent_ctrl_bytes = kCtrlBytes;
                    if (qsa_end + exl3_xrot_bytes + exl3_dense_bytes + exl3_accum_bytes < exl3_wspace_end) {
                        dctx.exl3_xrot = ws_base + qsa_end;
                        dctx.exl3_xrot_bytes = static_cast<uint32_t>(exl3_xrot_bytes);
                        dctx.exl3_dense = ws_base + qsa_end + exl3_xrot_bytes;
                        dctx.exl3_dense_bytes = exl3_dense_bytes;
                        dctx.exl3_accum = ws_base + qsa_end + exl3_xrot_bytes + exl3_dense_bytes;
                        dctx.exl3_accum_bytes = exl3_accum_bytes;
                        dctx.exl3_rowsum = ws_base + qsa_end + exl3_xrot_bytes + exl3_dense_bytes + exl3_accum_bytes;
                        dctx.exl3_rowsum_bytes = exl3_wspace_end - (qsa_end + exl3_xrot_bytes + exl3_dense_bytes + exl3_accum_bytes);
                    }
                    dctx.spec.min_visible_tokens = 2104u;
                    dctx.spec.max_visible_tokens = 2104u;
                    dctx.custom_decode_cache = &ex.custom_decode_cache;

                    if (base_prog->plan_scratch_slot != rt::kNoWorkspace &&
                        base_prog->plan_scratch_slot < base_prog->workspace.ranges.size()) {
                        const auto& pr = base_prog->workspace.ranges[base_prog->plan_scratch_slot];
                        if (pr.offset + pr.bytes <= ws_bytes) {
                            check(hipMemsetAsync(ws_base + pr.offset, 0, pr.bytes, stream) == hipSuccess,
                                  "zero 1M plan scratch");
                        }
                    }

                    size_t last_qsa_sel = base_prog->dispatches.size();
                    for (size_t di = 0u; di < base_prog->dispatches.size(); ++di) {
                        if (base_prog->dispatches[di].kernel_id == rt::KernelId::QSA_SELECT) {
                            last_qsa_sel = di;
                        }
                    }
                    check(last_qsa_sel < base_prog->dispatches.size(), "found layer-39 QSA_SELECT");

                    constexpr size_t kMaskWords = (526u + 31u) / 32u;  // 17 words
                    constexpr size_t kMaskBytes = kMaskWords * sizeof(uint32_t);
                    mask_1m.assign(kMaskWords, 0u);

                    if (!enable_mega && last_qsa_sel < base_prog->dispatches.size()) {
                        auto st1 = shelf::execution::execute_program_range(
                            *base_prog, dctx, stream, 0u, last_qsa_sel + 1u);
                        if (!st1.ok()) {
                            std::fprintf(stderr, "std 1M prefix err: %s\n", st1.message().c_str());
                        }
                        check(st1.ok(), "std 1M prefix through layer-39 QSA_SELECT");
                        auto mask_val = shelf::execution::resolve_host_value(
                            *base_prog, rt::ValueId{base_prog->dispatches[last_qsa_sel].output_slots[0]}, dctx);
                        check(mask_val.ok() && mask_val.value().ptr != nullptr, "resolve std 1M mask");
                        if (mask_val.ok() && mask_val.value().ptr != nullptr) {
                            check(hipMemcpyAsync(mask_1m.data(), mask_val.value().ptr, kMaskBytes,
                                                 hipMemcpyDeviceToHost, stream) == hipSuccess,
                                  "copy std 1M mask");
                        }
                        auto st2 = shelf::execution::execute_program_range(
                            *base_prog, dctx, stream, last_qsa_sel + 1u, base_prog->dispatches.size());
                        if (!st2.ok()) {
                            std::fprintf(stderr, "std 1M tail err: %s\n", st2.message().c_str());
                        }
                        check(st2.ok(), "std 1M tail");
                    } else if (enable_mega) {
                        auto mres = shelf::qwen4::try_qwen4_35b_megakernel(*base_prog, dctx, stream);
                        if (!mres.ok()) {
                            std::fprintf(stderr, "mega 1M err: %s\n", mres.status().message().c_str());
                        } else if (!mres.value()) {
                            std::fprintf(stderr, "mega 1M returned false\n");
                        }
                        check(mres.ok() && mres.value(), "mega 1M direct run");
                        check(shelf::qwen4::copy_qwen4_35b_megakernel_last_block_mask(
                                  static_cast<const shelf::qwen4::Qwen4_35bMegakernelCache*>(ex.custom_decode_cache), mask_1m.data(), kMaskBytes, stream).ok(),
                              "copy mega 1M mask");
                    }
                    check(hipStreamSynchronize(stream) == hipSuccess, "sync 1M direct step");

                    uint32_t err_host = 0u;
                    check(hipMemcpy(&err_host, ex.execution_status.data<uint32_t>(), sizeof(uint32_t),
                                    hipMemcpyDeviceToHost) == hipSuccess,
                          "copy 1M status word");
                    check(err_host == 0u, "1M direct step error_word == COMPLETE");

                    logits_1m.resize(kVocab);
                    check(hipMemcpy(logits_1m.data(), ex.logits.data<float>(),
                                    kVocab * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                          "copy 1M logits");

                    const auto& qsa_view = ex.host_model_state.qsa;
                    block_525_1m.resize(10u * 128u);
                    if (qsa_view.index_dtype == shelf::state::QsaIndexDType::BF16) {
                        std::vector<uint16_t> raw_bf16(128u);
                        for (uint32_t l = 0u; l < 10u; ++l) {
                            const shelf::bf16_t* src = qsa_view.pooled_base +
                                static_cast<size_t>(seq1m_slot) * qsa_view.pooled_slot_stride +
                                static_cast<size_t>(l) * qsa_view.pooled_layer_stride +
                                static_cast<size_t>(525u) * 128u;
                            check(hipMemcpy(raw_bf16.data(), src,
                                            128u * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess,
                                  "copy 1M pooled block 525");
                            for (size_t d = 0u; d < 128u; ++d) {
                                block_525_1m[static_cast<size_t>(l) * 128u + d] =
                                    __bfloat162float(__ushort_as_bfloat16(raw_bf16[d]));
                            }
                        }
                    } else {
                        std::vector<int8_t> raw_i8(128u);
                        for (uint32_t l = 0u; l < 10u; ++l) {
                            const uint8_t* src = reinterpret_cast<const uint8_t*>(qsa_view.pooled_base) +
                                static_cast<size_t>(seq1m_slot) * qsa_view.pooled_slot_stride +
                                static_cast<size_t>(l) * qsa_view.pooled_layer_stride +
                                static_cast<size_t>(525u) * 128u;
                            const uint16_t* sc_src = qsa_view.pooled_scales_base +
                                static_cast<size_t>(seq1m_slot) * qsa_view.scale_slot_stride() +
                                static_cast<size_t>(l) * qsa_view.scale_layer_stride() +
                                525u;
                            uint16_t raw_sc = 0u;
                            check(hipMemcpy(raw_i8.data(), src, 128u, hipMemcpyDeviceToHost) == hipSuccess &&
                                  hipMemcpy(&raw_sc, sc_src, sizeof(uint16_t),
                                            hipMemcpyDeviceToHost) == hipSuccess,
                                  "copy 1M pooled block 525 int8");
                            const float sf = __half2float(__ushort_as_half(raw_sc));
                            for (size_t d = 0u; d < 128u; ++d) {
                                block_525_1m[static_cast<size_t>(l) * 128u + d] =
                                    static_cast<float>(raw_i8[d]) * sf;
                            }
                        }
                    }
                }
            }
        }

        if (seq_1m.ok()) (void)st::release_paged_sequence_state(seq_1m.value(), stream);
        check(q35::executor_shutdown(ex).ok(), "long-ctx executor_shutdown");
        unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
    };

    std::vector<float> ref_e2e, mega_e2e, ref_1m, mega_1m;
    std::vector<float> ref_pooled, mega_pooled;
    std::vector<uint32_t> ref_mask, mega_mask;
    run_long(false, ref_e2e, ref_1m, ref_pooled, ref_mask);
    run_long(true, mega_e2e, mega_1m, mega_pooled, mega_mask);

    check(ref_e2e.size() == kVocab && mega_e2e.size() == kVocab, "E2E >512 blocks logits size");
    if (ref_e2e.size() == kVocab && mega_e2e.size() == kVocab) {
        double max_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
        uint32_t arg_ref = 0u, arg_mega = 0u;
        for (size_t i = 0u; i < kVocab; ++i) {
            const float a = ref_e2e[i], b = mega_e2e[i];
            max_abs = std::max(max_abs, std::abs(double(a) - double(b)));
            dot += double(a) * double(b);
            na += double(a) * double(a);
            nb += double(b) * double(b);
            if (a > ref_e2e[arg_ref]) arg_ref = static_cast<uint32_t>(i);
            if (b > mega_e2e[arg_mega]) arg_mega = static_cast<uint32_t>(i);
        }
        const double cos_sim = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
        std::printf("[qsa_over_512_blocks=526 e2e] cos=%.7f max_abs=%.6f top1=(%u,%u)\n",
                    cos_sim, max_abs, arg_ref, arg_mega);
        check(cos_sim >= 0.9998 && max_abs <= 0.05 && arg_ref == arg_mega,
              "E2E >512 QSA blocks decode logits + top1 match");
    }

    // Rev3 #4: verify bit-for-bit QSA block_mask (512 selected of 526), pooled K[525], and logits at actual row_positions=1,048,572.
    check(!ref_mask.empty() && ref_mask.size() == mega_mask.size(), "1M QSA mask captured");
    if (!ref_mask.empty() && ref_mask.size() == mega_mask.size()) {
        uint32_t ref_ones = 0u, mega_ones = 0u, diff_bits = 0u;
        for (uint32_t b = 0u; b < 526u; ++b) {
            const uint32_t rbit = (ref_mask[b >> 5u] >> (b & 31u)) & 1u;
            const uint32_t mbit = (mega_mask[b >> 5u] >> (b & 31u)) & 1u;
            ref_ones += rbit;
            mega_ones += mbit;
            if (rbit != mbit) ++diff_bits;
        }
        std::printf("[qsa_long_ctx row_pos=%u mask] blocks=526 ref_sel=%u mega_sel=%u diff_bits=%u\n",
                    kLongQsaPos, ref_ones, mega_ones, diff_bits);
        check(ref_ones == 512u && mega_ones == 512u && diff_bits == 0u,
              "QSA block_mask (512 selected of 526) matches bit-for-bit at row_positions=1048572");
    }

    check(ref_pooled.size() == 10u * 128u && mega_pooled.size() == 10u * 128u,
          "long-ctx pooled block 525 captured at row_positions=1048572");
    if (ref_pooled.size() == mega_pooled.size() && !ref_pooled.empty()) {
        double max_p = 0.0, pdot = 0.0, pna = 0.0, pnb = 0.0;
        for (size_t i = 0u; i < ref_pooled.size(); ++i) {
            const float a = ref_pooled[i];
            const float b = mega_pooled[i];
            max_p = std::max(max_p, std::abs(double(a) - double(b)));
            pdot += double(a) * double(b);
            pna += double(a) * double(a);
            pnb += double(b) * double(b);
        }
        const double pcos = (pna > 0.0 && pnb > 0.0) ? pdot / (std::sqrt(pna) * std::sqrt(pnb)) : 0.0;
        std::printf("[qsa_long_ctx row_pos=%u pooled_525] cos=%.8f max_abs=%.6f\n",
                    kLongQsaPos, pcos, max_p);
        check(pcos >= 0.9998 && max_p <= 0.1,
              "long-ctx pooled K RoPE at row_positions=1048572 matches reference");
    }

    check(ref_1m.size() == kVocab && mega_1m.size() == kVocab, "1M row_positions logits size");
    if (ref_1m.size() == kVocab && mega_1m.size() == kVocab) {
        double max_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
        uint32_t arg_ref = 0u, arg_mega = 0u;
        for (size_t i = 0u; i < kVocab; ++i) {
            const float a = ref_1m[i], b = mega_1m[i];
            max_abs = std::max(max_abs, std::abs(double(a) - double(b)));
            dot += double(a) * double(b);
            na += double(a) * double(a);
            nb += double(b) * double(b);
            if (a > ref_1m[arg_ref]) arg_ref = static_cast<uint32_t>(i);
            if (b > mega_1m[arg_mega]) arg_mega = static_cast<uint32_t>(i);
        }
        const double cos_sim = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
        std::printf("[qsa_long_ctx row_pos=%u logits] cos=%.7f max_abs=%.6f top1=(%u,%u)\n",
                    kLongQsaPos, cos_sim, max_abs, arg_ref, arg_mega);
        check(cos_sim >= 0.9998 && max_abs <= 0.05 && arg_ref == arg_mega,
              "long-ctx row_positions=1048572 decode logits + top1 match reference");
    }
}

void test_qsa_compacted_rotg4_long_context_parity(hipStream_t stream, uint32_t k_bits) {
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kMaxSeq = 8256u;       // 2064 QSA blocks (> 8192 visible_tok)
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kPages = (kMaxSeq + kPageTokens - 1u) / kPageTokens;  // 516 pages
    constexpr uint32_t kPrefillTokens = 8200u;  // 2050 complete QSA blocks
    const auto cfg = make_qwen4_35b_synthetic_config(kVocab);
    const shelf::kernel::RotG4KVCacheFormat rot_fmt{static_cast<uint8_t>(k_bits), 4u, 16u};
    const char* kv_tag = (k_bits == 5u) ? "k5v4" : "k4v4";

    auto arena_res = shelf::gpu::GpuArena::create(0, 2560ull * 1024ull * 1024ull);
    check(arena_res.ok(), "rotg4 compacted 8K arena");
    if (!arena_res.ok()) return;
    shelf::gpu::GpuArena arena = arena_res.release();

    q4::Qwen4ExpRankWeights weights;
    std::mt19937 rng(8256u + k_bits);
    build_synthetic_weights(arena, cfg, 4u, false, weights, rng);

    shelf::qwen4::Qwen4LowerOptions lopts;
    lopts.max_context_tokens = kMaxSeq;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, weights, lopts);
    check(lowered.ok(), "rotg4 compacted 8K lower");
    if (!lowered.ok()) return;

    const auto gdn_layout = shelf::qwen35::make_qwen35_gdn_state_layout(cfg);

    auto run_8k = [&](bool enable_mega, std::vector<float>& logits_out,
                      std::vector<uint32_t>& mask_out, uint64_t& decode_launches) {
        setenv("SHELF_QWEN4_35B_MEGAKERNEL", enable_mega ? "1" : "0", 1);
        setenv("SHELF_QWEN35_PERF_STATS", "1", 1);
        auto run_arena_res = shelf::gpu::GpuArena::create(0, 1280ull * 1024ull * 1024ull);
        check(run_arena_res.ok(), "rotg4 compacted 8K run arena");
        if (!run_arena_res.ok()) return;
        shelf::gpu::GpuArena run_arena = run_arena_res.release();

        auto slots = st::SequenceSlotPool::create(run_arena, 2u, kPages);
        auto gdn = st::GdnStatePool::create(run_arena, 2u, gdn_layout);
        auto kv = st::PagedKVPool::create(run_arena, kPages, kPageTokens, 10u, 2u, 256u,
                                          shelf::kernel::KVCacheDType::ROTG4, rot_fmt);
        auto seq = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
        check(seq.ok(), "rotg4 compacted 8K seq");

        q35::ExecutorModelInput input;
        input.model.geometry.hidden_size = cfg.hidden_size;
        input.model.geometry.vocab_size = cfg.vocab_size;
        input.model.geometry.num_layers = static_cast<std::uint32_t>(cfg.num_hidden_layers);
        input.model.embed_tokens = &weights.embed_tokens;
        input.lowered = lowered.value();
        input.uses_qsa_state = true;
        input.qsa_layers = 10u;
        input.qsa_head_dim = 128u;
        input.qsa_max_blocks = kMaxSeq / 4u;  // 2064 blocks
        input.qsa_compress_ratio = 4u;
        input.uses_ple_conv_state = true;
        input.ple_conv_layers = 1u;
        input.ple_conv_channels = 4u * 2048u;

        q35::ExecutorConfig ec;
        apply_qwen4_config(ec, cfg, weights);
        ec.max_batch_rows = 1024u;
        ec.max_scheduled_requests = 1u;
        ec.max_scheduled_output_rows = 1u;
        ec.max_context_tokens = kMaxSeq;
        ec.external_hidden_input = true;
        ec.external_hidden_width = 2048u;

        auto ex_res = q35::create_executor(std::move(input), slots.value(), gdn.value(),
                                           kv.value(), run_arena, ec);
        check(ex_res.ok(), "rotg4 compacted 8K create_executor");
        if (!ex_res.ok()) return;
        q35::Executor ex = ex_res.release();
        ex.external_input_preparer = [&](const rt::ScheduledBatch& b, std::vector<shelf::bf16_t>& out) {
            out.resize(static_cast<size_t>(b.num_tokens) * 2048u);
            for (uint32_t r = 0u; r < b.num_tokens; ++r) {
                const int32_t tok = b.token_ids[r];
                for (uint32_t c = 0u; c < 2048u; ++c) {
                    const float v = 0.01f * std::sin(0.019f * float((tok * 31 + c) % 257));
                    out[static_cast<size_t>(r) * 2048u + c] = shelf::bf16_t{shelf::f32_to_bf16_rne(v)};
                }
            }
            return shelf::Status::make_ok();
        };

        std::vector<rt::ScheduledRequest> reqs;
        for (uint32_t off = 0u; off < kPrefillTokens; off += 820u) {
            const uint32_t n = std::min<uint32_t>(820u, kPrefillTokens - off);
            std::vector<int32_t> chunk(n);
            for (uint32_t i = 0u; i < n; ++i) {
                chunk[i] = static_cast<int32_t>((off + i * 17u + 3u) % (kVocab - 1u));
            }
            auto pr = q35::execute_batch(ex, make_batch(seq.value(), reqs, chunk), stream);
            if (!pr.ok()) {
                std::fprintf(stderr, "rotg4 compacted 8K prefill chunk off=%u failed: %s\n",
                             off, pr.status().message().c_str());
            }
            check(pr.ok(), "rotg4 compacted 8K prefill chunk");
            if (!pr.ok()) {
                (void)st::release_paged_sequence_state(seq.value(), stream);
                (void)q35::executor_shutdown(ex);
                return;
            }
        }

        // Decode step at pos=8200 (visible_tok = 8201 > 8192; 2050 complete blocks + tail block 2050).
        shelf::execution::perf_stats_reset();
        const std::vector<int32_t> tok_8k{555};
        auto dr = q35::execute_batch(ex, make_batch(seq.value(), reqs, tok_8k), stream);
        check(dr.ok(), "rotg4 compacted 8K decode step");
        check(hipStreamSynchronize(stream) == hipSuccess, "rotg4 compacted 8K sync");
        decode_launches = shelf::execution::perf_stats_instance().physical_kernel_launches;
        if (dr.ok()) {
            logits_out.resize(kVocab);
            check(hipMemcpy(logits_out.data(), dr.value().logits.data(),
                            kVocab * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                  "rotg4 compacted 8K copy logits");
        }
        if (enable_mega) {
            constexpr size_t kMaskWords = (kMaxSeq / 4u + 31u) / 32u;
            mask_out.assign(kMaskWords, 0u);
            check(shelf::qwen4::copy_qwen4_35b_megakernel_last_block_mask(
                      static_cast<const shelf::qwen4::Qwen4_35bMegakernelCache*>(ex.custom_decode_cache), mask_out.data(),
                      kMaskWords * sizeof(uint32_t), stream).ok(),
                  "rotg4 compacted 8K copy mega mask");
        }

        (void)st::release_paged_sequence_state(seq.value(), stream);
        check(q35::executor_shutdown(ex).ok(), "rotg4 compacted 8K executor_shutdown");
        unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
        unsetenv("SHELF_QWEN35_PERF_STATS");
    };

    std::vector<float> ref_logits, mega_logits;
    std::vector<uint32_t> unused_ref_mask, mega_mask;
    uint64_t ref_launches = 0u, mega_launches = 0u;
    run_8k(false, ref_logits, unused_ref_mask, ref_launches);
    run_8k(true, mega_logits, mega_mask, mega_launches);

    check(ref_launches > 500u, "rotg4 compacted 8K ref launches > 500");
    check(mega_launches > 0u && mega_launches <= 8u, "rotg4 compacted 8K mega launches <= 8");

    if (!mega_mask.empty()) {
        uint32_t sel_cnt = 0u, distant_cnt = 0u;
        for (uint32_t b = 0u; b < 2050u; ++b) {
            if (((mega_mask[b >> 5u] >> (b & 31u)) & 1u) != 0u) {
                ++sel_cnt;
                if (b >= 512u) ++distant_cnt;
            }
        }
        const bool tail_set = ((mega_mask[2050u >> 5u] >> (2050u & 31u)) & 1u) != 0u;
        std::printf("[qsa_compacted_rotg4_%s visible_tok=8201] sel_complete=%u distant_gt512=%u tail_2050=%d\n",
                    kv_tag, sel_cnt, distant_cnt, int(tail_set));
        check(sel_cnt == 512u && distant_cnt > 0u && tail_set,
              "compacted ROTG4 8K selects 512 sparse blocks (including >512) + local tail block");
    }

    check(ref_logits.size() == kVocab && mega_logits.size() == kVocab, "rotg4 compacted 8K logits size");
    if (ref_logits.size() == kVocab && mega_logits.size() == kVocab) {
        double max_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
        uint32_t arg_ref = 0u, arg_mega = 0u;
        bool finite = true;
        for (size_t i = 0u; i < kVocab; ++i) {
            const float a = ref_logits[i], b = mega_logits[i];
            if (!std::isfinite(a) || !std::isfinite(b)) finite = false;
            max_abs = std::max(max_abs, std::abs(double(a) - double(b)));
            dot += double(a) * double(b);
            na += double(a) * double(a);
            nb += double(b) * double(b);
            if (a > ref_logits[arg_ref]) arg_ref = static_cast<uint32_t>(i);
            if (b > mega_logits[arg_mega]) arg_mega = static_cast<uint32_t>(i);
        }
        const double cos_sim = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
        std::printf("[qsa_compacted_rotg4_%s visible_tok=8201 logits] cos=%.7f max_abs=%.6f top1=(%u,%u)\n",
                    kv_tag, cos_sim, max_abs, arg_ref, arg_mega);
        check(finite && cos_sim >= 0.9997 && max_abs <= 0.05 && arg_ref == arg_mega,
              "compacted ROTG4 8K decode logits + top1 match reference");
    }
}

}
