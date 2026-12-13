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

    shelf::qwen4::Qwen4LowerOptions lopts;
    lopts.max_context_tokens = kQsaTokens;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, weights, lopts);
    check(lowered.ok(), "contract lower");
    if (!lowered.ok()) return;

    const auto gdn_layout = shelf::qwen35::make_qwen35_gdn_state_layout(cfg);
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
    input.lowered = lowered.value();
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

    // Check Result<bool> direct return contract & fallback rejections on mutated program copies.
    const rt::Program* base_prog = ex.program_set.resolve(rt::RowBucket::R16);
    check(base_prog != nullptr, "found M=1 decode program");
    if (base_prog != nullptr) {
        shelf::execution::HostExecutionContext dctx{};
        dctx.role = rt::ExecutionRole::Decode;
        dctx.actual_rows = 1u;
        dctx.num_requests = 1u;
        dctx.num_decode_requests = 1u;
        dctx.model_state = ex.host_model_state;
        dctx.weights = ex.host_weight_slots.data();
        dctx.device_weights = ex.host_weight_table;
        dctx.weight_count = base_prog->weight_slot_count;
        dctx.parameters = ex.host_parameter_table;
        dctx.parameter_count = base_prog->parameter_slot_count;
        dctx.host_parameters = ex.host_parameter_slots.data();
        dctx.host_parameter_count = static_cast<uint32_t>(ex.host_parameter_slots.size());
        dctx.row_positions = ex.batch_context_storage.row_positions.data<uint32_t>();
        dctx.rope_inv_freq = ex.rope_inv_freq.data<double>();
        dctx.rope_table_stride = ex.rope_table_stride;
        dctx.rope_table_count = ex.rope_table_count;
        dctx.row_sequence_slots = ex.batch_context_storage.row_sequence_slots.data<uint32_t>();
        dctx.external_input_count = base_prog->external_input_count;
        dctx.external_output_count = base_prog->external_output_count;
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
                return shelf::qwen4::qwen4_35b_megakernel_program_fingerprint(*base_prog, scratch_ctx);
            };
            const uint64_t fallback = fingerprint();
            constexpr uint32_t required = shelf::kernel::kQwen4_35bVerifyTotalFixedScratchBytes;
            const auto base = reinterpret_cast<uintptr_t>(scratch_ctx.workspace);
            uint8_t* aligned = scratch_ctx.workspace + ((uintptr_t{0} - base) & 255u) + 256u;
            scratch_ctx.decode_attn_partials = aligned;
            scratch_ctx.decode_attn_partial_bytes = required;
            const uint64_t reused = fingerprint();
            check(reused != fallback, "整列した検証領域を Graph に結び付ける");
            scratch_ctx.decode_attn_partials -= 128u;
            scratch_ctx.decode_attn_partial_bytes += 128u;
            check(fingerprint() == reused, "128 バイトずれた領域の内側を再利用する");
            --scratch_ctx.decode_attn_partial_bytes;
            check(fingerprint() == fallback, "整列後に 1 バイト不足する領域を除外する");
        }

        auto missing_bound = shelf::qwen4::try_qwen4_35b_megakernel(*base_prog, dctx, stream);
        check(!missing_bound.ok() && missing_bound.status().code() == shelf::Status::Code::invalid_state,
              "可視長未指定で KV ページ表全体が QSA プールに収まらない場合は拒否する");
        dctx.spec.max_visible_tokens = kQsaTokens + 1u;
        auto too_long = shelf::qwen4::try_qwen4_35b_megakernel(*base_prog, dctx, stream);
        check(!too_long.ok() && too_long.status().code() == shelf::Status::Code::invalid_state,
              "Megakernel はマスクの余剰ビットに収まるプール超過も拒否する");
        dctx.spec.max_visible_tokens = kQsaTokens;
        auto direct_res = shelf::qwen4::try_qwen4_35b_megakernel(*base_prog, dctx, stream);
        check(direct_res.ok() && direct_res.value(),
              "try_qwen4_35b_megakernel returns Result<bool>{ok=true, val=true}");
        check(hipStreamSynchronize(stream) == hipSuccess, "sync after direct try_qwen4_35b_megakernel");

        rt::Program bad_compress = *base_prog;
        for (auto& d : bad_compress.dispatches) {
            if (d.kernel_id == rt::KernelId::QSA_KEY_CACHE) { d.group_size = 8u; break; }
        }
        auto r_comp = shelf::qwen4::try_qwen4_35b_megakernel(bad_compress, dctx, stream);
        check(r_comp.ok() && !r_comp.value(), "QSA compress_ratio != 4 falls back cleanly");

        rt::Program bad_topk = *base_prog;
        for (auto& d : bad_topk.dispatches) {
            if (d.kernel_id == rt::KernelId::QSA_SELECT) { d.compute_spec = 16u; break; }
        }
        auto r_topk = shelf::qwen4::try_qwen4_35b_megakernel(bad_topk, dctx, stream);
        check(r_topk.ok() && !r_topk.value(), "QSA mismatched top_k falls back cleanly");

        rt::Program bad_moe = *base_prog;
        for (auto& d : bad_moe.dispatches) {
            if (d.kernel_id == rt::KernelId::MOE_ROUTER) { d.scratch_top_k = 4u; break; }
        }
        auto r_moe = shelf::qwen4::try_qwen4_35b_megakernel(bad_moe, dctx, stream);
        check(r_moe.ok() && !r_moe.value(), "MoE scratch_top_k != 8 falls back cleanly");

        // Regression #2: in-place mutation of fields on the SAME Program address must invalidate fingerprint.
        rt::Program mut_prog = *base_prog;
        auto r_mut_ok = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
        check(r_mut_ok.ok() && r_mut_ok.value(), "mut_prog populates megakernel cache");
        check(hipStreamSynchronize(stream) == hipSuccess, "sync mut_prog initial");

        for (auto& d : mut_prog.dispatches) {
            if (d.kernel_id == rt::KernelId::MOE_ROUTER) {
                d.scratch_top_k = 4u;
                auto inv = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv.ok() && !inv.value(), "in-place scratch_top_k mutation invalidates cache");
                d.scratch_top_k = 8u;
                break;
            }
        }
        check(shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream).value(),
              "restored scratch_top_k hits/rebuilds cache");
        check(hipStreamSynchronize(stream) == hipSuccess, "sync mut_prog 1");

        for (auto& d : mut_prog.dispatches) {
            if (d.kernel_id == rt::KernelId::QSA_SELECT) {
                const uint32_t orig_spec = d.compute_spec;
                d.compute_spec = 16u;
                auto inv = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv.ok() && !inv.value(), "in-place QSA compute_spec mutation invalidates cache");
                d.compute_spec = orig_spec;
                break;
            }
        }
        check(shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream).value(),
              "restored compute_spec hits/rebuilds cache");
        check(hipStreamSynchronize(stream) == hipSuccess, "sync mut_prog 2");

        for (auto& d : mut_prog.dispatches) {
            if (d.kernel_id == rt::KernelId::ROPE) {
                d.rotary_dim = 32u;
                auto inv = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv.ok() && !inv.value(), "in-place rotary_dim mutation invalidates cache");
                d.rotary_dim = 64u;
                break;
            }
        }
        check(shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream).value(),
              "restored rotary_dim hits/rebuilds cache");
        check(hipStreamSynchronize(stream) == hipSuccess, "sync mut_prog 3");

        for (auto& d : mut_prog.dispatches) {
            if (d.kernel_id == rt::KernelId::QSA_ROPE) {
                d.scalar_b = 2.0f;
                auto inv = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv.ok() && !inv.value(), "in-place scalar_b mutation invalidates cache");
                d.scalar_b = 1.0f;
                break;
            }
        }

        // Regression #3b: vocab_sharded and vocab_offset != 0 must be rejected.
        auto mut_weights = ex.host_weight_slots;
        dctx.weights = mut_weights.data();
        mut_weights[0].vocab_sharded = true;
        auto r_sharded = shelf::qwen4::try_qwen4_35b_megakernel(*base_prog, dctx, stream);
        check(r_sharded.ok() && !r_sharded.value(), "vocab_sharded=true rejected");
        mut_weights[0].vocab_sharded = false;
        mut_weights[0].vocab_offset = 16u;
        auto r_voff = shelf::qwen4::try_qwen4_35b_megakernel(*base_prog, dctx, stream);
        check(r_voff.ok() && !r_voff.value(), "vocab_offset!=0 rejected");
        dctx.weights = ex.host_weight_slots.data();

        // Rev3 #2: PLE SCALE.scalar_a and GDN SCALE.scalar_a mismatch must be rejected.
        for (size_t di = 0u; di < mut_prog.dispatches.size(); ++di) {
            if (mut_prog.dispatches[di].kernel_id == rt::KernelId::PLE_STREAM_DOT &&
                di + 1u < mut_prog.dispatches.size() &&
                mut_prog.dispatches[di + 1u].kernel_id == rt::KernelId::SCALE) {
                const float orig_scale = mut_prog.dispatches[di + 1u].scalar_a;
                mut_prog.dispatches[di + 1u].scalar_a = 0.5f;
                auto inv = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv.ok() && !inv.value(), "PLE SCALE.scalar_a mismatch rejected");
                mut_prog.dispatches[di + 1u].scalar_a = orig_scale;
                break;
            }
        }
        for (size_t di = 0u; di < mut_prog.dispatches.size(); ++di) {
            if (mut_prog.dispatches[di].kernel_id == rt::KernelId::L2_NORMALIZE &&
                di + 2u < mut_prog.dispatches.size() &&
                mut_prog.dispatches[di + 2u].kernel_id == rt::KernelId::SCALE) {
                const float orig_scale = mut_prog.dispatches[di + 2u].scalar_a;
                mut_prog.dispatches[di + 2u].scalar_a = 0.5f;
                auto inv = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv.ok() && !inv.value(), "GDN SCALE.scalar_a mismatch rejected");
                mut_prog.dispatches[di + 2u].scalar_a = orig_scale;
                break;
            }
        }

        // Rev3 #3: g1.weight_index >= ctx.weight_count and malformed op io counts rejected without OOB read.
        for (size_t di = 0u; di + 1u < mut_prog.dispatches.size(); ++di) {
            const auto& d0 = mut_prog.dispatches[di];
            if ((d0.kernel_id == rt::KernelId::LINEAR_BF16 ||
                 d0.kernel_id == rt::KernelId::LINEAR_EXL3_INT8) &&
                d0.weight_index < dctx.weight_count &&
                dctx.weights[d0.weight_index].rows == 8192u &&
                di + 4u < mut_prog.dispatches.size() &&
                mut_prog.dispatches[di + 4u].kernel_id == rt::KernelId::STATEFUL_CAUSAL_CONV1D) {
                const uint32_t orig_w = mut_prog.dispatches[di + 1u].weight_index;
                mut_prog.dispatches[di + 1u].weight_index = dctx.weight_count;
                auto inv = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv.ok() && !inv.value(), "GDN g1.weight_index >= weight_count rejected cleanly");
                mut_prog.dispatches[di + 1u].weight_index = orig_w;
                break;
            }
        }

        // Rev4 #3: MoE SwiGLU gate/up input order & down_proj wiring must be strictly checked.
        for (size_t di = 0u; di + 10u < mut_prog.dispatches.size(); ++di) {
            if (mut_prog.dispatches[di].kernel_id == rt::KernelId::MOE_ROUTER &&
                mut_prog.dispatches[di + 5u].kernel_id == rt::KernelId::SWIGLU &&
                mut_prog.dispatches[di + 9u].kernel_id == rt::KernelId::SWIGLU) {
                auto& sw_routed = mut_prog.dispatches[di + 5u];
                std::swap(sw_routed.input_slots[0], sw_routed.input_slots[1]);
                auto inv_sw = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_sw.ok() && !inv_sw.value(), "routed MoE SwiGLU swapped gate/up rejected");
                std::swap(sw_routed.input_slots[0], sw_routed.input_slots[1]);

                sw_routed.flags = 1u;
                auto inv_swf = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_swf.ok() && !inv_swf.value(), "routed MoE SwiGLU flags!=0 rejected");
                sw_routed.flags = 0u;

                auto& down_routed = mut_prog.dispatches[di + 6u];
                const uint32_t orig_down_in = down_routed.input_slots[0];
                down_routed.input_slots[0] = mut_prog.dispatches[di + 3u].output_slots[0];
                auto inv_dn = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_dn.ok() && !inv_dn.value(), "routed MoE down_proj wrong input slot rejected");
                down_routed.input_slots[0] = orig_down_in;

                auto& sw_shared = mut_prog.dispatches[di + 9u];
                std::swap(sw_shared.input_slots[0], sw_shared.input_slots[1]);
                auto inv_shsw = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_shsw.ok() && !inv_shsw.value(), "shared MoE SwiGLU swapped gate/up rejected");
                std::swap(sw_shared.input_slots[0], sw_shared.input_slots[1]);

                auto& down_shared = mut_prog.dispatches[di + 10u];
                const uint32_t orig_sh_down_in = down_shared.input_slots[0];
                down_shared.input_slots[0] = mut_prog.dispatches[di + 7u].output_slots[0];
                auto inv_shdn = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_shdn.ok() && !inv_shdn.value(), "shared MoE down_proj wrong input slot rejected");
                down_shared.input_slots[0] = orig_sh_down_in;

                // Rev6b #3: MOE_ROUTER / MOE_PLAN_SCAN / MOE_PLAN_SCATTER / grouped linear / MOE_COMBINE counts.
                auto& router = mut_prog.dispatches[di];
                router.output_count = 1u;
                auto inv_ro = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_ro.ok() && !inv_ro.value(), "MOE_ROUTER output_count!=0 rejected");
                router.output_count = 0u;

                auto& scan = mut_prog.dispatches[di + 1u];
                scan.input_count = 1u;
                auto inv_si = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_si.ok() && !inv_si.value(), "MOE_PLAN_SCAN input_count!=0 rejected");
                scan.input_count = 0u;
                scan.output_count = 1u;
                auto inv_so = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_so.ok() && !inv_so.value(), "MOE_PLAN_SCAN output_count!=0 rejected");
                scan.output_count = 0u;

                auto& scatter = mut_prog.dispatches[di + 2u];
                scatter.input_count = 1u;
                auto inv_sci = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_sci.ok() && !inv_sci.value(), "MOE_PLAN_SCATTER input_count!=0 rejected");
                scatter.input_count = 0u;
                scatter.output_count = 1u;
                auto inv_sco = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_sco.ok() && !inv_sco.value(), "MOE_PLAN_SCATTER output_count!=0 rejected");
                scatter.output_count = 0u;

                auto& gate_exp = mut_prog.dispatches[di + 3u];
                gate_exp.input_count = 2u;
                auto inv_gei = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_gei.ok() && !inv_gei.value(), "MOE_GROUPED_LINEAR input_count!=1 rejected");
                gate_exp.input_count = 1u;

                auto& combine = mut_prog.dispatches[di + 12u];
                combine.input_count = 4u;
                auto inv_mci = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_mci.ok() && !inv_mci.value(), "MOE_COMBINE input_count!=3 rejected");
                combine.input_count = 3u;
                break;
            }
        }

        // Rev5 #2 + Rev6: QSA KV_APPEND/PAGED_ATTENTION/SPLIT/view wiring & GDN/prologue/tail checks.
        for (size_t di = 2u; di + 14u < mut_prog.dispatches.size(); ++di) {
            if (mut_prog.dispatches[di].kernel_id == rt::KernelId::QSA_ROPE &&
                mut_prog.dispatches[di + 11u].kernel_id == rt::KernelId::KV_APPEND &&
                mut_prog.dispatches[di + 12u].kernel_id == rt::KernelId::PAGED_ATTENTION) {
                auto& q1 = mut_prog.dispatches[di - 1u];
                auto& q3 = mut_prog.dispatches[di + 1u];
                std::swap(q1.input_slots[0], q3.input_slots[0]);
                auto inv_qv = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_qv.ok() && !inv_qv.value(), "QSA swapped q1/q3 views rejected");
                std::swap(q1.input_slots[0], q3.input_slots[0]);

                auto& q8 = mut_prog.dispatches[di + 6u];
                const uint32_t orig_q8_flags = q8.flags;
                q8.flags = 0u;
                auto inv_sp = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_sp.ok() && !inv_sp.value(), "QSA SPLIT non-interleaved flags rejected");
                q8.flags = orig_q8_flags;

                auto& q13 = mut_prog.dispatches[di + 11u];
                std::swap(q13.input_slots[0], q13.input_slots[1]);
                auto inv_kv = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_kv.ok() && !inv_kv.value(), "QSA KV_APPEND swapped K/V input slots rejected");
                std::swap(q13.input_slots[0], q13.input_slots[1]);

                auto& q10 = mut_prog.dispatches[di + 8u];
                q10.flags = 1u;
                auto inv_rf = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_rf.ok() && !inv_rf.value(), "QSA ROPE flags!=0 rejected");
                q10.flags = 0u;

                const uint32_t orig_kv_gs = q13.group_size;
                q13.group_size = 128u;
                auto inv_kvg = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_kvg.ok() && !inv_kvg.value(), "QSA KV_APPEND wrong group_size rejected");
                q13.group_size = orig_kv_gs;

                auto& q14 = mut_prog.dispatches[di + 12u];
                std::swap(q14.input_slots[0], q14.input_slots[1]);
                auto inv_pa = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_pa.ok() && !inv_pa.value(), "QSA PAGED_ATTENTION swapped Q/select rejected");
                std::swap(q14.input_slots[0], q14.input_slots[1]);

                auto& q16 = mut_prog.dispatches[di + 14u];
                std::swap(q16.input_slots[0], q16.input_slots[1]);
                auto inv_mul = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_mul.ok() && !inv_mul.value(), "QSA gate MUL swapped inputs rejected");
                std::swap(q16.input_slots[0], q16.input_slots[1]);

                // Rev8 #2: QSA_SELECT.scalar_b NaN / -1.0f / 1e20f must be rejected safely without UB.
                auto& q4 = mut_prog.dispatches[di + 2u];
                const float orig_q4_sb = q4.scalar_b;
                for (float bad_sb : {std::nanf(""), -1.0f, 1.0e20f}) {
                    q4.scalar_b = bad_sb;
                    auto inv_sb = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                    check(inv_sb.ok() && !inv_sb.value(), "QSA_SELECT out-of-range/NaN scalar_b rejected");
                }
                q4.scalar_b = orig_q4_sb;
                break;
            }
        }

        for (size_t di = 0u; di + 5u < mut_prog.dispatches.size(); ++di) {
            if (mut_prog.dispatches[di].kernel_id == rt::KernelId::STATEFUL_CAUSAL_CONV1D &&
                mut_prog.dispatches[di + 5u].kernel_id == rt::KernelId::GDN_RECURRENCE) {
                // Rev6b #2: GDN SILU scalar_a != 1.0f and RMS_NORM scalar_b != 0.0f must be rejected.
                auto& g5 = mut_prog.dispatches[di + 1u];
                g5.scalar_a = 0.5f;
                auto inv_gs = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_gs.ok() && !inv_gs.value(), "GDN SILU scalar_a!=1.0 rejected");
                g5.scalar_a = 1.0f;

                auto& g6 = mut_prog.dispatches[di + 2u];
                auto& g7 = mut_prog.dispatches[di + 3u];
                std::swap(g6.input_slots[0], g7.input_slots[0]);
                auto inv_gv = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_gv.ok() && !inv_gv.value(), "GDN swapped g6/g7 views rejected");
                std::swap(g6.input_slots[0], g7.input_slots[0]);

                auto& g9 = mut_prog.dispatches[di + 5u];
                std::swap(g9.input_slots[0], g9.input_slots[1]);
                auto inv_gqk = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_gqk.ok() && !inv_gqk.value(), "GDN_RECURRENCE swapped Q/K rejected");
                std::swap(g9.input_slots[0], g9.input_slots[1]);

                std::swap(g9.input_slots[3], g9.input_slots[4]);
                auto inv_gab = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_gab.ok() && !inv_gab.value(), "GDN_RECURRENCE swapped a/b rejected");
                std::swap(g9.input_slots[3], g9.input_slots[4]);

                auto& g10 = mut_prog.dispatches[di + 6u];
                g10.scalar_b = 1.0f;
                auto inv_grb = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_grb.ok() && !inv_grb.value(), "GDN RMS_NORM scalar_b!=0 rejected");
                g10.scalar_b = 0.0f;
                break;
            }
        }

        for (auto& vb : mut_prog.values) {
            if (vb.logical_value.id == mut_prog.dispatches[0].input_slots[0] &&
                vb.storage == rt::ValueStorage::EXTERNAL_INPUT) {
                const uint32_t orig_slot = vb.slot;
                vb.slot = 1u;
                auto inv_tok = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_tok.ok() && !inv_tok.value(), "EMBEDDING_LOOKUP wrong external input slot rejected");
                vb.slot = orig_slot;
                break;
            }
        }

        size_t last_mix = 0u;
        for (size_t di = 0u; di < mut_prog.dispatches.size(); ++di) {
            if (mut_prog.dispatches[di].kernel_id == rt::KernelId::HYPER_MIX) last_mix = di;
        }
        if (last_mix >= 2u && last_mix + 1u < mut_prog.dispatches.size()) {
            auto& tail0 = mut_prog.dispatches[last_mix + 1u];
            const uint32_t orig_tail_in = tail0.input_slots[0];
            tail0.input_slots[0] = mut_prog.dispatches[last_mix - 1u].output_slots[0];
            auto inv_tail = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
            check(inv_tail.ok() && !inv_tail.value(), "tail op reading unmaterialized body slot rejected");
            tail0.input_slots[0] = orig_tail_in;

            // Rev6b: tail op reading an unmaterialized body output via WORKSPACE_VIEW (or overlapping bytes)
            // must be rejected even while tail0 still canonically consumes final_hidden_slot.
            if (last_mix + 2u < mut_prog.dispatches.size()) {
                uint32_t max_val_id = 0u;
                for (const auto& vb : mut_prog.values) {
                    max_val_id = std::max(max_val_id, vb.logical_value.id);
                }
                const uint32_t body_out_id = mut_prog.dispatches[last_mix - 1u].output_slots[0];
                const rt::ValueBinding* body_vb = mut_prog.find_value(rt::ValueId{body_out_id});
                if (body_vb != nullptr && body_vb->storage == rt::ValueStorage::WORKSPACE) {
                    rt::ValueBinding body_view = *body_vb;
                    body_view.logical_value = rt::ValueId{max_val_id + 1u};
                    body_view.storage = rt::ValueStorage::WORKSPACE_VIEW;
                    body_view.bytes = std::min<uint64_t>(body_view.bytes, 256u);
                    mut_prog.values.push_back(body_view);

                    auto& tail1 = mut_prog.dispatches[last_mix + 2u];
                    const uint32_t orig_tail1_in = tail1.input_slots[0];
                    tail1.input_slots[0] = body_view.logical_value.id;
                    auto inv_view = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                    check(inv_view.ok() && !inv_view.value(),
                          "tail op reading WORKSPACE_VIEW of unmaterialized body slot rejected");

                    // Even if slot metadata is altered to another range index, byte-range overlap still rejects.
                    mut_prog.values.back().slot = 0u;
                    auto inv_overlap = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                    check(inv_overlap.ok() && !inv_overlap.value(),
                          "tail op reading WORKSPACE_VIEW with overlapping body byte range rejected");

                    tail1.input_slots[0] = orig_tail1_in;
                    mut_prog.values.pop_back();
                }

                // Rev6b #1: exact B=1 tail written byte-range tracking (reject unwritten slice on
                // same tail base slot; accept reading a WORKSPACE_VIEW written by a prior tail op).
                bool tested_tail_ws_views = false;
                uint64_t scratch_safe_off = 0u;
                bool found_safe_off = false;
                for (const auto& vb : mut_prog.values) {
                    if (vb.storage == rt::ValueStorage::WORKSPACE &&
                        vb.slot != mut_prog.plan_scratch_slot &&
                        vb.slot < mut_prog.workspace.ranges.size()) {
                        const auto& r = mut_prog.workspace.ranges[vb.slot];
                        if (r.bytes >= 8192u) {
                            scratch_safe_off = r.offset;
                            found_safe_off = true;
                            break;
                        }
                    }
                }
                auto& tail1_op = mut_prog.dispatches[last_mix + 2u];
                if (found_safe_off && tail0.output_count == 1u &&
                    tail1_op.input_count >= 1u && tail1_op.input_slots[0] == tail0.output_slots[0]) {
                    const uint32_t new_tail_slot = static_cast<uint32_t>(mut_prog.workspace.ranges.size());
                    rt::WorkspaceRange tail_range{};
                    tail_range.offset = scratch_safe_off;
                    tail_range.bytes = 8192u;
                    tail_range.first_command = static_cast<uint32_t>(last_mix + 1u);
                    tail_range.last_command = static_cast<uint32_t>(last_mix + 2u);
                    mut_prog.workspace.ranges.push_back(tail_range);

                    constexpr uint64_t kRowBytes = 2048u * 2u;
                    rt::ValueBinding written_view{};
                    written_view.logical_value = rt::ValueId{max_val_id + 2u};
                    written_view.storage = rt::ValueStorage::WORKSPACE_VIEW;
                    written_view.dtype = rt::ValueDType::BF16;
                    written_view.row_domain = rt::ValueRowDomain::OUTPUT_ROWS;
                    written_view.slot = new_tail_slot;
                    written_view.feature_count = 2048u;
                    written_view.row_stride = 2048u;
                    written_view.offset = scratch_safe_off;
                    written_view.bytes = kRowBytes;
                    mut_prog.values.push_back(written_view);

                    rt::ValueBinding unwritten_view = written_view;
                    unwritten_view.logical_value = rt::ValueId{max_val_id + 3u};
                    unwritten_view.offset = scratch_safe_off + kRowBytes;
                    mut_prog.values.push_back(unwritten_view);

                    const uint32_t orig_t0_out = tail0.output_slots[0];
                    const uint32_t orig_t1_in = tail1_op.input_slots[0];

                    // Preceding tail op writes [off, off+4096) via WORKSPACE_VIEW; next op reads [off+4096, off+8192).
                    tail0.output_slots[0] = written_view.logical_value.id;
                    tail1_op.input_slots[0] = unwritten_view.logical_value.id;
                    auto inv_unwritten = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                    check(inv_unwritten.ok() && !inv_unwritten.value(),
                          "tail op reading unwritten byte slice on same base slot rejected");

                    // Rev8 #1: OUTPUT_GATHER declaring an extra 2nd output must be rejected immediately.
                    tail0.output_slots[0] = orig_t0_out;
                    tail0.output_slots[1] = unwritten_view.logical_value.id;
                    tail0.output_count = 2u;
                    auto inv_extra_out = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                    check(inv_extra_out.ok() && !inv_extra_out.value(),
                          "tail OUTPUT_GATHER extra 2nd output rejected");
                    tail0.output_count = 1u;
                    tail0.output_slots[1] = 0u;
                    tail0.output_slots[0] = written_view.logical_value.id;

                    // Same WORKSPACE_VIEW written by preceding tail op and consumed by next tail op succeeds.
                    tail1_op.input_slots[0] = written_view.logical_value.id;
                    auto ok_view = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                    check(ok_view.ok() && ok_view.value(),
                          "tail op reading WORKSPACE_VIEW written by preceding tail op accepted");
                    check(hipStreamSynchronize(stream) == hipSuccess, "sync after tail WORKSPACE_VIEW test");

                    tail0.output_slots[0] = orig_t0_out;
                    tail1_op.input_slots[0] = orig_t1_in;
                    mut_prog.values.pop_back();
                    mut_prog.values.pop_back();
                    mut_prog.workspace.ranges.pop_back();
                    tested_tail_ws_views = true;
                }
                check(tested_tail_ws_views, "exercised tail WORKSPACE_VIEW written/unwritten slice checks");
            }
        }

        // Int8W32 embed_tokens is supported in megakernel with strict slot validation.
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
            const uint64_t fp_valid = shelf::qwen4::qwen4_35b_megakernel_program_fingerprint(*base_prog, dctx);
            check(shelf::qwen4::qwen4_35b_megakernel_graph_compatible(*base_prog, dctx, fp_valid),
                  "Int8W32 embed_tokens accepted by graph_compatible");
            auto r_i8 = shelf::qwen4::try_qwen4_35b_megakernel(*base_prog, dctx, stream);
            check(r_i8.ok() && r_i8.value(), "Int8W32 embed_tokens runs in megakernel");
            check(hipStreamSynchronize(stream) == hipSuccess, "sync after Int8W32 embed eligibility test");

            auto expect_i8_reject = [&](auto mutator, const char* msg) {
                auto bad_weights = int8_weights;
                mutator(bad_weights[0]);
                dctx.weights = bad_weights.data();
                const uint64_t bad_fp =
                    shelf::qwen4::qwen4_35b_megakernel_program_fingerprint(*base_prog, dctx);
                check(!shelf::qwen4::qwen4_35b_megakernel_graph_compatible(
                          *base_prog, dctx, bad_fp),
                      msg);
                auto bad_r = shelf::qwen4::try_qwen4_35b_megakernel(*base_prog, dctx, stream);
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

    // Rev3 #1 + Rev4 #1/#4/#5: HIP Graph capture/invalidation (when SHELF_HIP_GRAPH is ON) and
    // non-graph execution + slot validation (when SHELF_HIP_GRAPH is OFF).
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

            rt::Program* mutable_live_prog = ex.program_set.resolve(rt::RowBucket::R16);
            check(mutable_live_prog != nullptr, "live R16 program for graph invalidation");
            if (mutable_live_prog != nullptr) {
                uint32_t target_scratch_slot = rt::kNoWorkspace;
                for (const auto& d : mutable_live_prog->dispatches) {
                    if (d.kernel_id == rt::KernelId::MOE_ROUTER) {
                        target_scratch_slot = d.scratch_slot;
                        break;
                    }
                }
                check(target_scratch_slot != rt::kNoWorkspace, "found MOE_ROUTER scratch_slot");
                for (auto& d : mutable_live_prog->dispatches) {
                    if (d.scratch_slot == target_scratch_slot && d.scratch_top_k == 8u) {
                        d.scratch_top_k = 4u;
                    }
                }

                shelf::execution::perf_stats_reset();
                auto r_mut = q35::execute_batch(ex, make_batch(seq_g.value(), reqs, {24}), stream);
                check(r_mut.ok(), "mutated scratch_top_k=4 falls back to standard path cleanly");
#ifdef SHELF_HIP_GRAPH
                if (captured_slot >= 0) {
                    check(!ex.graph_cache[captured_slot].valid,
                          "mutated scratch_top_k invalidated captured megakernel HIP Graph");
                }
#endif
                check(shelf::execution::perf_stats_instance().physical_kernel_launches > 500u,
                      "mutated scratch_top_k ran standard multi-kernel fallback instead of stale graph");

                for (auto& d : mutable_live_prog->dispatches) {
                    if (d.scratch_slot == target_scratch_slot && d.scratch_top_k == 4u) {
                        d.scratch_top_k = 8u;
                    }
                }
                check(q35::execute_batch(ex, make_batch(seq_g.value(), reqs, {25}), stream).ok(),
                      "restored scratch_top_k=8 re-enables megakernel");
#ifdef SHELF_HIP_GRAPH
                check(captured_slot >= 0 && ex.graph_cache[captured_slot].valid &&
                      ex.graph_cache[captured_slot].custom_program_active,
                      "restored scratch_top_k=8 recaptures megakernel HIP Graph");
#endif

                // Rev4 #1: plan_scratch_slot & workspace mutations invalidate captured graph and reject OOB.
                const uint32_t orig_plan_slot = mutable_live_prog->plan_scratch_slot;
                check(orig_plan_slot < mutable_live_prog->workspace.ranges.size(),
                      "live program has valid plan_scratch_slot");
                const size_t oob_slot = mutable_live_prog->workspace.ranges.size();
                mutable_live_prog->plan_scratch_slot = static_cast<uint32_t>(oob_slot);
                auto r_ps_oob = q35::execute_batch(ex, make_batch(seq_g.value(), reqs, {26}), stream);
                check(!r_ps_oob.ok(),
                      "out-of-range plan_scratch_slot rejected without replaying stale graph");
#ifdef SHELF_HIP_GRAPH
                if (captured_slot >= 0) {
                    check(!ex.graph_cache[captured_slot].valid,
                          "out-of-range plan_scratch_slot invalidated captured graph");
                }
#endif
                mutable_live_prog->plan_scratch_slot = orig_plan_slot;
                check(q35::execute_batch(ex, make_batch(seq_g.value(), reqs, {26}), stream).ok(),
                      "restored plan_scratch_slot recovers cleanly");
#ifdef SHELF_HIP_GRAPH
                check(captured_slot >= 0 && ex.graph_cache[captured_slot].valid &&
                      ex.graph_cache[captured_slot].custom_program_active,
                      "restored plan_scratch_slot recaptures megakernel HIP Graph");
                const uint64_t fp_before_ws = ex.graph_cache[captured_slot].custom_program_fingerprint;
                mutable_live_prog->workspace.ranges[orig_plan_slot].bytes += 64u;
                auto r_ws_mut = q35::execute_batch(ex, make_batch(seq_g.value(), reqs, {27}), stream);
                check(r_ws_mut.ok(), "mutated workspace range bytes runs cleanly");
                check(!ex.graph_cache[captured_slot].valid ||
                      ex.graph_cache[captured_slot].custom_program_fingerprint != fp_before_ws,
                      "mutated workspace range invalidates previous HIP Graph");
                mutable_live_prog->workspace.ranges[orig_plan_slot].bytes -= 64u;
                check(q35::execute_batch(ex, make_batch(seq_g.value(), reqs, {28}), stream).ok(),
                      "restored workspace range bytes recovers cleanly");
#endif

                // Rev4 #4: Program::weight_slot_count > host_weight_slots.size() must be rejected before fingerprint scan.
                const uint32_t orig_wcount = mutable_live_prog->weight_slot_count;
                mutable_live_prog->weight_slot_count = static_cast<uint32_t>(ex.host_weight_slots.size()) + 1u;
                auto r_wc_oob = q35::execute_batch(ex, make_batch(seq_g.value(), reqs, {29}), stream);
                check(!r_wc_oob.ok(),
                      "weight_slot_count > host_weight_slots.size() rejected immediately");
                mutable_live_prog->weight_slot_count = orig_wcount;
                check(q35::execute_batch(ex, make_batch(seq_g.value(), reqs, {29}), stream).ok(),
                      "restored weight_slot_count executes cleanly");
            }
            auto& sequence = seq_g.value();
            for (uint32_t pos = sequence.position; pos + 1u < kQsaTokens; ++pos) {
                check(q35::execute_batch(ex, make_batch(sequence, reqs, {30}), stream).ok(),
                      "QSA プール上限の直前まで decode できる");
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
                  "最後の候補で QSA 容量を超える verify は状態を進めず拒否する");

            shelf::execution::perf_stats_reset();
            check(q35::execute_batch(ex, make_batch(sequence, reqs, {31}), stream).ok() &&
                      sequence.position == kQsaTokens,
                  "QSA プール上限ちょうどの decode は成功する");
#ifdef SHELF_HIP_GRAPH
            check(shelf::execution::perf_stats_instance().physical_kernel_launches == 0u,
                  "QSA 上限ちょうどでキャプチャ済みの decode Graph を再生する");
#endif
            auto rejected_decode = q35::execute_batch(ex, make_batch(sequence, reqs, {32}), stream);
            check(!rejected_decode.ok() && rejected_decode.status().code() == shelf::Status::Code::invalid_state &&
                      sequence.position == kQsaTokens && sequence.is_usable(),
                  "QSA プール上限を 1 トークン超える decode は状態を進めず拒否する");
#ifdef SHELF_HIP_GRAPH
            // Rev5 #1: Standard-path (SHELF_QWEN4_35B_MEGAKERNEL=0) HIP Graph must invalidate on workspace pointer swap.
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

                        // Clear existing graph slots first so std_slot is cleanly identifiable.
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

                        // Advance seq_std2 to the identical state before step 3 on ws_A.
                        check(q35::execute_batch(ex, make_batch(seq_std2.value(), reqs, {31}), stream).ok(),
                              "std seq2 step 1");
                        check(q35::execute_batch(ex, make_batch(seq_std2.value(), reqs, {32}), stream).ok(),
                              "std seq2 step 2");

                        // Zero both ws_A and ws_B, swap executor workspace to ws_B, then execute step 3 on seq_std2.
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

                        // Run steps 4 and 5 on ws_B so new graph captures and replays cleanly on ws_B.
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
                        check(ws_a_still_zero, "old workspace ws_A untouched after swap (no stale graph write)");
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
