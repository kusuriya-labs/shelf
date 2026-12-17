#include "fixture.h"

#include <atomic>
#include <thread>

namespace qwen4_megakernel_test {

void test_verify_tp2_ep2_allreduce_f32_precision(hipStream_t stream) {
    constexpr uint32_t kVocab = 32u;
    constexpr uint32_t kH = shelf::kernel::kQwen4_35bHidden;
    constexpr uint32_t kW = shelf::kernel::kQwen4_35bWidth;
    constexpr uint32_t kHc = shelf::kernel::kQwen4_35bHc;
    constexpr uint32_t kMaxM = shelf::kernel::kQwen4_35bVerifyMaxM;
    constexpr uint32_t kGdnKeyFeat = 8u * 128u;
    constexpr uint32_t kGdnValFeat = 16u * 128u;
    constexpr uint32_t kGdnQkvFeat = 2u * kGdnKeyFeat + kGdnValFeat;

    auto bf16_to_f32 = [](uint16_t bits) -> float {
        return __bfloat162float(__ushort_as_bfloat16(bits));
    };

    auto shared_arena_res = create_test_arena(0, 1536ull * 1024ull * 1024ull);
    check(shared_arena_res.ok(), "tp2_ep2_f32ar arena create");
    if (!shared_arena_res.ok()) return;
    shelf::gpu::GpuArena arena = shared_arena_res.release();

    auto run_case = [&](const char* label, uint32_t m_rows, bool is_ep2, uint32_t tp_rank,
                        float embed_val, float peer_attn_val, float peer_moe_val) {
        const uint32_t local_experts = is_ep2 ? 128u : 256u;
        const uint32_t expert_begin = is_ep2 ? (tp_rank * 128u) : 0u;
        const uint32_t moe_inter = is_ep2 ? 512u : 256u;
        const bool has_shared = (!is_ep2) || (tp_rank == 0u);
        check(arena.rewind(0u, stream).ok(), "tp2_ep2_f32ar arena rewind");

        std::vector<shelf::gpu::Tensor> owned;
        std::vector<rt::WeightSlot> weights;
        std::vector<rt::StaticParameterSlot> params;

        auto add_bf16_weight = [&](uint32_t rows, uint32_t cols, uint32_t experts,
                                   const std::vector<uint16_t>& data) -> uint32_t {
            owned.push_back(upload_tensor<uint16_t>(arena, {data.size()}, data).release());
            rt::WeightSlot ws{};
            ws.format = shelf::quantization::WeightFormat::Bf16;
            ws.compute = shelf::quantization::ComputePolicy::Default;
            ws.payload.bf16.data = owned.back().data();
            ws.rows = rows;
            ws.cols = cols;
            ws.k_padded = cols;
            ws.experts = experts;
            weights.push_back(ws);
            return static_cast<uint32_t>(weights.size() - 1u);
        };
        auto add_bf16_param = [&](const std::vector<uint16_t>& data) -> uint32_t {
            owned.push_back(upload_tensor<uint16_t>(arena, {data.size()}, data).release());
            rt::StaticParameterSlot ps{};
            ps.device_ptr = owned.back().data();
            ps.elements = data.size();
            params.push_back(ps);
            return static_cast<uint32_t>(params.size() - 1u);
        };

        auto make_const_bf16 = [](size_t n, float v) {
            return std::vector<uint16_t>(n, shelf::f32_to_bf16_rne(v));
        };
        auto make_pattern_bf16 = [](size_t n, float scale, uint32_t salt) {
            std::vector<uint16_t> out(n);
            for (size_t i = 0u; i < n; ++i) {
                uint32_t h = static_cast<uint32_t>(i) * 2654435761u + salt * 2246822519u;
                h ^= h >> 16u;
                h *= 0x85ebca6bu;
                h ^= h >> 13u;
                const float s = (static_cast<float>((h >> 16u) & 0xFFu) / 127.5f) - 1.0f;
                out[i] = shelf::f32_to_bf16_rne(s * scale);
            }
            return out;
        };

        const uint32_t w_embed = add_bf16_weight(kVocab, kH, 1u, make_const_bf16(static_cast<size_t>(kVocab) * kH, embed_val));
        const uint32_t w_hc_down = add_bf16_weight(256u, kW, 1u, make_const_bf16(256ull * kW, 0.001f));
        const uint32_t w_hc_up = add_bf16_weight(kW, 256u, 1u, make_const_bf16(static_cast<size_t>(kW) * 256u, 0.001f));
        const uint32_t w_hc_inject = add_bf16_weight(kHc, kW, 1u, make_const_bf16(static_cast<size_t>(kHc) * kW, 0.0f));
        const uint32_t p_hc_norm = add_bf16_param(make_const_bf16(kW, 0.0f));

        const uint32_t w_gdn_qkv = add_bf16_weight(kGdnQkvFeat, kH, 1u, make_pattern_bf16(static_cast<size_t>(kGdnQkvFeat) * kH, 0.02f, 11u));
        const uint32_t w_gdn_z = add_bf16_weight(kGdnValFeat, kH, 1u, make_pattern_bf16(static_cast<size_t>(kGdnValFeat) * kH, 0.02f, 17u));
        const uint32_t w_gdn_b = add_bf16_weight(16u, kH, 1u, make_const_bf16(16ull * kH, 0.001f));
        const uint32_t w_gdn_a = add_bf16_weight(16u, kH, 1u, make_const_bf16(16ull * kH, 0.001f));
        const uint32_t w_gdn_out = add_bf16_weight(kH, kGdnValFeat, 1u, make_pattern_bf16(static_cast<size_t>(kH) * kGdnValFeat, 0.025f, 29u));

        std::vector<uint16_t> conv_w(static_cast<size_t>(kGdnQkvFeat) * 4u, 0u);
        for (uint32_t c = 0u; c < kGdnQkvFeat; ++c) conv_w[c * 4u + 3u] = shelf::f32_to_bf16_rne(1.0f);
        const uint32_t p_gdn_conv = add_bf16_param(conv_w);
        const uint32_t p_gdn_dt = add_bf16_param(make_const_bf16(16u, 0.0f));
        const uint32_t p_gdn_alog = add_bf16_param(make_const_bf16(16u, 0.0f));
        const uint32_t p_gdn_norm = add_bf16_param(make_const_bf16(128u, 1.0f));

        std::vector<uint16_t> router_w(256ull * kH, 0u);
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t e0 = e;
            const uint32_t e1 = 128u + e;
            for (uint32_t c = 0u; c < kH; ++c) {
                router_w[static_cast<size_t>(e0) * kH + c] = shelf::f32_to_bf16_rne(-0.05f);
                router_w[static_cast<size_t>(e1) * kH + c] = shelf::f32_to_bf16_rne(-0.05f);
            }
        }
        const uint32_t w_router = add_bf16_weight(256u, kH, 1u, router_w);
        const uint32_t w_shared_gate = add_bf16_weight(1u, kH, 1u, make_const_bf16(kH, 0.0f));

        uint32_t w_sh_gate = rt::kNoWeight;
        uint32_t w_sh_up = rt::kNoWeight;
        uint32_t w_sh_down = rt::kNoWeight;
        if (has_shared) {
            const uint32_t shared_inter = is_ep2 ? 512u : 256u;
            const size_t elements = static_cast<size_t>(shared_inter) * kH;
            w_sh_gate = add_bf16_weight(shared_inter, kH, 1u, make_pattern_bf16(elements, 0.02f, 41u));
            w_sh_up = add_bf16_weight(shared_inter, kH, 1u, make_pattern_bf16(elements, 0.02f, 43u));
            w_sh_down = add_bf16_weight(kH, shared_inter, 1u, make_pattern_bf16(elements, 0.15f, 47u));
        }

        const size_t exp_up_elems = static_cast<size_t>(local_experts) * moe_inter * kH;
        const size_t exp_dn_elems = static_cast<size_t>(local_experts) * kH * moe_inter;
        const uint32_t w_exp_gate = add_bf16_weight(moe_inter, kH, local_experts, make_pattern_bf16(exp_up_elems, 0.02f, 53u));
        const uint32_t w_exp_up = add_bf16_weight(moe_inter, kH, local_experts, make_pattern_bf16(exp_up_elems, 0.02f, 59u));
        const uint32_t w_exp_down = add_bf16_weight(kH, moe_inter, local_experts, make_pattern_bf16(exp_dn_elems, 0.15f, 61u));

        shelf::kernel::Qwen4_35bLayerDesc ld{};
        ld.is_gdn = 1u;
        ld.has_ple = 0u;
        ld.state_index = 0u;
        ld.w_attn_hc_down = w_hc_down;
        ld.w_attn_hc_up = w_hc_up;
        ld.w_attn_hc_inject = w_hc_inject;
        ld.p_attn_hc_norm = p_hc_norm;
        ld.w_mlp_hc_down = w_hc_down;
        ld.w_mlp_hc_up = w_hc_up;
        ld.w_mlp_hc_inject = w_hc_inject;
        ld.p_mlp_hc_norm = p_hc_norm;
        ld.w_attn0 = w_gdn_qkv;
        ld.w_attn1 = w_gdn_z;
        ld.w_attn2 = w_gdn_b;
        ld.w_attn3 = w_gdn_a;
        ld.w_attn4 = w_gdn_out;
        ld.p_attn0 = p_gdn_conv;
        ld.p_attn1 = p_gdn_dt;
        ld.p_attn2 = p_gdn_alog;
        ld.p_attn3 = p_gdn_norm;
        ld.w_router = w_router;
        ld.w_shared_gate = w_shared_gate;
        ld.w_shared_gate_proj = w_sh_gate;
        ld.w_shared_up_proj = w_sh_up;
        ld.w_shared_down_proj = w_sh_down;
        ld.w_gate_experts = w_exp_gate;
        ld.w_up_experts = w_exp_up;
        ld.w_down_experts = w_exp_down;

        auto d_layers = upload_tensor<uint8_t>(
            arena, {sizeof(ld)},
            std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(&ld),
                                 reinterpret_cast<const uint8_t*>(&ld) + sizeof(ld))).release();
        auto d_weights = upload_tensor<uint8_t>(
            arena, {weights.size() * sizeof(rt::WeightSlot)},
            std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(weights.data()),
                                 reinterpret_cast<const uint8_t*>(weights.data()) + weights.size() * sizeof(rt::WeightSlot))).release();
        auto d_params = upload_tensor<uint8_t>(
            arena, {params.size() * sizeof(rt::StaticParameterSlot)},
            std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(params.data()),
                                 reinterpret_cast<const uint8_t*>(params.data()) + params.size() * sizeof(rt::StaticParameterSlot))).release();

        std::vector<int32_t> h_toks(m_rows);
        std::vector<uint32_t> h_pos(m_rows);
        std::vector<uint32_t> h_slots(m_rows);
        for (uint32_t m = 0u; m < m_rows; ++m) {
            h_toks[m] = static_cast<int32_t>(m % kVocab);
            h_pos[m] = m % 4u;
            h_slots[m] = m / 4u;
        }
        auto d_toks = upload_tensor<int32_t>(arena, {m_rows}, h_toks).release();
        auto d_pos = upload_tensor<uint32_t>(arena, {m_rows}, h_pos).release();
        auto d_slots = upload_tensor<uint32_t>(arena, {m_rows}, h_slots).release();
        auto d_final = upload_tensor<uint16_t>(arena, {static_cast<size_t>(m_rows) * kH},
                                               std::vector<uint16_t>(static_cast<size_t>(m_rows) * kH, 0u)).release();
        auto d_wide = upload_tensor<uint16_t>(arena, {static_cast<size_t>(m_rows) * kW},
                                              std::vector<uint16_t>(static_cast<size_t>(m_rows) * kW, 0u)).release();
        auto d_ctrl = upload_tensor<uint8_t>(arena, {sizeof(shelf::kernel::Qwen4_35bCtrl)},
                                             std::vector<uint8_t>(sizeof(shelf::kernel::Qwen4_35bCtrl), 0u)).release();
        auto d_vctrl = upload_tensor<uint8_t>(arena, {sizeof(shelf::kernel::Qwen4_35bVerifyCtrl)},
                                              std::vector<uint8_t>(sizeof(shelf::kernel::Qwen4_35bVerifyCtrl), 0u)).release();
        auto d_scratch = allocate_test_buffer(arena, shelf::kernel::kQwen4_35bVerifyTotalFixedScratchBytes, 256u);
        check(d_scratch.ok(), "tp2_ep2_f32ar scratch alloc");
        if (!d_scratch.ok()) return;
        check(hipMemsetAsync(d_scratch.value().data(), 0, shelf::kernel::kQwen4_35bVerifyTotalFixedScratchBytes, stream) == hipSuccess,
              "tp2_ep2_f32ar scratch zero");

        const uint32_t max_seqs = (m_rows + 3u) / 4u;
        auto d_conv_state = upload_tensor<uint16_t>(
            arena, {static_cast<size_t>(max_seqs) * 3u * kGdnQkvFeat},
            std::vector<uint16_t>(static_cast<size_t>(max_seqs) * 3u * kGdnQkvFeat, 0u)).release();
        auto d_rec_state = upload_tensor<float>(
            arena, {static_cast<size_t>(max_seqs) * 16u * 128u * 128u},
            std::vector<float>(static_cast<size_t>(max_seqs) * 16u * 128u * 128u, 0.0f)).release();

        const size_t inbox_bytes = shelf::kernel::kQwen4_35bFgInboxBytes;
        const size_t slot_bytes = shelf::kernel::kQwen4_35bFgSlotBytes;
        const size_t payload_bytes = shelf::kernel::kQwen4_35bFgSlotPayloadBytes;
        std::vector<uint8_t> h_my_inbox(inbox_bytes, 0u);
        auto write_ll_slot = [&](size_t slot_idx, size_t count_bf16, uint16_t raw_bf16) {
            uint8_t* const sbase = h_my_inbox.data() + slot_idx * slot_bytes;
            uint16_t* const p16 = reinterpret_cast<uint16_t*>(sbase);
            uint32_t* const m32 = reinterpret_cast<uint32_t*>(sbase + payload_bytes);
            const uint16_t inv = static_cast<uint16_t>(~raw_bf16);
            for (size_t i = 0u; i < count_bf16; ++i) p16[i] = inv;
            if (inv == 0u) {
                const size_t words16 = count_bf16 / 8u;
                for (size_t k = 0u; k < words16; ++k) m32[k] = 0x8000000Fu;
            }
        };
        std::vector<uint32_t> h_my_flags(8u, 0u);
        const uint16_t peer_attn_bf = shelf::f32_to_bf16_rne(peer_attn_val);
        const uint16_t peer_moe_bf = shelf::f32_to_bf16_rne(peer_moe_val);
        write_ll_slot(1u, static_cast<size_t>(m_rows) * kH, peer_attn_bf);
        write_ll_slot(0u, static_cast<size_t>(m_rows) * kH, peer_moe_bf);
        auto d_my_inbox = upload_tensor<uint8_t>(arena, {inbox_bytes}, h_my_inbox).release();
        auto d_peer_inbox = upload_tensor<uint8_t>(arena, {inbox_bytes}, std::vector<uint8_t>(inbox_bytes, 0u)).release();
        auto d_my_flags = upload_tensor<uint32_t>(arena, {8u}, h_my_flags).release();
        auto d_peer_flags = upload_tensor<uint32_t>(arena, {8u}, std::vector<uint32_t>(8u, 0u)).release();

        shelf::kernel::Qwen4_35bMegakernelArgs args{};
        args.layers = reinterpret_cast<const shelf::kernel::Qwen4_35bLayerDesc*>(d_layers.data());
        args.layer_count = 1u;
        args.eps = 1e-6f;
        args.w_embed = w_embed;
        args.w_mixer_down = w_hc_down;
        args.w_mixer_up = w_hc_up;
        args.p_mixer_norm = p_hc_norm;
        args.weights = reinterpret_cast<const rt::WeightSlot*>(d_weights.data());
        args.params = reinterpret_cast<const rt::StaticParameterSlot*>(d_params.data());
        args.token_ids = d_toks.data<int32_t>();
        args.final_hidden_out = d_final.data<shelf::bf16_t>();
        args.wide_hidden_out = d_wide.data<shelf::bf16_t>();
        args.positions = d_pos.data<uint32_t>();
        args.slots = d_slots.data<uint32_t>();
        args.kv_dtype = shelf::kernel::KVCacheDType::ROTG4;
        args.gdn_state.conv_base = d_conv_state.data<shelf::bf16_t>();
        args.gdn_state.recurrent_base = d_rec_state.data<float>();
        args.gdn_state.max_sequences = max_seqs;
        args.gdn_state.conv_history_stride = kGdnQkvFeat;
        args.gdn_state.conv_layer_stride = 3ull * kGdnQkvFeat;
        args.gdn_state.conv_slot_stride = 3ull * kGdnQkvFeat;
        args.gdn_state.recurrent_layer_stride = 16ull * 128u * 128u;
        args.gdn_state.recurrent_slot_stride = 16ull * 128u * 128u;
        args.ctrl = d_ctrl.data<shelf::kernel::Qwen4_35bCtrl>();
        args.verify_ctrl = d_vctrl.data<shelf::kernel::Qwen4_35bVerifyCtrl>();
        args.scratch = static_cast<uint8_t*>(d_scratch.value().data());
        args.rows = m_rows;
        args.tp_size = 2u;
        args.tp_rank = tp_rank;
        args.gdn_val_heads = 16u;
        args.gdn_key_heads = 8u;
        args.qsa_num_heads = 8u;
        args.qsa_kv_heads = 1u;
        args.moe_inter = moe_inter;
        args.expert_begin = expert_begin;
        args.local_experts = local_experts;
        args.fg_my_inbox = d_my_inbox.data<void>();
        args.fg_peer_inbox = d_peer_inbox.data<void>();
        args.fg_my_flags = d_my_flags.data<uint32_t>();
        args.fg_peer_flags = d_peer_flags.data<uint32_t>();

        const hipError_t lerr = (m_rows == 1u)
            ? shelf::kernel::launch_qwen4_35b_megakernel(args, stream)
            : shelf::kernel::launch_qwen4_35b_verify_megakernel(args, stream);
        check(lerr == hipSuccess, "tp2_ep2_f32ar launch");
        check(hipStreamSynchronize(stream) == hipSuccess, "tp2_ep2_f32ar sync");

        std::vector<uint16_t> h_wide(static_cast<size_t>(m_rows) * kW);
        std::vector<uint8_t> h_peer_out(inbox_bytes);
        std::vector<uint8_t> h_my_after(inbox_bytes);
        std::vector<uint32_t> h_flags_after(8u, 0u);
        check(hipMemcpy(h_wide.data(), d_wide.data(), h_wide.size() * sizeof(uint16_t),
                        hipMemcpyDeviceToHost) == hipSuccess, "tp2_ep2_f32ar copy wide");
        check(hipMemcpy(h_peer_out.data(), d_peer_inbox.data(), h_peer_out.size(),
                        hipMemcpyDeviceToHost) == hipSuccess, "tp2_ep2_f32ar copy peer_out");
        check(hipMemcpy(h_my_after.data(), d_my_inbox.data(), h_my_after.size(),
                        hipMemcpyDeviceToHost) == hipSuccess, "tp2_ep2_f32ar copy my_after");
        check(hipMemcpy(h_flags_after.data(), d_my_flags.data(), h_flags_after.size() * sizeof(uint32_t),
                        hipMemcpyDeviceToHost) == hipSuccess, "tp2_ep2_f32ar copy flags_after");
        check(h_flags_after[4] == 2u, "tp2_ep2_f32ar seq persisted");
        size_t uncleared_bytes = 0u;
        for (size_t bi = 0u; bi < inbox_bytes; ++bi) {
            if (h_my_after[bi] != 0u) ++uncleared_bytes;
        }
        check(uncleared_bytes == 0u, "tp2_ep2_f32ar inbox cleared");

        const auto* peer_slot1 = reinterpret_cast<const uint16_t*>(h_peer_out.data() + slot_bytes);
        const auto* peer_slot0 = reinterpret_cast<const uint16_t*>(h_peer_out.data());
        const uint16_t embed_bf = shelf::f32_to_bf16_rne(embed_val);
        const float embed_f = bf16_to_f32(embed_bf);
        const float p_attn_f = bf16_to_f32(peer_attn_bf);
        const float p_moe_f = bf16_to_f32(peer_moe_bf);
        size_t f32_exact_mismatches = 0u;
        double max_f32_diff = 0.0;
        double max_bf16_round_gap = 0.0;
        for (uint32_t m = 0u; m < m_rows; ++m) {
            for (uint32_t c = 0u; c < kH; ++c) {
                const uint16_t own_attn_bits = static_cast<uint16_t>(~peer_slot1[static_cast<size_t>(m) * kH + c]);
                const uint16_t own_moe_bits = static_cast<uint16_t>(~peer_slot0[static_cast<size_t>(m) * kH + c]);
                const float own_attn = bf16_to_f32(own_attn_bits);
                const float own_moe = bf16_to_f32(own_moe_bits);
                uint16_t ref_bf = 0u;
                if (m_rows == 1u) {
                    const uint16_t ar_attn = shelf::f32_to_bf16_rne(own_attn + p_attn_f);
                    const uint16_t attn_bf = shelf::f32_to_bf16_rne(embed_f + bf16_to_f32(ar_attn) * 1.0f);
                    const uint16_t ar_moe = shelf::f32_to_bf16_rne(own_moe + p_moe_f);
                    ref_bf = shelf::f32_to_bf16_rne(bf16_to_f32(attn_bf) + bf16_to_f32(ar_moe) * 1.0f);
                } else {
                    const uint16_t ref_attn_bf = shelf::f32_to_bf16_rne(embed_f + (own_attn + p_attn_f) * 1.0f);
                    ref_bf = shelf::f32_to_bf16_rne(bf16_to_f32(ref_attn_bf) + (own_moe + p_moe_f) * 1.0f);
                    const uint16_t old_ar_attn = shelf::f32_to_bf16_rne(own_attn + p_attn_f);
                    const uint16_t old_attn_bf = shelf::f32_to_bf16_rne(embed_f + bf16_to_f32(old_ar_attn) * 1.0f);
                    const uint16_t old_ar_moe = shelf::f32_to_bf16_rne(own_moe + p_moe_f);
                    const uint16_t old_bf = shelf::f32_to_bf16_rne(bf16_to_f32(old_attn_bf) + bf16_to_f32(old_ar_moe) * 1.0f);
                    max_bf16_round_gap = std::max(
                        max_bf16_round_gap,
                        std::abs(static_cast<double>(bf16_to_f32(ref_bf)) - static_cast<double>(bf16_to_f32(old_bf))));
                }
                const float ref_f32 = bf16_to_f32(ref_bf);

                for (uint32_t h = 0u; h < kHc; ++h) {
                    const uint16_t got_bf = h_wide[static_cast<size_t>(m) * kW + h * kH + c];
                    if (got_bf != ref_bf) {
                        ++f32_exact_mismatches;
                        max_f32_diff = std::max(max_f32_diff, std::abs(static_cast<double>(bf16_to_f32(got_bf)) - static_cast<double>(ref_f32)));
                    }
                }
            }
        }
        std::printf("[Verify %s M=%u] f32_ar_mismatches=%zu max_f32_diff=%.6f old_bf16_gap=%.6f\n",
                    label, m_rows, f32_exact_mismatches, max_f32_diff, max_bf16_round_gap);
        check(f32_exact_mismatches == 0u, label);
        if (m_rows > 1u) {
            check(max_bf16_round_gap > 0.05, "tp2_ep2_f32ar adversarial cancellation gap");
        }
        if (!is_ep2 && m_rows <= 4u) {
            auto control = upload_tensor<uint32_t>(arena, {2u}, {1u, 0u}).release();
            args.fg_aborted = control.data<uint32_t>();
            args.error_word = args.fg_aborted + 1;
            const hipError_t aborted_launch = (m_rows == 1u)
                ? shelf::kernel::launch_qwen4_35b_megakernel(args, stream)
                : shelf::kernel::launch_qwen4_35b_verify_megakernel(args, stream);
            check(aborted_launch == hipSuccess && hipStreamSynchronize(stream) == hipSuccess,
                  "tp2 missing peer abort drains grid");
            uint32_t error = 0u;
            check(hipMemcpy(&error, args.error_word, sizeof(error), hipMemcpyDeviceToHost) == hipSuccess &&
                  error == static_cast<uint32_t>(rt::ProgramStatus::INVALID_BINDING),
                  "tp2 missing peer reports error");
        }
    };

    run_case("TP2 decode M=1", 1u, false, 0u, 1.5f, 0.25f, -0.5f);
    run_case("EP2 decode M=1", 1u, true, 0u, 1.5f, 0.25f, -0.5f);
    run_case("TP2 attn-cancel", 4u, false, 0u, -128.0f, 128.0f, 0.0f);
    run_case("TP2 moe-cancel", 20u, false, 0u, -64.0f, 0.0f, 64.0f);
    run_case("TP2 verify M=64", 64u, false, 0u, -64.0f, 0.0f, 64.0f);
    run_case("EP2-r0 attn+moe-cancel", 4u, true, 0u, -64.0f, 0.0f, 64.0f);
    run_case("EP2-r1 moe-cancel", 20u, true, 1u, -64.0f, 0.0f, 64.0f);

    {
        check(arena.rewind(0u, stream).ok(), "tp2_ep2_f32ar arena rewind");
        {
            std::vector<shelf::gpu::Tensor> owned;
            std::vector<rt::WeightSlot> weights;
            std::vector<rt::StaticParameterSlot> params;
            auto add_bf16_weight = [&](uint32_t rows, uint32_t cols, uint32_t experts,
                                       const std::vector<uint16_t>& data) -> uint32_t {
                owned.push_back(upload_tensor<uint16_t>(arena, {data.size()}, data).release());
                rt::WeightSlot ws{};
                ws.format = shelf::quantization::WeightFormat::Bf16;
                ws.compute = shelf::quantization::ComputePolicy::Default;
                ws.payload.bf16.data = owned.back().data();
                ws.rows = rows;
                ws.cols = cols;
                ws.k_padded = cols;
                ws.experts = experts;
                weights.push_back(ws);
                return static_cast<uint32_t>(weights.size() - 1u);
            };
            auto add_bf16_param = [&](const std::vector<uint16_t>& data) -> uint32_t {
                owned.push_back(upload_tensor<uint16_t>(arena, {data.size()}, data).release());
                rt::StaticParameterSlot ps{};
                ps.device_ptr = owned.back().data();
                ps.elements = data.size();
                params.push_back(ps);
                return static_cast<uint32_t>(params.size() - 1u);
            };
            auto make_const_bf16 = [](size_t n, float v) {
                return std::vector<uint16_t>(n, shelf::f32_to_bf16_rne(v));
            };
            const uint32_t w_embed = add_bf16_weight(kVocab, kH, 1u, make_const_bf16(static_cast<size_t>(kVocab) * kH, 1.0f));
            const uint32_t w_hc_down = add_bf16_weight(256u, kW, 1u, make_const_bf16(256ull * kW, 0.0f));
            const uint32_t w_hc_up = add_bf16_weight(kW, 256u, 1u, make_const_bf16(static_cast<size_t>(kW) * 256u, 0.0f));
            const uint32_t w_hc_inject = add_bf16_weight(kHc, kW, 1u, make_const_bf16(static_cast<size_t>(kHc) * kW, 0.0f));
            const uint32_t p_hc_norm = add_bf16_param(make_const_bf16(kW, 0.0f));
            const uint32_t w_gdn_qkv = add_bf16_weight(kGdnQkvFeat, kH, 1u, make_const_bf16(static_cast<size_t>(kGdnQkvFeat) * kH, 0.0f));
            const uint32_t w_gdn_z = add_bf16_weight(kGdnValFeat, kH, 1u, make_const_bf16(static_cast<size_t>(kGdnValFeat) * kH, 0.0f));
            const uint32_t w_gdn_b = add_bf16_weight(16u, kH, 1u, make_const_bf16(16ull * kH, 0.0f));
            const uint32_t w_gdn_a = add_bf16_weight(16u, kH, 1u, make_const_bf16(16ull * kH, 0.0f));
            const uint32_t w_gdn_out = add_bf16_weight(kH, kGdnValFeat, 1u, make_const_bf16(static_cast<size_t>(kH) * kGdnValFeat, 0.0f));
            const uint32_t p_gdn_conv = add_bf16_param(make_const_bf16(static_cast<size_t>(kGdnQkvFeat) * 4u, 0.0f));
            const uint32_t p_gdn_dt = add_bf16_param(make_const_bf16(16u, 0.0f));
            const uint32_t p_gdn_alog = add_bf16_param(make_const_bf16(16u, 0.0f));
            const uint32_t p_gdn_norm = add_bf16_param(make_const_bf16(128u, 1.0f));
            const uint32_t w_router = add_bf16_weight(256u, kH, 1u, make_const_bf16(256ull * kH, 0.0f));
            const uint32_t w_shared_gate = add_bf16_weight(1u, kH, 1u, make_const_bf16(kH, 0.0f));
            const uint32_t w_sh_gate = add_bf16_weight(256u, kH, 1u, make_const_bf16(256ull * kH, 0.0f));
            const uint32_t w_sh_up = add_bf16_weight(256u, kH, 1u, make_const_bf16(256ull * kH, 0.0f));
            const uint32_t w_sh_down = add_bf16_weight(kH, 256u, 1u, make_const_bf16(static_cast<size_t>(kH) * 256u, 0.0f));
            const uint32_t w_exp_gate = add_bf16_weight(256u, kH, 256u, make_const_bf16(256ull * 256u * kH, 0.0f));
            const uint32_t w_exp_up = add_bf16_weight(256u, kH, 256u, make_const_bf16(256ull * 256u * kH, 0.0f));
            const uint32_t w_exp_down = add_bf16_weight(kH, 256u, 256u, make_const_bf16(256ull * kH * 256u, 0.0f));

            shelf::kernel::Qwen4_35bLayerDesc ld{};
            ld.is_gdn = 1u;
            ld.w_attn_hc_down = w_hc_down;
            ld.w_attn_hc_up = w_hc_up;
            ld.w_attn_hc_inject = w_hc_inject;
            ld.p_attn_hc_norm = p_hc_norm;
            ld.w_mlp_hc_down = w_hc_down;
            ld.w_mlp_hc_up = w_hc_up;
            ld.w_mlp_hc_inject = w_hc_inject;
            ld.p_mlp_hc_norm = p_hc_norm;
            ld.w_attn0 = w_gdn_qkv;
            ld.w_attn1 = w_gdn_z;
            ld.w_attn2 = w_gdn_b;
            ld.w_attn3 = w_gdn_a;
            ld.w_attn4 = w_gdn_out;
            ld.p_attn0 = p_gdn_conv;
            ld.p_attn1 = p_gdn_dt;
            ld.p_attn2 = p_gdn_alog;
            ld.p_attn3 = p_gdn_norm;
            ld.w_router = w_router;
            ld.w_shared_gate = w_shared_gate;
            ld.w_shared_gate_proj = w_sh_gate;
            ld.w_shared_up_proj = w_sh_up;
            ld.w_shared_down_proj = w_sh_down;
            ld.w_gate_experts = w_exp_gate;
            ld.w_up_experts = w_exp_up;
            ld.w_down_experts = w_exp_down;

            auto d_layers = upload_tensor<uint8_t>(
                arena, {sizeof(ld)},
                std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(&ld),
                                     reinterpret_cast<const uint8_t*>(&ld) + sizeof(ld))).release();
            auto d_weights = upload_tensor<uint8_t>(
                arena, {weights.size() * sizeof(rt::WeightSlot)},
                std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(weights.data()),
                                     reinterpret_cast<const uint8_t*>(weights.data()) + weights.size() * sizeof(rt::WeightSlot))).release();
            auto d_params = upload_tensor<uint8_t>(
                arena, {params.size() * sizeof(rt::StaticParameterSlot)},
                std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(params.data()),
                                     reinterpret_cast<const uint8_t*>(params.data()) + params.size() * sizeof(rt::StaticParameterSlot))).release();
            auto d_toks = upload_tensor<int32_t>(arena, {2u}, {0, 1}).release();
            auto d_pos = upload_tensor<uint32_t>(arena, {2u}, {0u, 1u}).release();
            auto d_slots = upload_tensor<uint32_t>(arena, {2u}, {0u, 0u}).release();
            auto d_final = upload_tensor<uint16_t>(arena, {2u * kH}, std::vector<uint16_t>(2u * kH, 0u)).release();
            auto d_wide = upload_tensor<uint16_t>(arena, {2u * kW}, std::vector<uint16_t>(2u * kW, 0u)).release();
            auto d_ctrl = upload_tensor<uint8_t>(arena, {sizeof(shelf::kernel::Qwen4_35bCtrl)},
                                                 std::vector<uint8_t>(sizeof(shelf::kernel::Qwen4_35bCtrl), 0u)).release();
            auto d_vctrl = upload_tensor<uint8_t>(
                arena, {sizeof(shelf::kernel::Qwen4_35bVerifyCtrl)},
                std::vector<uint8_t>(sizeof(shelf::kernel::Qwen4_35bVerifyCtrl), 0u)).release();
            auto d_scratch = allocate_test_buffer(arena, shelf::kernel::kQwen4_35bVerifyTotalFixedScratchBytes, 256u);
            check(d_scratch.ok(), "tp2_mask_test scratch alloc");
            check(hipMemsetAsync(d_scratch.value().data(), 0, shelf::kernel::kQwen4_35bVerifyTotalFixedScratchBytes, stream) == hipSuccess,
                  "tp2_mask_test scratch zero");
            auto d_conv_state = upload_tensor<uint16_t>(arena, {3u * kGdnQkvFeat}, std::vector<uint16_t>(3u * kGdnQkvFeat, 0u)).release();
            auto d_rec_state = upload_tensor<float>(arena, {16u * 128u * 128u}, std::vector<float>(16u * 128u * 128u, 0.0f)).release();

            const size_t inbox_bytes = shelf::kernel::kQwen4_35bFgInboxBytes;
            const size_t slot_bytes = shelf::kernel::kQwen4_35bFgSlotBytes;
            const size_t payload_bytes = shelf::kernel::kQwen4_35bFgSlotPayloadBytes;
            std::vector<uint8_t> h_my_inbox(inbox_bytes, 0u);
            for (size_t s = 0u; s < 2u; ++s) {
                uint8_t* const sbase = h_my_inbox.data() + s * slot_bytes;
                uint32_t* const p32 = reinterpret_cast<uint32_t*>(sbase);
                uint32_t* const m32 = reinterpret_cast<uint32_t*>(sbase + payload_bytes);
                for (uint32_t w = 0u; w < 512u; ++w) {
                    const uint32_t zmask = (w & 15u);
                    for (uint32_t l = 0u; l < 4u; ++l) {
                        const bool is_zero = ((zmask >> l) & 1u) != 0u;
                        p32[w * 4u + l] = is_zero ? 0u : ~0x3F803F80u;
                    }
                    if (zmask != 0u) m32[w] = 0x80000000u | zmask;
                }
            }
            auto d_my_inbox = upload_tensor<uint8_t>(arena, {inbox_bytes}, h_my_inbox).release();
            auto d_peer_inbox = upload_tensor<uint8_t>(arena, {inbox_bytes}, std::vector<uint8_t>(inbox_bytes, 0u)).release();
            auto d_my_flags = upload_tensor<uint32_t>(arena, {8u}, std::vector<uint32_t>(8u, 0u)).release();
            auto d_peer_flags = upload_tensor<uint32_t>(arena, {8u}, std::vector<uint32_t>(8u, 0u)).release();

            shelf::kernel::Qwen4_35bMegakernelArgs args{};
            args.layers = reinterpret_cast<const shelf::kernel::Qwen4_35bLayerDesc*>(d_layers.data());
            args.layer_count = 1u;
            args.eps = 1e-6f;
            args.w_embed = w_embed;
            args.w_mixer_down = w_hc_down;
            args.w_mixer_up = w_hc_up;
            args.p_mixer_norm = p_hc_norm;
            args.weights = reinterpret_cast<const rt::WeightSlot*>(d_weights.data());
            args.params = reinterpret_cast<const rt::StaticParameterSlot*>(d_params.data());
            args.token_ids = d_toks.data<int32_t>();
            args.final_hidden_out = d_final.data<shelf::bf16_t>();
            args.wide_hidden_out = d_wide.data<shelf::bf16_t>();
            args.positions = d_pos.data<uint32_t>();
            args.slots = d_slots.data<uint32_t>();
            args.kv_dtype = shelf::kernel::KVCacheDType::ROTG4;
            args.gdn_state.conv_base = d_conv_state.data<shelf::bf16_t>();
            args.gdn_state.recurrent_base = d_rec_state.data<float>();
            args.gdn_state.max_sequences = 1u;
            args.gdn_state.conv_history_stride = kGdnQkvFeat;
            args.gdn_state.conv_layer_stride = 3ull * kGdnQkvFeat;
            args.gdn_state.conv_slot_stride = 3ull * kGdnQkvFeat;
            args.gdn_state.recurrent_layer_stride = 16ull * 128u * 128u;
            args.gdn_state.recurrent_slot_stride = 16ull * 128u * 128u;
            args.ctrl = d_ctrl.data<shelf::kernel::Qwen4_35bCtrl>();
            args.verify_ctrl = d_vctrl.data<shelf::kernel::Qwen4_35bVerifyCtrl>();
            args.scratch = static_cast<uint8_t*>(d_scratch.value().data());
            args.rows = 2u;
            args.tp_size = 2u;
            args.tp_rank = 0u;
            args.gdn_val_heads = 16u;
            args.gdn_key_heads = 8u;
            args.qsa_num_heads = 8u;
            args.qsa_kv_heads = 1u;
            args.moe_inter = 256u;
            args.expert_begin = 0u;
            args.local_experts = 256u;
            args.fg_my_inbox = d_my_inbox.data<void>();
            args.fg_peer_inbox = d_peer_inbox.data<void>();
            args.fg_my_flags = d_my_flags.data<uint32_t>();
            args.fg_peer_flags = d_peer_flags.data<uint32_t>();

            check(shelf::kernel::launch_qwen4_35b_verify_megakernel(args, stream) == hipSuccess, "tp2_mask_test launch");
            check(hipStreamSynchronize(stream) == hipSuccess, "tp2_mask_test sync");
            std::vector<uint8_t> h_my_after(inbox_bytes);
            check(hipMemcpy(h_my_after.data(), d_my_inbox.data(), inbox_bytes, hipMemcpyDeviceToHost) == hipSuccess,
                  "tp2_mask_test copy my_after");
            size_t uncleared = 0u;
            for (uint8_t b : h_my_after) {
                if (b != 0u) ++uncleared;
            }
            check(uncleared == 0u, "tp2_mask_test all payload+mask cleared");
            std::printf("[TP2 LL mask edge-case M=2] uncleared_bytes=%zu\n", uncleared);
        }
    }
    check(arena.shutdown().ok(), "tp2_ep2_f32ar arena shutdown");

    {
        int dev_count = 0;
        int p2p_01 = 0;
        int p2p_10 = 0;
        if (hipGetDeviceCount(&dev_count) == hipSuccess && dev_count >= 2 &&
            hipDeviceCanAccessPeer(&p2p_01, 0, 1) == hipSuccess && p2p_01 != 0 &&
            hipDeviceCanAccessPeer(&p2p_10, 1, 0) == hipSuccess && p2p_10 != 0) {
            (void)hipSetDevice(0);
            (void)hipDeviceEnablePeerAccess(1, 0);
            (void)hipGetLastError();
            (void)hipSetDevice(1);
            (void)hipDeviceEnablePeerAccess(0, 0);
            (void)hipGetLastError();
            (void)hipSetDevice(0);

            constexpr uint32_t kRounds = 128u;
            constexpr uint32_t first_seq = UINT32_MAX - 7u;
            constexpr uint64_t first_arrival = UINT64_MAX - 7u;
            const size_t inbox_bytes = shelf::kernel::kQwen4_35bFgInboxBytes;
            void* fg_inbox[2]{nullptr, nullptr};
            uint32_t* fg_flags[2]{nullptr, nullptr};
            hipStream_t streams[2]{nullptr, nullptr};
            uint32_t* aborted = nullptr;
            uint32_t* abort_device[2]{};
            bool alloc_ok = check_allocation(
                hipHostMalloc(reinterpret_cast<void**>(&aborted), sizeof(uint32_t),
                              hipHostMallocMapped | hipHostMallocCoherent), sizeof(uint32_t));
            for (int r = 0; alloc_ok && r < 2; ++r) {
                if (hipSetDevice(r) != hipSuccess ||
                    hipHostGetDevicePointer(reinterpret_cast<void**>(&abort_device[r]), aborted, 0) != hipSuccess ||
                    hipStreamCreateWithFlags(&streams[r], hipStreamNonBlocking) != hipSuccess ||
                    !check_allocation(hipExtMallocWithFlags(&fg_inbox[r], inbox_bytes, hipDeviceMallocFinegrained), inbox_bytes) ||
                    hipMemset(fg_inbox[r], 0, inbox_bytes) != hipSuccess ||
                    !check_allocation(hipExtMallocWithFlags(reinterpret_cast<void**>(&fg_flags[r]),
                                                                8u * sizeof(uint32_t), hipDeviceMallocFinegrained),
                                      8u * sizeof(uint32_t)) ||
                    hipMemset(fg_flags[r], 0, 8u * sizeof(uint32_t)) != hipSuccess) {
                    alloc_ok = false;
                }
            }
            check(alloc_ok, "tp2_live_p2p alloc");

            if (alloc_ok) {
                auto run_live_p2p = [&](const char* label, uint32_t m_rows) {
                    const int initial_failures = context.failed;
                    std::atomic_ref<uint32_t> abort_flag(*aborted);
                    abort_flag.store(0u, std::memory_order_release);
                    struct RankEnv {
                        std::optional<shelf::gpu::GpuArena> arena;
                        std::vector<shelf::gpu::Tensor> owned;
                        shelf::gpu::Tensor d_layers;
                        shelf::gpu::Tensor d_weights;
                        shelf::gpu::Tensor d_params;
                        shelf::gpu::Tensor d_toks;
                        shelf::gpu::Tensor d_pos;
                        shelf::gpu::Tensor d_slots;
                        shelf::gpu::Tensor d_final;
                        shelf::gpu::Tensor d_wide;
                        shelf::gpu::Tensor d_ctrl;
                        shelf::gpu::Tensor d_vctrl;
                        shelf::gpu::Tensor d_conv_state;
                        shelf::gpu::Tensor d_rec_state;
                        void* d_scratch = nullptr;
                        shelf::kernel::Qwen4_35bMegakernelArgs args{};
                    };
                    std::vector<RankEnv> envs(2);
                    for (int r = 0; r < 2; ++r) {
                        check(hipSetDevice(r) == hipSuccess, "tp2_live_p2p setDevice");
                        check(hipMemset(fg_inbox[r], 0, inbox_bytes) == hipSuccess, "tp2_live_p2p zero inbox");
                        check(hipMemset(fg_flags[r], 0, 8u * sizeof(uint32_t)) == hipSuccess, "tp2_live_p2p zero flags");
                        check(hipMemcpy(fg_flags[r] + 4u, &first_seq, sizeof(first_seq),
                                        hipMemcpyHostToDevice) == hipSuccess, "tp2_live_p2p seed wrap");
                        auto arena_res = create_test_arena(r, 1024ull * 1024ull * 1024ull);
                        check(arena_res.ok(), "tp2_live_p2p arena");
                        if (!arena_res.ok()) return;
                        envs[r].arena.emplace(arena_res.release());
                        auto& arena = *envs[r].arena;
                        std::vector<rt::WeightSlot> weights;
                        std::vector<rt::StaticParameterSlot> params;
                        auto add_w = [&](uint32_t rows, uint32_t cols, uint32_t experts,
                                         const std::vector<uint16_t>& data) -> uint32_t {
                            envs[r].owned.push_back(upload_tensor<uint16_t>(arena, {data.size()}, data).release());
                            rt::WeightSlot ws{};
                            ws.format = shelf::quantization::WeightFormat::Bf16;
                            ws.compute = shelf::quantization::ComputePolicy::Default;
                            ws.payload.bf16.data = envs[r].owned.back().data();
                            ws.rows = rows;
                            ws.cols = cols;
                            ws.k_padded = cols;
                            ws.experts = experts;
                            weights.push_back(ws);
                            return static_cast<uint32_t>(weights.size() - 1u);
                        };
                        auto add_p = [&](const std::vector<uint16_t>& data) -> uint32_t {
                            envs[r].owned.push_back(upload_tensor<uint16_t>(arena, {data.size()}, data).release());
                            rt::StaticParameterSlot ps{};
                            ps.device_ptr = envs[r].owned.back().data();
                            ps.elements = data.size();
                            params.push_back(ps);
                            return static_cast<uint32_t>(params.size() - 1u);
                        };
                        auto make_c = [](size_t n, float v) {
                            return std::vector<uint16_t>(n, shelf::f32_to_bf16_rne(v));
                        };
                        const float rank_scale = (r == 0) ? 0.015f : -0.008f;
                        const uint32_t w_embed = add_w(kVocab, kH, 1u, make_c(static_cast<size_t>(kVocab) * kH, 1.0f));
                        const uint32_t w_hc_down = add_w(256u, kW, 1u, make_c(256ull * kW, 0.001f));
                        const uint32_t w_hc_up = add_w(kW, 256u, 1u, make_c(static_cast<size_t>(kW) * 256u, 0.001f));
                        const uint32_t w_hc_inject = add_w(kHc, kW, 1u, make_c(static_cast<size_t>(kHc) * kW, 0.0f));
                        const uint32_t p_hc_norm = add_p(make_c(kW, 0.0f));
                        const uint32_t w_gdn_qkv = add_w(kGdnQkvFeat, kH, 1u, make_c(static_cast<size_t>(kGdnQkvFeat) * kH, rank_scale));
                        const uint32_t w_gdn_z = add_w(kGdnValFeat, kH, 1u, make_c(static_cast<size_t>(kGdnValFeat) * kH, rank_scale));
                        const uint32_t w_gdn_b = add_w(16u, kH, 1u, make_c(16ull * kH, 0.001f));
                        const uint32_t w_gdn_a = add_w(16u, kH, 1u, make_c(16ull * kH, 0.001f));
                        const uint32_t w_gdn_out = add_w(kH, kGdnValFeat, 1u, make_c(static_cast<size_t>(kH) * kGdnValFeat, rank_scale));
                        std::vector<uint16_t> conv_w(static_cast<size_t>(kGdnQkvFeat) * 4u, 0u);
                        for (uint32_t c = 0u; c < kGdnQkvFeat; ++c) conv_w[c * 4u + 3u] = shelf::f32_to_bf16_rne(1.0f);
                        const uint32_t p_gdn_conv = add_p(conv_w);
                        const uint32_t p_gdn_dt = add_p(make_c(16u, 0.0f));
                        const uint32_t p_gdn_alog = add_p(make_c(16u, 0.0f));
                        const uint32_t p_gdn_norm = add_p(make_c(128u, 1.0f));
                        const uint32_t w_router = add_w(256u, kH, 1u, make_c(256ull * kH, 0.0f));
                        const uint32_t w_shared_gate = add_w(1u, kH, 1u, make_c(kH, 0.0f));
                        const uint32_t w_sh_gate = add_w(256u, kH, 1u, make_c(256ull * kH, rank_scale));
                        const uint32_t w_sh_up = add_w(256u, kH, 1u, make_c(256ull * kH, rank_scale));
                        const uint32_t w_sh_down = add_w(kH, 256u, 1u, make_c(static_cast<size_t>(kH) * 256u, rank_scale));
                        const uint32_t w_exp_gate = add_w(256u, kH, 256u, make_c(256ull * 256u * kH, rank_scale));
                        const uint32_t w_exp_up = add_w(256u, kH, 256u, make_c(256ull * 256u * kH, rank_scale));
                        const uint32_t w_exp_down = add_w(kH, 256u, 256u, make_c(256ull * kH * 256u, rank_scale));

                        shelf::kernel::Qwen4_35bLayerDesc ld{};
                        ld.is_gdn = 1u;
                        ld.w_attn_hc_down = w_hc_down;
                        ld.w_attn_hc_up = w_hc_up;
                        ld.w_attn_hc_inject = w_hc_inject;
                        ld.p_attn_hc_norm = p_hc_norm;
                        ld.w_mlp_hc_down = w_hc_down;
                        ld.w_mlp_hc_up = w_hc_up;
                        ld.w_mlp_hc_inject = w_hc_inject;
                        ld.p_mlp_hc_norm = p_hc_norm;
                        ld.w_attn0 = w_gdn_qkv;
                        ld.w_attn1 = w_gdn_z;
                        ld.w_attn2 = w_gdn_b;
                        ld.w_attn3 = w_gdn_a;
                        ld.w_attn4 = w_gdn_out;
                        ld.p_attn0 = p_gdn_conv;
                        ld.p_attn1 = p_gdn_dt;
                        ld.p_attn2 = p_gdn_alog;
                        ld.p_attn3 = p_gdn_norm;
                        ld.w_router = w_router;
                        ld.w_shared_gate = w_shared_gate;
                        ld.w_shared_gate_proj = w_sh_gate;
                        ld.w_shared_up_proj = w_sh_up;
                        ld.w_shared_down_proj = w_sh_down;
                        ld.w_gate_experts = w_exp_gate;
                        ld.w_up_experts = w_exp_up;
                        ld.w_down_experts = w_exp_down;

                        envs[r].d_layers = upload_tensor<uint8_t>(
                            arena, {sizeof(ld)},
                            std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(&ld),
                                                 reinterpret_cast<const uint8_t*>(&ld) + sizeof(ld))).release();
                        envs[r].d_weights = upload_tensor<uint8_t>(
                            arena, {weights.size() * sizeof(rt::WeightSlot)},
                            std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(weights.data()),
                                                 reinterpret_cast<const uint8_t*>(weights.data()) + weights.size() * sizeof(rt::WeightSlot))).release();
                        envs[r].d_params = upload_tensor<uint8_t>(
                            arena, {params.size() * sizeof(rt::StaticParameterSlot)},
                            std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(params.data()),
                                                 reinterpret_cast<const uint8_t*>(params.data()) + params.size() * sizeof(rt::StaticParameterSlot))).release();
                        std::vector<int32_t> h_toks(m_rows, 0);
                        std::vector<uint32_t> h_pos(m_rows);
                        std::vector<uint32_t> h_slots(m_rows, 0u);
                        for (uint32_t m = 0u; m < m_rows; ++m) h_pos[m] = m;
                        envs[r].d_toks = upload_tensor<int32_t>(arena, {m_rows}, h_toks).release();
                        envs[r].d_pos = upload_tensor<uint32_t>(arena, {m_rows}, h_pos).release();
                        envs[r].d_slots = upload_tensor<uint32_t>(arena, {m_rows}, h_slots).release();
                        envs[r].d_final = upload_tensor<uint16_t>(arena, {static_cast<size_t>(m_rows) * kH},
                                                                  std::vector<uint16_t>(static_cast<size_t>(m_rows) * kH, 0u)).release();
                        envs[r].d_wide = upload_tensor<uint16_t>(arena, {static_cast<size_t>(m_rows) * kW},
                                                                 std::vector<uint16_t>(static_cast<size_t>(m_rows) * kW, 0u)).release();
                        envs[r].d_ctrl = upload_tensor<uint8_t>(arena, {sizeof(shelf::kernel::Qwen4_35bCtrl)},
                                                                std::vector<uint8_t>(sizeof(shelf::kernel::Qwen4_35bCtrl), 0u)).release();
                        envs[r].d_vctrl = upload_tensor<uint8_t>(arena, {sizeof(shelf::kernel::Qwen4_35bVerifyCtrl)},
                                                                 std::vector<uint8_t>(sizeof(shelf::kernel::Qwen4_35bVerifyCtrl), 0u)).release();
                        auto d_sc = allocate_test_buffer(arena, shelf::kernel::kQwen4_35bVerifyTotalFixedScratchBytes, 256u);
                        check(d_sc.ok(), "tp2_live_p2p scratch");
                        if (!d_sc.ok()) return;
                        envs[r].d_scratch = d_sc.value().data();
                        check(hipMemset(envs[r].d_scratch, 0, shelf::kernel::kQwen4_35bVerifyTotalFixedScratchBytes) == hipSuccess,
                              "tp2_live_p2p scratch zero");
                        envs[r].d_conv_state = upload_tensor<uint16_t>(arena, {3u * kGdnQkvFeat},
                                                                       std::vector<uint16_t>(3u * kGdnQkvFeat, 0u)).release();
                        envs[r].d_rec_state = upload_tensor<float>(arena, {16u * 128u * 128u},
                                                                   std::vector<float>(16u * 128u * 128u, 0.0f)).release();

                        auto& a = envs[r].args;
                        a.layers = reinterpret_cast<const shelf::kernel::Qwen4_35bLayerDesc*>(envs[r].d_layers.data());
                        a.layer_count = 1u;
                        a.eps = 1e-6f;
                        a.w_embed = w_embed;
                        a.w_mixer_down = w_hc_down;
                        a.w_mixer_up = w_hc_up;
                        a.p_mixer_norm = p_hc_norm;
                        a.weights = reinterpret_cast<const rt::WeightSlot*>(envs[r].d_weights.data());
                        a.params = reinterpret_cast<const rt::StaticParameterSlot*>(envs[r].d_params.data());
                        a.token_ids = envs[r].d_toks.data<int32_t>();
                        a.final_hidden_out = envs[r].d_final.data<shelf::bf16_t>();
                        a.wide_hidden_out = envs[r].d_wide.data<shelf::bf16_t>();
                        a.positions = envs[r].d_pos.data<uint32_t>();
                        a.slots = envs[r].d_slots.data<uint32_t>();
                        a.kv_dtype = shelf::kernel::KVCacheDType::ROTG4;
                        a.gdn_state.conv_base = envs[r].d_conv_state.data<shelf::bf16_t>();
                        a.gdn_state.recurrent_base = envs[r].d_rec_state.data<float>();
                        a.gdn_state.max_sequences = 1u;
                        a.gdn_state.conv_history_stride = kGdnQkvFeat;
                        a.gdn_state.conv_layer_stride = 3ull * kGdnQkvFeat;
                        a.gdn_state.conv_slot_stride = 3ull * kGdnQkvFeat;
                        a.gdn_state.recurrent_layer_stride = 16ull * 128u * 128u;
                        a.gdn_state.recurrent_slot_stride = 16ull * 128u * 128u;
                        a.ctrl = envs[r].d_ctrl.data<shelf::kernel::Qwen4_35bCtrl>();
                        a.verify_ctrl = envs[r].d_vctrl.data<shelf::kernel::Qwen4_35bVerifyCtrl>();
                        a.scratch = static_cast<uint8_t*>(envs[r].d_scratch);
                        a.rows = m_rows;
                        a.tp_size = 2u;
                        a.tp_rank = static_cast<uint32_t>(r);
                        a.gdn_val_heads = 16u;
                        a.gdn_key_heads = 8u;
                        a.qsa_num_heads = 8u;
                        a.qsa_kv_heads = 1u;
                        a.moe_inter = 256u;
                        a.expert_begin = 0u;
                        a.local_experts = 256u;
                        a.fg_my_inbox = fg_inbox[r];
                        a.fg_peer_inbox = fg_inbox[1 - r];
                        a.fg_my_flags = fg_flags[r];
                        a.fg_peer_flags = fg_flags[1 - r];
                        a.fg_aborted = abort_device[r];
                        a.error_word = fg_flags[r] + 5u;
                    }

                    const int32_t invalid = -1;
                    check(hipMemcpy(envs[1].d_toks.data<void>(), &invalid, sizeof(invalid), hipMemcpyHostToDevice) == hipSuccess,
                          "tp2_live_p2p invalid token");
                    auto launch = [&](int r) {
                        check(hipSetDevice(r) == hipSuccess, "tp2_live_p2p launch setDevice");
                        const auto err = m_rows == 1u
                            ? shelf::kernel::launch_qwen4_35b_megakernel(envs[r].args, streams[r])
                            : shelf::kernel::launch_qwen4_35b_verify_megakernel(envs[r].args, streams[r]);
                        if (!context.check(err == hipSuccess, "tp2_live_p2p launch"))
                            abort_flag.store(1u, std::memory_order_release);
                    };
                    launch(0);
                    launch(1);
                    for (int r = 0; r < 2; ++r) {
                        check(hipSetDevice(r) == hipSuccess, "tp2_live_p2p abort setDevice");
                        check(hipStreamSynchronize(streams[r]) == hipSuccess, "tp2_live_p2p abort drain");
                        uint32_t error = 0u;
                        check(hipMemcpy(&error, envs[r].args.error_word, sizeof(error), hipMemcpyDeviceToHost) == hipSuccess &&
                              error == static_cast<uint32_t>(rt::ProgramStatus::INVALID_BINDING),
                              "tp2_live_p2p abort detected");
                    }
                    check(abort_flag.load(std::memory_order_acquire) == 1u, "tp2_live_p2p abort signalled");
                    if (context.failed != initial_failures) return;
                    abort_flag.store(0u, std::memory_order_release);
                    for (int r = 0; r < 2; ++r) {
                        check(hipSetDevice(r) == hipSuccess, "tp2_live_p2p reset setDevice");
                        auto zero = [&](void* ptr, size_t bytes) {
                            check(hipMemsetAsync(ptr, 0, bytes, streams[r]) == hipSuccess, "tp2_live_p2p reset");
                        };
                        auto& e = envs[r];
                        zero(fg_inbox[r], inbox_bytes);
                        zero(fg_flags[r], 8u * sizeof(uint32_t));
                        zero(e.d_toks.data<void>(), m_rows * sizeof(int32_t));
                        zero(e.d_ctrl.data<void>(), sizeof(shelf::kernel::Qwen4_35bCtrl));
                        zero(e.d_vctrl.data<void>(), sizeof(shelf::kernel::Qwen4_35bVerifyCtrl));
                        zero(e.d_conv_state.data<void>(), 3u * kGdnQkvFeat * sizeof(uint16_t));
                        zero(e.d_rec_state.data<void>(), 16u * 128u * 128u * sizeof(float));
                        zero(e.d_scratch, shelf::kernel::kQwen4_35bVerifyTotalFixedScratchBytes);
                        check(hipStreamSynchronize(streams[r]) == hipSuccess, "tp2_live_p2p reset sync");
                        check(hipMemcpy(fg_flags[r] + 4u, &first_seq, sizeof(first_seq),
                                        hipMemcpyHostToDevice) == hipSuccess, "tp2_live_p2p reseed wrap");
                        check(hipMemcpy(&e.args.ctrl->tp_ar_arrived, &first_arrival, sizeof(first_arrival),
                                        hipMemcpyHostToDevice) == hipSuccess, "tp2_live_p2p reseed arrivals");
                    }

                    if (context.failed != initial_failures) return;
                    std::fprintf(stderr, "[P2P %s] abort detected, restarting %u rounds\n", label, kRounds);
                    for (uint32_t round = 0u; round < kRounds; ++round) {
                        for (int i = 0; i < 2; ++i) {
                            const int r = i ^ static_cast<int>(round & 1u);
                            launch(r);
                        }
                    }
                    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                    for (int r = 0; r < 2; ++r) {
                        if (!context.check(hipSetDevice(r) == hipSuccess, "tp2_live_p2p sync setDevice")) {
                            abort_flag.store(1u, std::memory_order_release);
                            continue;
                        }
                        while (hipStreamQuery(streams[r]) == hipErrorNotReady) {
                            if (std::chrono::steady_clock::now() >= deadline) {
                                abort_flag.store(1u, std::memory_order_release);
                                check(false, "tp2_live_p2p timeout");
                                break;
                            }
                            std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        }
                        const auto err = hipStreamSynchronize(streams[r]);
                        if (err != hipSuccess) {
                            abort_flag.store(1u, std::memory_order_release);
                            std::fprintf(stderr, "[P2P %s] rank=%d sync: %s\n", label, r, hipGetErrorString(err));
                            check(false, "tp2_live_p2p sync");
                        }
                    }
                    check(abort_flag.load(std::memory_order_acquire) == 0u, "tp2_live_p2p resumed without abort");
                    if (context.failed != initial_failures) return;

                    std::vector<uint16_t> wide0(static_cast<size_t>(m_rows) * kW);
                    std::vector<uint16_t> wide1(static_cast<size_t>(m_rows) * kW);
                    size_t rank_diffs = 0u;
                    size_t uncleared = 0u;
                    for (int r = 0; r < 2; ++r) {
                        check(hipSetDevice(r) == hipSuccess, "tp2_live_p2p readback setDevice");
                        auto& wdst = (r == 0) ? wide0 : wide1;
                        check(hipMemcpy(wdst.data(), envs[r].d_wide.data(),
                                        wdst.size() * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess,
                              "tp2_live_p2p copy wide");
                        std::vector<uint32_t> hf(8u, 0u);
                        check(hipMemcpy(hf.data(), fg_flags[r], 8u * sizeof(uint32_t),
                                        hipMemcpyDeviceToHost) == hipSuccess, "tp2_live_p2p copy flags");
                        check(hf[5] == 0u, "tp2_live_p2p resumed without error");
                        check(hf[4] == first_seq + kRounds * 2u, "tp2_live_p2p seq rounds");
                        uint64_t arrivals = 0u;
                        check(hipMemcpy(&arrivals, &envs[r].args.ctrl->tp_ar_arrived, sizeof(arrivals),
                                        hipMemcpyDeviceToHost) == hipSuccess, "tp2_live_p2p read arrivals");
                        check(arrivals == first_arrival + (m_rows == 1u ? kRounds * 16u : 0u),
                              "tp2_live_p2p arrival rounds");
                        std::vector<uint8_t> hi(inbox_bytes, 0u);
                        check(hipMemcpy(hi.data(), fg_inbox[r], hi.size(),
                                        hipMemcpyDeviceToHost) == hipSuccess, "tp2_live_p2p copy inbox");
                        for (uint8_t b : hi) {
                            if (b != 0u) ++uncleared;
                        }
                        check(envs[r].arena->shutdown().ok(), "tp2_live_p2p arena shutdown");
                    }
                    if (context.failed != initial_failures) return;
                    for (size_t i = 0u; i < wide0.size(); ++i) {
                        if (wide0[i] != wide1[i]) ++rank_diffs;
                    }
                    std::printf("[Live 2-GPU P2P %s M=%u rounds=%u] rank_diffs=%zu uncleared=%zu\n",
                                label, m_rows, kRounds, rank_diffs, uncleared);
                    check(rank_diffs == 0u, label);
                    check(uncleared == 0u, "tp2_live_p2p inbox cleared");
                };

                const int before = context.failed;
                run_live_p2p("Decode", 1u);
                for (uint32_t rows : {2u, 7u, 8u, 9u, 16u, 17u}) {
                    if (context.failed != before) break;
                    run_live_p2p("Verify", rows);
                }
            }
            for (int r = 0; r < 2; ++r) {
                (void)hipSetDevice(r);
                if (fg_inbox[r]) check(hipFree(fg_inbox[r]) == hipSuccess, "tp2_live_p2p free inbox");
                if (fg_flags[r]) check(hipFree(fg_flags[r]) == hipSuccess, "tp2_live_p2p free flags");
                if (streams[r]) check(hipStreamDestroy(streams[r]) == hipSuccess, "tp2_live_p2p destroy stream");
            }
            (void)hipSetDevice(0);
            if (aborted) check(hipHostFree(aborted) == hipSuccess, "tp2_live_p2p free abort flag");
        }
    }
}

void test_tp4_allreduce_f32_precision_and_p2p(hipStream_t stream) {
    constexpr uint32_t kVocab = 32u;
    constexpr uint32_t kH = shelf::kernel::kQwen4_35bHidden;
    constexpr uint32_t kW = shelf::kernel::kQwen4_35bWidth;
    constexpr uint32_t kHc = shelf::kernel::kQwen4_35bHc;
    constexpr uint32_t kGdnKeyFeat = 4u * 128u;
    constexpr uint32_t kGdnValFeat = 8u * 128u;
    constexpr uint32_t kGdnQkvFeat = 2u * kGdnKeyFeat + kGdnValFeat;
    constexpr uint32_t kMoeInter = 128u;
    constexpr uint64_t kFg4SlotStrideU4 = 4ull * 64ull * 512ull;
    constexpr uint64_t kFg4RankStrideU4 = 64ull * 512ull;
    constexpr uint64_t kFg4RowStrideU4 = 512ull;
    constexpr size_t kFg4InboxBytes = 4ull * 4ull * 64ull * 512ull * 16ull;
    constexpr size_t kFg4FlagsU32 = 64ull * 4ull * 4ull * 16ull;
    constexpr size_t kFg4SeqU32 = 64ull;

    auto bf16_to_f32 = [](uint16_t bits) -> float {
        return __bfloat162float(__ushort_as_bfloat16(bits));
    };

    auto shared_arena_res = create_test_arena(0, 1536ull * 1024ull * 1024ull);
    check(shared_arena_res.ok(), "tp4_synth arena create");
    if (!shared_arena_res.ok()) return;
    shelf::gpu::GpuArena arena = shared_arena_res.release();

    auto run_synth_case = [&](const char* label, uint32_t m_rows, uint32_t self_rank,
                              shelf::kernel::KVCacheDType kv_dtype, uint32_t init_seq,
                              uint32_t num_steps, float embed_val,
                              const float (&peer_attn)[4], const float (&peer_moe)[4], bool project = false) {
        check(arena.rewind(0u, stream).ok(), "tp4_synth arena rewind");

        std::vector<shelf::gpu::Tensor> owned;
        std::vector<rt::WeightSlot> weights;
        std::vector<rt::StaticParameterSlot> params;

        auto add_bf16_weight = [&](uint32_t rows, uint32_t cols, uint32_t experts,
                                   const std::vector<uint16_t>& data) -> uint32_t {
            owned.push_back(upload_tensor<uint16_t>(arena, {data.size()}, data).release());
            rt::WeightSlot ws{};
            ws.format = shelf::quantization::WeightFormat::Bf16;
            ws.compute = shelf::quantization::ComputePolicy::Default;
            ws.payload.bf16.data = owned.back().data();
            ws.rows = rows;
            ws.cols = cols;
            ws.k_padded = cols;
            ws.experts = experts;
            weights.push_back(ws);
            return static_cast<uint32_t>(weights.size() - 1u);
        };
        auto add_bf16_param = [&](const std::vector<uint16_t>& data) -> uint32_t {
            owned.push_back(upload_tensor<uint16_t>(arena, {data.size()}, data).release());
            rt::StaticParameterSlot ps{};
            ps.device_ptr = owned.back().data();
            ps.elements = data.size();
            params.push_back(ps);
            return static_cast<uint32_t>(params.size() - 1u);
        };
        auto make_const_bf16 = [](size_t n, float v) {
            return std::vector<uint16_t>(n, shelf::f32_to_bf16_rne(v));
        };
        auto make_pattern_bf16 = [](size_t n, float scale, uint32_t salt) {
            std::vector<uint16_t> out(n);
            for (size_t i = 0u; i < n; ++i) {
                uint32_t h = static_cast<uint32_t>(i) * 2654435761u + salt * 2246822519u;
                h ^= h >> 16u;
                h *= 0x85ebca6bu;
                h ^= h >> 13u;
                const float s = (static_cast<float>((h >> 16u) & 0xFFu) / 127.5f) - 1.0f;
                out[i] = shelf::f32_to_bf16_rne(s * scale);
            }
            return out;
        };

        const uint32_t w_embed = add_bf16_weight(
            kVocab, kH, 1u, make_const_bf16(static_cast<size_t>(kVocab) * kH, embed_val));
        const uint32_t w_hc_down = add_bf16_weight(256u, kW, 1u, make_const_bf16(256ull * kW, 0.001f));
        const uint32_t w_hc_up = add_bf16_weight(kW, 256u, 1u, make_const_bf16(static_cast<size_t>(kW) * 256u, 0.001f));
        const uint32_t w_hc_inject = add_bf16_weight(kHc, kW, 1u, make_const_bf16(static_cast<size_t>(kHc) * kW, 0.0f));
        const uint32_t p_hc_norm = add_bf16_param(make_const_bf16(kW, 0.0f));

        const uint32_t w_gdn_qkv = add_bf16_weight(
            kGdnQkvFeat, kH, 1u, make_pattern_bf16(static_cast<size_t>(kGdnQkvFeat) * kH, 0.02f, 11u));
        const uint32_t w_gdn_z = add_bf16_weight(
            kGdnValFeat, kH, 1u, make_pattern_bf16(static_cast<size_t>(kGdnValFeat) * kH, 0.02f, 17u));
        const uint32_t w_gdn_b = add_bf16_weight(8u, kH, 1u, make_const_bf16(8ull * kH, 0.001f));
        const uint32_t w_gdn_a = add_bf16_weight(8u, kH, 1u, make_const_bf16(8ull * kH, 0.001f));
        const uint32_t w_gdn_out = add_bf16_weight(
            kH, kGdnValFeat, 1u, make_pattern_bf16(static_cast<size_t>(kH) * kGdnValFeat, 0.025f, 29u));

        std::vector<uint16_t> conv_w(static_cast<size_t>(kGdnQkvFeat) * 4u, 0u);
        for (uint32_t c = 0u; c < kGdnQkvFeat; ++c) conv_w[c * 4u + 3u] = shelf::f32_to_bf16_rne(1.0f);
        const uint32_t p_gdn_conv = add_bf16_param(conv_w);
        const uint32_t p_gdn_dt = add_bf16_param(make_const_bf16(8u, 0.0f));
        const uint32_t p_gdn_alog = add_bf16_param(make_const_bf16(8u, 0.0f));
        const uint32_t p_gdn_norm = add_bf16_param(make_const_bf16(128u, 1.0f));

        std::vector<uint16_t> router_w(256ull * kH, 0u);
        for (uint32_t e = 0u; e < 8u; ++e) {
            for (uint32_t c = 0u; c < kH; ++c) {
                router_w[static_cast<size_t>(e) * kH + c] = shelf::f32_to_bf16_rne(0.05f);
            }
        }
        const uint32_t w_router = add_bf16_weight(256u, kH, 1u, router_w);
        const uint32_t w_shared_gate = add_bf16_weight(1u, kH, 1u, make_const_bf16(kH, 0.0f));
        const size_t sh_elems = static_cast<size_t>(kMoeInter) * kH;
        const uint32_t w_sh_gate = add_bf16_weight(kMoeInter, kH, 1u, make_pattern_bf16(sh_elems, 0.02f, 41u));
        const uint32_t w_sh_up = add_bf16_weight(kMoeInter, kH, 1u, make_pattern_bf16(sh_elems, 0.02f, 43u));
        const uint32_t w_sh_down = add_bf16_weight(kH, kMoeInter, 1u, make_pattern_bf16(sh_elems, 0.15f, 47u));
        const size_t exp_elems = 256ull * kMoeInter * kH;
        const uint32_t w_exp_gate = add_bf16_weight(kMoeInter, kH, 256u, make_pattern_bf16(exp_elems, 0.02f, 53u));
        const uint32_t w_exp_up = add_bf16_weight(kMoeInter, kH, 256u, make_pattern_bf16(exp_elems, 0.02f, 59u));
        const uint32_t w_exp_down = add_bf16_weight(kH, kMoeInter, 256u, make_pattern_bf16(exp_elems, 0.15f, 61u));

        shelf::kernel::Qwen4_35bLayerDesc ld{};
        ld.is_gdn = 1u;
        ld.has_ple = 0u;
        ld.state_index = 0u;
        ld.w_attn_hc_down = w_hc_down;
        ld.w_attn_hc_up = w_hc_up;
        ld.w_attn_hc_inject = w_hc_inject;
        ld.p_attn_hc_norm = p_hc_norm;
        ld.w_mlp_hc_down = w_hc_down;
        ld.w_mlp_hc_up = w_hc_up;
        ld.w_mlp_hc_inject = w_hc_inject;
        ld.p_mlp_hc_norm = p_hc_norm;
        ld.w_attn0 = w_gdn_qkv;
        ld.w_attn1 = w_gdn_z;
        ld.w_attn2 = w_gdn_b;
        ld.w_attn3 = w_gdn_a;
        ld.w_attn4 = w_gdn_out;
        ld.p_attn0 = p_gdn_conv;
        ld.p_attn1 = p_gdn_dt;
        ld.p_attn2 = p_gdn_alog;
        ld.p_attn3 = p_gdn_norm;
        ld.w_router = w_router;
        ld.w_shared_gate = w_shared_gate;
        ld.w_shared_gate_proj = w_sh_gate;
        ld.w_shared_up_proj = w_sh_up;
        ld.w_shared_down_proj = w_sh_down;
        ld.w_gate_experts = w_exp_gate;
        ld.w_up_experts = w_exp_up;
        ld.w_down_experts = w_exp_down;

        auto d_layers = upload_tensor<uint8_t>(
            arena, {sizeof(ld)},
            std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(&ld),
                                 reinterpret_cast<const uint8_t*>(&ld) + sizeof(ld))).release();
        auto d_weights = upload_tensor<uint8_t>(
            arena, {weights.size() * sizeof(rt::WeightSlot)},
            std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(weights.data()),
                                 reinterpret_cast<const uint8_t*>(weights.data()) + weights.size() * sizeof(rt::WeightSlot))).release();
        auto d_params = upload_tensor<uint8_t>(
            arena, {params.size() * sizeof(rt::StaticParameterSlot)},
            std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(params.data()),
                                 reinterpret_cast<const uint8_t*>(params.data()) + params.size() * sizeof(rt::StaticParameterSlot))).release();

        std::vector<int32_t> h_toks(m_rows);
        std::vector<uint32_t> h_pos(m_rows);
        std::vector<uint32_t> h_slots(m_rows);
        for (uint32_t m = 0u; m < m_rows; ++m) {
            h_toks[m] = static_cast<int32_t>(m % kVocab);
            h_pos[m] = m % 4u;
            h_slots[m] = m / 4u;
        }
        auto d_toks = upload_tensor<int32_t>(arena, {m_rows}, h_toks).release();
        auto d_pos = upload_tensor<uint32_t>(arena, {m_rows}, h_pos).release();
        auto d_slots = upload_tensor<uint32_t>(arena, {m_rows}, h_slots).release();
        auto d_final = upload_tensor<uint16_t>(
            arena, {static_cast<size_t>(m_rows) * kH},
            std::vector<uint16_t>(static_cast<size_t>(m_rows) * kH, 0u)).release();
        auto d_wide = upload_tensor<uint16_t>(
            arena, {static_cast<size_t>(m_rows) * kW},
            std::vector<uint16_t>(static_cast<size_t>(m_rows) * kW, 0u)).release();
        auto d_ctrl = upload_tensor<uint8_t>(
            arena, {sizeof(shelf::kernel::Qwen4_35bCtrl)},
            std::vector<uint8_t>(sizeof(shelf::kernel::Qwen4_35bCtrl), 0u)).release();
        auto d_vctrl = upload_tensor<uint8_t>(
            arena, {sizeof(shelf::kernel::Qwen4_35bVerifyCtrl)},
            std::vector<uint8_t>(sizeof(shelf::kernel::Qwen4_35bVerifyCtrl), 0u)).release();
        auto d_scratch = allocate_test_buffer(arena, shelf::kernel::kQwen4_35bVerifyTotalFixedScratchBytes, 256u);
        check(d_scratch.ok(), "tp4_synth scratch alloc");
        if (!d_scratch.ok()) return;
        check(hipMemsetAsync(d_scratch.value().data(), 0, shelf::kernel::kQwen4_35bVerifyTotalFixedScratchBytes, stream) == hipSuccess,
              "tp4_synth scratch zero");

        const uint32_t max_seqs = (m_rows + 3u) / 4u;
        auto d_conv_state = upload_tensor<uint16_t>(
            arena, {static_cast<size_t>(max_seqs) * 3u * kGdnQkvFeat},
            std::vector<uint16_t>(static_cast<size_t>(max_seqs) * 3u * kGdnQkvFeat, 0u)).release();
        auto d_rec_state = upload_tensor<float>(
            arena, {static_cast<size_t>(max_seqs) * 8u * 128u * 128u},
            std::vector<float>(static_cast<size_t>(max_seqs) * 8u * 128u * 128u, 0.0f)).release();

        std::vector<shelf::gpu::Tensor> d_inboxes;
        std::vector<shelf::gpu::Tensor> d_flags;
        for (uint32_t r = 0u; r < 4u; ++r) {
            d_inboxes.push_back(upload_tensor<uint8_t>(arena, {kFg4InboxBytes}, std::vector<uint8_t>(kFg4InboxBytes, 0u)).release());
            d_flags.push_back(upload_tensor<uint32_t>(arena, {kFg4FlagsU32}, std::vector<uint32_t>(kFg4FlagsU32, 0u)).release());
        }
        auto d_seq = upload_tensor<uint32_t>(arena, {kFg4SeqU32}, std::vector<uint32_t>(kFg4SeqU32, init_seq)).release();
        auto d_abort_err = upload_tensor<uint32_t>(arena, {2u}, {0u, 0u}).release();

        shelf::kernel::Qwen4_35bMegakernelArgs args{};
        args.layers = reinterpret_cast<const shelf::kernel::Qwen4_35bLayerDesc*>(d_layers.data());
        args.layer_count = 1u;
        args.eps = 1e-6f;
        args.w_embed = w_embed;
        args.w_mixer_down = w_hc_down;
        args.w_mixer_up = w_hc_up;
        args.p_mixer_norm = p_hc_norm;
        args.weights = reinterpret_cast<const rt::WeightSlot*>(d_weights.data());
        args.params = reinterpret_cast<const rt::StaticParameterSlot*>(d_params.data());
        args.token_ids = d_toks.data<int32_t>();
        args.final_hidden_out = d_final.data<shelf::bf16_t>();
        args.wide_hidden_out = d_wide.data<shelf::bf16_t>();
        args.positions = d_pos.data<uint32_t>();
        args.slots = d_slots.data<uint32_t>();
        args.kv_dtype = kv_dtype;
        args.gdn_state.conv_base = d_conv_state.data<shelf::bf16_t>();
        args.gdn_state.recurrent_base = d_rec_state.data<float>();
        args.gdn_state.max_sequences = max_seqs;
        args.gdn_state.conv_history_stride = kGdnQkvFeat;
        args.gdn_state.conv_layer_stride = 3ull * kGdnQkvFeat;
        args.gdn_state.conv_slot_stride = 3ull * kGdnQkvFeat;
        args.gdn_state.recurrent_layer_stride = 8ull * 128u * 128u;
        args.gdn_state.recurrent_slot_stride = 8ull * 128u * 128u;
        args.ctrl = d_ctrl.data<shelf::kernel::Qwen4_35bCtrl>();
        args.verify_ctrl = d_vctrl.data<shelf::kernel::Qwen4_35bVerifyCtrl>();
        args.scratch = static_cast<uint8_t*>(d_scratch.value().data());
        args.rows = m_rows;
        args.tp_size = 4u;
        args.tp_rank = self_rank;
        args.gdn_val_heads = 8u;
        args.gdn_key_heads = 4u;
        args.qsa_num_heads = 4u;
        args.qsa_kv_heads = 1u;
        args.moe_inter = kMoeInter;
        args.expert_begin = 0u;
        args.local_experts = 256u;
        shelf::kernel::Qwen4_35bCtrl h_ctrl_init{};
        for (uint32_t r = 0u; r < 4u; ++r) {
            h_ctrl_init.tp4.inbox[r] = d_inboxes[r].data<void>();
            h_ctrl_init.tp4.flags[r] = d_flags[r].data<uint32_t>();
        }
        h_ctrl_init.tp4.seq = d_seq.data<uint32_t>();
        check(hipMemcpy(d_ctrl.data<void>(), &h_ctrl_init, sizeof(h_ctrl_init),
                        hipMemcpyHostToDevice) == hipSuccess, "tp4_synth upload ctrl tp4");
        args.fg_aborted = d_abort_err.data<uint32_t>();
        args.error_word = d_abort_err.data<uint32_t>() + 1u;

        auto invalid = args;
        invalid.qsa_num_heads = 8u;
        const auto rejected = m_rows == 1u
            ? shelf::kernel::launch_qwen4_35b_megakernel(invalid, stream)
            : shelf::kernel::launch_qwen4_35b_verify_megakernel(invalid, stream);
        check(rejected == hipErrorInvalidValue, "tp4 rejects inconsistent QSA geometry");

        std::vector<uint8_t> h_my_inbox(kFg4InboxBytes, 0u);
        std::vector<uint32_t> h_my_flags(kFg4FlagsU32, 0u);
        std::vector<float> direction(kH, 0.0f);
        direction[kH - 1u] = 1.0f;
        auto d_dir = upload_tensor<float>(arena, {kH}, direction).release();
        auto d_scale = upload_tensor<float>(arena, {1u}, {1.0f}).release();
        shelf::kernel::Qwen4_35bCvecArgs cvec{};
        if (project) cvec = {d_dir.data<float>(), d_scale.data<float>(), 1u};
        uint32_t cur_seq = init_seq;
        const uint32_t peer_out_rk = (self_rank + 1u) & 3u;
        const uint16_t embed_bf = shelf::f32_to_bf16_rne(embed_val);
        const float embed_f = bf16_to_f32(embed_bf);

        for (uint32_t step = 0u; step < num_steps; ++step) {
            const uint32_t seq_attn = cur_seq + 1u;
            const uint32_t seq_moe = cur_seq + 2u;
            const uint32_t slot_attn = seq_attn & 3u;
            const uint32_t slot_moe = seq_moe & 3u;
            for (uint32_t row = 0u; row < m_rows; ++row) {
                for (uint32_t rk = 0u; rk < 4u; ++rk) {
                    if (rk == self_rank) continue;
                    const uint16_t pa = shelf::f32_to_bf16_rne(peer_attn[rk]);
                    const uint16_t pm = shelf::f32_to_bf16_rne(peer_moe[rk]);
                    const uint64_t off_a = (slot_attn * kFg4SlotStrideU4 + rk * kFg4RankStrideU4 + row * kFg4RowStrideU4) * 8ull;
                    const uint64_t off_m = (slot_moe * kFg4SlotStrideU4 + rk * kFg4RankStrideU4 + row * kFg4RowStrideU4) * 8ull;
                    auto* p16 = reinterpret_cast<uint16_t*>(h_my_inbox.data());
                    for (uint32_t c = 0u; c < kH; ++c) {
                        p16[off_a + c] = pa;
                        p16[off_m + c] = pm;
                    }
                    h_my_flags[((row * 4ull + slot_attn) * 4ull + rk) * 16ull] = seq_attn;
                    h_my_flags[((row * 4ull + slot_moe) * 4ull + rk) * 16ull] = seq_moe;
                }
            }
            check(hipMemcpyAsync(d_inboxes[self_rank].data<void>(), h_my_inbox.data(), kFg4InboxBytes,
                                 hipMemcpyHostToDevice, stream) == hipSuccess, "tp4_synth upload inbox");
            check(hipMemcpyAsync(d_flags[self_rank].data<void>(), h_my_flags.data(), kFg4FlagsU32 * sizeof(uint32_t),
                                 hipMemcpyHostToDevice, stream) == hipSuccess, "tp4_synth upload flags");

            const hipError_t lerr = (m_rows == 1u)
                ? shelf::kernel::launch_qwen4_35b_megakernel(args, stream, cvec)
                : shelf::kernel::launch_qwen4_35b_verify_megakernel(args, stream);
            check(lerr == hipSuccess, "tp4_synth launch");
            check(hipStreamSynchronize(stream) == hipSuccess, "tp4_synth sync");
            cur_seq = seq_moe;

            if (step + 1u == num_steps) {
                std::vector<uint32_t> h_seq_after(kFg4SeqU32, 0u);
                check(hipMemcpy(h_seq_after.data(), d_seq.data(), kFg4SeqU32 * sizeof(uint32_t),
                                hipMemcpyDeviceToHost) == hipSuccess, "tp4_synth copy seq");
                for (uint32_t row = 0u; row < m_rows; ++row) {
                    check(h_seq_after[row] == cur_seq, "tp4_synth seq updated");
                }
                std::vector<uint32_t> h_err(2u, 0u);
                check(hipMemcpy(h_err.data(), d_abort_err.data(), 2u * sizeof(uint32_t),
                                hipMemcpyDeviceToHost) == hipSuccess, "tp4_synth copy err");
                check(h_err[0] == 0u && h_err[1] == 0u, "tp4_synth clean status");

                std::vector<uint16_t> h_wide(static_cast<size_t>(m_rows) * kW);
                std::vector<uint8_t> h_peer_out(kFg4InboxBytes);
                std::vector<uint32_t> h_peer_flags(kFg4FlagsU32);
                check(hipMemcpy(h_wide.data(), d_wide.data(), h_wide.size() * sizeof(uint16_t),
                                hipMemcpyDeviceToHost) == hipSuccess, "tp4_synth copy wide");
                check(hipMemcpy(h_peer_out.data(), d_inboxes[peer_out_rk].data(), kFg4InboxBytes,
                                hipMemcpyDeviceToHost) == hipSuccess, "tp4_synth copy peer_out");
                check(hipMemcpy(h_peer_flags.data(), d_flags[peer_out_rk].data(), kFg4FlagsU32 * sizeof(uint32_t),
                                hipMemcpyDeviceToHost) == hipSuccess, "tp4_synth copy peer_flags");

                size_t mismatches = 0u;
                double max_diff = 0.0;
                const auto* p_out16 = reinterpret_cast<const uint16_t*>(h_peer_out.data());
                for (uint32_t row = 0u; row < m_rows; ++row) {
                    check(h_peer_flags[((row * 4ull + slot_attn) * 4ull + self_rank) * 16ull] == seq_attn,
                          "tp4_synth peer flag attn");
                    check(h_peer_flags[((row * 4ull + slot_moe) * 4ull + self_rank) * 16ull] == seq_moe,
                          "tp4_synth peer flag moe");
                    const uint64_t off_a =
                        (slot_attn * kFg4SlotStrideU4 + self_rank * kFg4RankStrideU4 + row * kFg4RowStrideU4) * 8ull;
                    const uint64_t off_m =
                        (slot_moe * kFg4SlotStrideU4 + self_rank * kFg4RankStrideU4 + row * kFg4RowStrideU4) * 8ull;
                    for (uint32_t c = 0u; c < kH; ++c) {
                        float sum_attn = 0.0f;
                        float sum_moe = 0.0f;
                        for (uint32_t rk = 0u; rk < 4u; ++rk) {
                            const uint16_t ba = (rk == self_rank) ? p_out16[off_a + c] : shelf::f32_to_bf16_rne(peer_attn[rk]);
                            const uint16_t bm = (rk == self_rank) ? p_out16[off_m + c] : shelf::f32_to_bf16_rne(peer_moe[rk]);
                            sum_attn += bf16_to_f32(ba);
                            sum_moe += bf16_to_f32(bm);
                        }
                        const uint16_t attn_bf = shelf::f32_to_bf16_rne(embed_f + sum_attn * 1.0f);
                        const uint16_t ref_bf = project && c == kH - 1u
                            ? 0u : shelf::f32_to_bf16_rne(bf16_to_f32(attn_bf) + sum_moe * 1.0f);
                        const float ref_f32 = bf16_to_f32(ref_bf);
                        for (uint32_t h = 0u; h < kHc; ++h) {
                            const uint16_t got_bf = h_wide[static_cast<size_t>(row) * kW + h * kH + c];
                            if (got_bf != ref_bf) {
                                ++mismatches;
                                max_diff = std::max(
                                    max_diff,
                                    std::abs(static_cast<double>(bf16_to_f32(got_bf)) - static_cast<double>(ref_f32)));
                            }
                        }
                    }
                }
                std::printf("[TP4 synth %s M=%u rank=%u steps=%u seq=0x%08X] mismatches=%zu max_diff=%.6f\n",
                            label, m_rows, self_rank, num_steps, cur_seq, mismatches, max_diff);
                check(mismatches == 0u, label);
            }
        }

        if (m_rows == 1u || m_rows == 3u) {
            const uint32_t one = 1u;
            const uint32_t zero = 0u;
            check(hipMemcpy(args.fg_aborted, &one, sizeof(one), hipMemcpyHostToDevice) == hipSuccess,
                  "tp4_synth set abort");
            check(hipMemcpy(args.error_word, &zero, sizeof(zero), hipMemcpyHostToDevice) == hipSuccess,
                  "tp4_synth clear error");
            const hipError_t aerr = (m_rows == 1u)
                ? shelf::kernel::launch_qwen4_35b_megakernel(args, stream)
                : shelf::kernel::launch_qwen4_35b_verify_megakernel(args, stream);
            check(aerr == hipSuccess && hipStreamSynchronize(stream) == hipSuccess,
                  "tp4_synth missing peer abort drains grid");
            uint32_t err_out = 0u;
            check(hipMemcpy(&err_out, args.error_word, sizeof(err_out), hipMemcpyDeviceToHost) == hipSuccess &&
                  err_out == static_cast<uint32_t>(rt::ProgramStatus::DISPATCH_FAILED),
                  "tp4_synth abort reports DISPATCH_FAILED");
        }
    };

    const float pa0[4] = {0.0f, 0.25f, -0.125f, 0.5f};
    const float pm0[4] = {0.0f, -0.5f, 0.25f, 0.125f};
    const float pa_cancel[4] = {64.0f, 64.0f, -32.0f, 32.0f};
    const float pm_cancel[4] = {0.0f, 32.0f, -16.0f, 48.0f};
    run_synth_case("Decode BF16 cvec", 1u, 0u, shelf::kernel::KVCacheDType::BF16, 0u, 1u, 1.5f, pa0, pm0, true);
    run_synth_case("Decode BF16 r0", 1u, 0u, shelf::kernel::KVCacheDType::BF16, 0u, 1u, 1.5f, pa0, pm0);
    run_synth_case("Decode ROTG4 r3 wrap", 1u, 3u, shelf::kernel::KVCacheDType::ROTG4, UINT32_MAX - 7u, 5u, 1.5f, pa0, pm0);
    run_synth_case("Verify BF16 M=2 r0", 2u, 0u, shelf::kernel::KVCacheDType::BF16, 0u, 1u, -64.0f, pa_cancel, pm_cancel);
    run_synth_case("Verify ROTG4 M=3 r1 wrap", 3u, 1u, shelf::kernel::KVCacheDType::ROTG4, UINT32_MAX - 7u, 5u, -64.0f, pa_cancel, pm_cancel);
    run_synth_case("Verify BF16 M=8 r2", 8u, 2u, shelf::kernel::KVCacheDType::BF16, 0u, 1u, -64.0f, pa_cancel, pm_cancel);
    run_synth_case("Verify ROTG4 M=16 r3", 16u, 3u, shelf::kernel::KVCacheDType::ROTG4, 0u, 1u, -64.0f, pa_cancel, pm_cancel);
    run_synth_case("Verify ROTG4 M=48 r0", 48u, 0u, shelf::kernel::KVCacheDType::ROTG4, 0u, 1u, -64.0f, pa_cancel, pm_cancel);
    run_synth_case("Verify ROTG4 M=64 r3", 64u, 3u, shelf::kernel::KVCacheDType::ROTG4, 0u, 1u, -64.0f, pa_cancel, pm_cancel);

    check(arena.shutdown().ok(), "tp4_synth arena shutdown");

    {
        int dev_count = 0;
        bool all_p2p = (hipGetDeviceCount(&dev_count) == hipSuccess && dev_count >= 4);
        for (int a = 0; all_p2p && a < 4; ++a) {
            for (int b = 0; all_p2p && b < 4; ++b) {
                if (a == b) continue;
                int can = 0;
                if (hipDeviceCanAccessPeer(&can, a, b) != hipSuccess || can == 0) all_p2p = false;
            }
        }
        if (dev_count >= 4) check(all_p2p, "tp4_live_p2p all directed links available");
        if (all_p2p) {
            bool enabled[4][4]{};
            for (int a = 0; a < 4; ++a) {
                check(hipSetDevice(a) == hipSuccess, "tp4_live_p2p select source");
                for (int b = 0; b < 4; ++b) {
                    if (a == b) continue;
                    const auto e = hipDeviceEnablePeerAccess(b, 0);
                    enabled[a][b] = e == hipSuccess;
                    if (e == hipErrorPeerAccessAlreadyEnabled) (void)hipGetLastError();
                    if (!context.check(enabled[a][b] || e == hipErrorPeerAccessAlreadyEnabled,
                                       "tp4_live_p2p enable link")) all_p2p = false;
                }
            }
            (void)hipSetDevice(0);

            constexpr uint32_t kRounds = 64u;
            constexpr uint32_t first_seq = UINT32_MAX - 7u;
            void* fg4_inbox[4]{};
            uint32_t* fg4_flags[4]{};
            uint32_t* fg4_seq[4]{};
            uint32_t* err_dev[4]{};
            hipStream_t streams[4]{};
            uint32_t* aborted = nullptr;
            uint32_t* abort_device[4]{};
            bool alloc_ok = all_p2p && check_allocation(
                hipHostMalloc(reinterpret_cast<void**>(&aborted), sizeof(uint32_t),
                              hipHostMallocMapped | hipHostMallocCoherent), sizeof(uint32_t));
            for (int r = 0; alloc_ok && r < 4; ++r) {
                if (hipSetDevice(r) != hipSuccess ||
                    hipHostGetDevicePointer(reinterpret_cast<void**>(&abort_device[r]), aborted, 0) != hipSuccess ||
                    hipStreamCreateWithFlags(&streams[r], hipStreamNonBlocking) != hipSuccess ||
                    !check_allocation(hipExtMallocWithFlags(&fg4_inbox[r], kFg4InboxBytes, hipDeviceMallocFinegrained), kFg4InboxBytes) ||
                    hipMemset(fg4_inbox[r], 0, kFg4InboxBytes) != hipSuccess ||
                    !check_allocation(hipExtMallocWithFlags(reinterpret_cast<void**>(&fg4_flags[r]),
                                                            kFg4FlagsU32 * sizeof(uint32_t), hipDeviceMallocFinegrained),
                                      kFg4FlagsU32 * sizeof(uint32_t)) ||
                    hipMemset(fg4_flags[r], 0, kFg4FlagsU32 * sizeof(uint32_t)) != hipSuccess ||
                    !check_allocation(hipExtMallocWithFlags(reinterpret_cast<void**>(&fg4_seq[r]),
                                                            kFg4SeqU32 * sizeof(uint32_t), hipDeviceMallocFinegrained),
                                      kFg4SeqU32 * sizeof(uint32_t)) ||
                    hipMemset(fg4_seq[r], 0, kFg4SeqU32 * sizeof(uint32_t)) != hipSuccess ||
                    !check_allocation(hipMalloc(reinterpret_cast<void**>(&err_dev[r]), sizeof(uint32_t)), sizeof(uint32_t)) ||
                    hipMemset(err_dev[r], 0, sizeof(uint32_t)) != hipSuccess) {
                    alloc_ok = false;
                }
            }
            check(alloc_ok, "tp4_live_p2p alloc");

            if (alloc_ok) {
                auto run_live_p2p4 = [&](const char* label, uint32_t m_rows) {
                    const int initial_failures = context.failed;
                    std::atomic_ref<uint32_t> abort_flag(*aborted);
                    abort_flag.store(0u, std::memory_order_release);
                    struct RankEnv {
                        std::optional<shelf::gpu::GpuArena> arena;
                        std::vector<shelf::gpu::Tensor> owned;
                        shelf::gpu::Tensor d_layers;
                        shelf::gpu::Tensor d_weights;
                        shelf::gpu::Tensor d_params;
                        shelf::gpu::Tensor d_toks;
                        shelf::gpu::Tensor d_pos;
                        shelf::gpu::Tensor d_slots;
                        shelf::gpu::Tensor d_final;
                        shelf::gpu::Tensor d_wide;
                        shelf::gpu::Tensor d_ctrl;
                        shelf::gpu::Tensor d_vctrl;
                        shelf::gpu::Tensor d_conv_state;
                        shelf::gpu::Tensor d_rec_state;
                        void* d_scratch = nullptr;
                        shelf::kernel::Qwen4_35bMegakernelArgs args{};
                    };
                    std::vector<RankEnv> envs(4);
                    const float rank_scales[4] = {0.015f, -0.008f, 0.011f, -0.006f};
                    for (int r = 0; r < 4; ++r) {
                        check(hipSetDevice(r) == hipSuccess, "tp4_live_p2p setDevice");
                        check(hipMemset(fg4_inbox[r], 0, kFg4InboxBytes) == hipSuccess, "tp4_live_p2p zero inbox");
                        check(hipMemset(fg4_flags[r], 0, kFg4FlagsU32 * sizeof(uint32_t)) == hipSuccess, "tp4_live_p2p zero flags");
                        std::vector<uint32_t> h_seed(kFg4SeqU32, first_seq);
                        check(hipMemcpy(fg4_seq[r], h_seed.data(), kFg4SeqU32 * sizeof(uint32_t),
                                        hipMemcpyHostToDevice) == hipSuccess, "tp4_live_p2p seed wrap");
                        check(hipMemset(err_dev[r], 0, sizeof(uint32_t)) == hipSuccess, "tp4_live_p2p zero err");
                        auto arena_res = create_test_arena(r, 1024ull * 1024ull * 1024ull);
                        check(arena_res.ok(), "tp4_live_p2p arena");
                        if (!arena_res.ok()) return;
                        envs[r].arena.emplace(arena_res.release());
                        auto& r_arena = *envs[r].arena;
                        std::vector<rt::WeightSlot> weights;
                        std::vector<rt::StaticParameterSlot> params;
                        auto add_w = [&](uint32_t rows, uint32_t cols, uint32_t experts,
                                         const std::vector<uint16_t>& data) -> uint32_t {
                            envs[r].owned.push_back(upload_tensor<uint16_t>(r_arena, {data.size()}, data).release());
                            rt::WeightSlot ws{};
                            ws.format = shelf::quantization::WeightFormat::Bf16;
                            ws.compute = shelf::quantization::ComputePolicy::Default;
                            ws.payload.bf16.data = envs[r].owned.back().data();
                            ws.rows = rows;
                            ws.cols = cols;
                            ws.k_padded = cols;
                            ws.experts = experts;
                            weights.push_back(ws);
                            return static_cast<uint32_t>(weights.size() - 1u);
                        };
                        auto add_p = [&](const std::vector<uint16_t>& data) -> uint32_t {
                            envs[r].owned.push_back(upload_tensor<uint16_t>(r_arena, {data.size()}, data).release());
                            rt::StaticParameterSlot ps{};
                            ps.device_ptr = envs[r].owned.back().data();
                            ps.elements = data.size();
                            params.push_back(ps);
                            return static_cast<uint32_t>(params.size() - 1u);
                        };
                        auto make_c = [](size_t n, float v) {
                            return std::vector<uint16_t>(n, shelf::f32_to_bf16_rne(v));
                        };
                        const float rs = rank_scales[r];
                        const uint32_t w_embed = add_w(kVocab, kH, 1u, make_c(static_cast<size_t>(kVocab) * kH, 1.0f));
                        const uint32_t w_hc_down = add_w(256u, kW, 1u, make_c(256ull * kW, 0.001f));
                        const uint32_t w_hc_up = add_w(kW, 256u, 1u, make_c(static_cast<size_t>(kW) * 256u, 0.001f));
                        const uint32_t w_hc_inject = add_w(kHc, kW, 1u, make_c(static_cast<size_t>(kHc) * kW, 0.0f));
                        const uint32_t p_hc_norm = add_p(make_c(kW, 0.0f));
                        const uint32_t w_gdn_qkv = add_w(kGdnQkvFeat, kH, 1u, make_c(static_cast<size_t>(kGdnQkvFeat) * kH, rs));
                        const uint32_t w_gdn_z = add_w(kGdnValFeat, kH, 1u, make_c(static_cast<size_t>(kGdnValFeat) * kH, rs));
                        const uint32_t w_gdn_b = add_w(8u, kH, 1u, make_c(8ull * kH, 0.001f));
                        const uint32_t w_gdn_a = add_w(8u, kH, 1u, make_c(8ull * kH, 0.001f));
                        const uint32_t w_gdn_out = add_w(kH, kGdnValFeat, 1u, make_c(static_cast<size_t>(kH) * kGdnValFeat, rs));
                        std::vector<uint16_t> conv_w(static_cast<size_t>(kGdnQkvFeat) * 4u, 0u);
                        for (uint32_t c = 0u; c < kGdnQkvFeat; ++c) conv_w[c * 4u + 3u] = shelf::f32_to_bf16_rne(1.0f);
                        const uint32_t p_gdn_conv = add_p(conv_w);
                        const uint32_t p_gdn_dt = add_p(make_c(8u, 0.0f));
                        const uint32_t p_gdn_alog = add_p(make_c(8u, 0.0f));
                        const uint32_t p_gdn_norm = add_p(make_c(128u, 1.0f));
                        const uint32_t w_router = add_w(256u, kH, 1u, make_c(256ull * kH, 0.0f));
                        const uint32_t w_shared_gate = add_w(1u, kH, 1u, make_c(kH, 0.0f));
                        const uint32_t w_sh_gate = add_w(kMoeInter, kH, 1u, make_c(static_cast<size_t>(kMoeInter) * kH, rs));
                        const uint32_t w_sh_up = add_w(kMoeInter, kH, 1u, make_c(static_cast<size_t>(kMoeInter) * kH, rs));
                        const uint32_t w_sh_down = add_w(kH, kMoeInter, 1u, make_c(static_cast<size_t>(kH) * kMoeInter, rs));
                        const uint32_t w_exp_gate = add_w(kMoeInter, kH, 256u, make_c(256ull * kMoeInter * kH, rs));
                        const uint32_t w_exp_up = add_w(kMoeInter, kH, 256u, make_c(256ull * kMoeInter * kH, rs));
                        const uint32_t w_exp_down = add_w(kH, kMoeInter, 256u, make_c(256ull * kH * kMoeInter, rs));

                        shelf::kernel::Qwen4_35bLayerDesc ld{};
                        ld.is_gdn = 1u;
                        ld.w_attn_hc_down = w_hc_down;
                        ld.w_attn_hc_up = w_hc_up;
                        ld.w_attn_hc_inject = w_hc_inject;
                        ld.p_attn_hc_norm = p_hc_norm;
                        ld.w_mlp_hc_down = w_hc_down;
                        ld.w_mlp_hc_up = w_hc_up;
                        ld.w_mlp_hc_inject = w_hc_inject;
                        ld.p_mlp_hc_norm = p_hc_norm;
                        ld.w_attn0 = w_gdn_qkv;
                        ld.w_attn1 = w_gdn_z;
                        ld.w_attn2 = w_gdn_b;
                        ld.w_attn3 = w_gdn_a;
                        ld.w_attn4 = w_gdn_out;
                        ld.p_attn0 = p_gdn_conv;
                        ld.p_attn1 = p_gdn_dt;
                        ld.p_attn2 = p_gdn_alog;
                        ld.p_attn3 = p_gdn_norm;
                        ld.w_router = w_router;
                        ld.w_shared_gate = w_shared_gate;
                        ld.w_shared_gate_proj = w_sh_gate;
                        ld.w_shared_up_proj = w_sh_up;
                        ld.w_shared_down_proj = w_sh_down;
                        ld.w_gate_experts = w_exp_gate;
                        ld.w_up_experts = w_exp_up;
                        ld.w_down_experts = w_exp_down;

                        envs[r].d_layers = upload_tensor<uint8_t>(
                            r_arena, {sizeof(ld)},
                            std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(&ld),
                                                 reinterpret_cast<const uint8_t*>(&ld) + sizeof(ld))).release();
                        envs[r].d_weights = upload_tensor<uint8_t>(
                            r_arena, {weights.size() * sizeof(rt::WeightSlot)},
                            std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(weights.data()),
                                                 reinterpret_cast<const uint8_t*>(weights.data()) + weights.size() * sizeof(rt::WeightSlot))).release();
                        envs[r].d_params = upload_tensor<uint8_t>(
                            r_arena, {params.size() * sizeof(rt::StaticParameterSlot)},
                            std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(params.data()),
                                                 reinterpret_cast<const uint8_t*>(params.data()) + params.size() * sizeof(rt::StaticParameterSlot))).release();
                        std::vector<int32_t> h_toks(m_rows, 0);
                        std::vector<uint32_t> h_pos(m_rows);
                        std::vector<uint32_t> h_slots(m_rows, 0u);
                        for (uint32_t m = 0u; m < m_rows; ++m) h_pos[m] = m;
                        envs[r].d_toks = upload_tensor<int32_t>(r_arena, {m_rows}, h_toks).release();
                        envs[r].d_pos = upload_tensor<uint32_t>(r_arena, {m_rows}, h_pos).release();
                        envs[r].d_slots = upload_tensor<uint32_t>(r_arena, {m_rows}, h_slots).release();
                        envs[r].d_final = upload_tensor<uint16_t>(
                            r_arena, {static_cast<size_t>(m_rows) * kH},
                            std::vector<uint16_t>(static_cast<size_t>(m_rows) * kH, 0u)).release();
                        envs[r].d_wide = upload_tensor<uint16_t>(
                            r_arena, {static_cast<size_t>(m_rows) * kW},
                            std::vector<uint16_t>(static_cast<size_t>(m_rows) * kW, 0u)).release();
                        envs[r].d_ctrl = upload_tensor<uint8_t>(
                            r_arena, {sizeof(shelf::kernel::Qwen4_35bCtrl)},
                            std::vector<uint8_t>(sizeof(shelf::kernel::Qwen4_35bCtrl), 0u)).release();
                        envs[r].d_vctrl = upload_tensor<uint8_t>(
                            r_arena, {sizeof(shelf::kernel::Qwen4_35bVerifyCtrl)},
                            std::vector<uint8_t>(sizeof(shelf::kernel::Qwen4_35bVerifyCtrl), 0u)).release();
                        auto d_sc = allocate_test_buffer(r_arena, shelf::kernel::kQwen4_35bVerifyTotalFixedScratchBytes, 256u);
                        check(d_sc.ok(), "tp4_live_p2p scratch");
                        if (!d_sc.ok()) return;
                        envs[r].d_scratch = d_sc.value().data();
                        check(hipMemset(envs[r].d_scratch, 0, shelf::kernel::kQwen4_35bVerifyTotalFixedScratchBytes) == hipSuccess,
                              "tp4_live_p2p scratch zero");
                        envs[r].d_conv_state = upload_tensor<uint16_t>(
                            r_arena, {3u * kGdnQkvFeat},
                            std::vector<uint16_t>(3u * kGdnQkvFeat, 0u)).release();
                        envs[r].d_rec_state = upload_tensor<float>(
                            r_arena, {8u * 128u * 128u},
                            std::vector<float>(8u * 128u * 128u, 0.0f)).release();

                        auto& a = envs[r].args;
                        a.layers = reinterpret_cast<const shelf::kernel::Qwen4_35bLayerDesc*>(envs[r].d_layers.data());
                        a.layer_count = 1u;
                        a.eps = 1e-6f;
                        a.w_embed = w_embed;
                        a.w_mixer_down = w_hc_down;
                        a.w_mixer_up = w_hc_up;
                        a.p_mixer_norm = p_hc_norm;
                        a.weights = reinterpret_cast<const rt::WeightSlot*>(envs[r].d_weights.data());
                        a.params = reinterpret_cast<const rt::StaticParameterSlot*>(envs[r].d_params.data());
                        a.token_ids = envs[r].d_toks.data<int32_t>();
                        a.final_hidden_out = envs[r].d_final.data<shelf::bf16_t>();
                        a.wide_hidden_out = envs[r].d_wide.data<shelf::bf16_t>();
                        a.positions = envs[r].d_pos.data<uint32_t>();
                        a.slots = envs[r].d_slots.data<uint32_t>();
                        a.kv_dtype = shelf::kernel::KVCacheDType::ROTG4;
                        a.gdn_state.conv_base = envs[r].d_conv_state.data<shelf::bf16_t>();
                        a.gdn_state.recurrent_base = envs[r].d_rec_state.data<float>();
                        a.gdn_state.max_sequences = 1u;
                        a.gdn_state.conv_history_stride = kGdnQkvFeat;
                        a.gdn_state.conv_layer_stride = 3ull * kGdnQkvFeat;
                        a.gdn_state.conv_slot_stride = 3ull * kGdnQkvFeat;
                        a.gdn_state.recurrent_layer_stride = 8ull * 128u * 128u;
                        a.gdn_state.recurrent_slot_stride = 8ull * 128u * 128u;
                        a.ctrl = envs[r].d_ctrl.data<shelf::kernel::Qwen4_35bCtrl>();
                        a.verify_ctrl = envs[r].d_vctrl.data<shelf::kernel::Qwen4_35bVerifyCtrl>();
                        a.scratch = static_cast<uint8_t*>(envs[r].d_scratch);
                        a.rows = m_rows;
                        a.tp_size = 4u;
                        a.tp_rank = static_cast<uint32_t>(r);
                        a.gdn_val_heads = 8u;
                        a.gdn_key_heads = 4u;
                        a.qsa_num_heads = 4u;
                        a.qsa_kv_heads = 1u;
                        a.moe_inter = kMoeInter;
                        a.expert_begin = 0u;
                        a.local_experts = 256u;
                        shelf::kernel::Qwen4_35bCtrl h_ctrl_init{};
                        for (int q = 0; q < 4; ++q) {
                            h_ctrl_init.tp4.inbox[q] = fg4_inbox[q];
                            h_ctrl_init.tp4.flags[q] = fg4_flags[q];
                        }
                        h_ctrl_init.tp4.seq = fg4_seq[r];
                        check(hipMemcpy(envs[r].d_ctrl.data<void>(), &h_ctrl_init, sizeof(h_ctrl_init),
                                        hipMemcpyHostToDevice) == hipSuccess, "tp4_live_p2p upload ctrl tp4");
                        a.fg_aborted = abort_device[r];
                        a.error_word = err_dev[r];
                    }

                    const int32_t invalid = -1;
                    check(hipSetDevice(3) == hipSuccess, "tp4_live_p2p invalid setDevice");
                    check(hipMemcpy(envs[3].d_toks.data<void>(), &invalid, sizeof(invalid),
                                    hipMemcpyHostToDevice) == hipSuccess, "tp4_live_p2p invalid token");
                    auto launch = [&](int r) {
                        check(hipSetDevice(r) == hipSuccess, "tp4_live_p2p launch setDevice");
                        const auto err = (m_rows == 1u)
                            ? shelf::kernel::launch_qwen4_35b_megakernel(envs[r].args, streams[r])
                            : shelf::kernel::launch_qwen4_35b_verify_megakernel(envs[r].args, streams[r]);
                        if (!context.check(err == hipSuccess, "tp4_live_p2p launch"))
                            abort_flag.store(1u, std::memory_order_release);
                    };
                    for (int r = 0; r < 4; ++r) launch(r);
                    for (int r = 0; r < 4; ++r) {
                        check(hipSetDevice(r) == hipSuccess, "tp4_live_p2p abort setDevice");
                        check(hipStreamSynchronize(streams[r]) == hipSuccess, "tp4_live_p2p abort drain");
                        uint32_t err_val = 0u;
                        check(hipMemcpy(&err_val, err_dev[r], sizeof(err_val), hipMemcpyDeviceToHost) == hipSuccess,
                              "tp4_live_p2p abort read err");
                        if (r == 3) {
                            check(err_val == static_cast<uint32_t>(rt::ProgramStatus::INVALID_BINDING),
                                  "tp4_live_p2p rank3 INVALID_BINDING");
                        } else {
                            check(err_val == static_cast<uint32_t>(rt::ProgramStatus::DISPATCH_FAILED),
                                  "tp4_live_p2p peer DISPATCH_FAILED");
                        }
                    }
                    check(abort_flag.load(std::memory_order_acquire) == 1u, "tp4_live_p2p abort signalled");
                    if (context.failed != initial_failures) return;

                    abort_flag.store(0u, std::memory_order_release);
                    std::vector<uint32_t> h_seed(kFg4SeqU32, first_seq);
                    for (int r = 0; r < 4; ++r) {
                        check(hipSetDevice(r) == hipSuccess, "tp4_live_p2p reset setDevice");
                        auto zero = [&](void* ptr, size_t bytes) {
                            check(hipMemsetAsync(ptr, 0, bytes, streams[r]) == hipSuccess, "tp4_live_p2p reset");
                        };
                        auto& e = envs[r];
                        zero(fg4_inbox[r], kFg4InboxBytes);
                        zero(fg4_flags[r], kFg4FlagsU32 * sizeof(uint32_t));
                        zero(err_dev[r], sizeof(uint32_t));
                        zero(e.d_toks.data<void>(), m_rows * sizeof(int32_t));
                        zero(e.d_ctrl.data<void>(), sizeof(shelf::kernel::Qwen4_35bCtrl));
                        shelf::kernel::Qwen4_35bTp4P2p h_tp4{};
                        for (int q = 0; q < 4; ++q) {
                            h_tp4.inbox[q] = fg4_inbox[q];
                            h_tp4.flags[q] = fg4_flags[q];
                        }
                        h_tp4.seq = fg4_seq[r];
                        check(hipMemcpyAsync(&e.args.ctrl->tp4, &h_tp4, sizeof(h_tp4),
                                             hipMemcpyHostToDevice, streams[r]) == hipSuccess,
                              "tp4_live_p2p restore ctrl tp4");
                        zero(e.d_vctrl.data<void>(), sizeof(shelf::kernel::Qwen4_35bVerifyCtrl));
                        zero(e.d_conv_state.data<void>(), 3u * kGdnQkvFeat * sizeof(uint16_t));
                        zero(e.d_rec_state.data<void>(), 8u * 128u * 128u * sizeof(float));
                        zero(e.d_scratch, shelf::kernel::kQwen4_35bVerifyTotalFixedScratchBytes);
                        check(hipStreamSynchronize(streams[r]) == hipSuccess, "tp4_live_p2p reset sync");
                        check(hipMemcpy(fg4_seq[r], h_seed.data(), kFg4SeqU32 * sizeof(uint32_t),
                                        hipMemcpyHostToDevice) == hipSuccess, "tp4_live_p2p reseed wrap");
                    }

                    for (uint32_t round = 0u; round < kRounds; ++round) {
                        for (int i = 0; i < 4; ++i) {
                            launch((i + static_cast<int>(round & 3u)) & 3);
                        }
                    }
                    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
                    for (int r = 0; r < 4; ++r) {
                        check(hipSetDevice(r) == hipSuccess, "tp4_live_p2p sync setDevice");
                        while (hipStreamQuery(streams[r]) == hipErrorNotReady) {
                            if (std::chrono::steady_clock::now() >= deadline) {
                                abort_flag.store(1u, std::memory_order_release);
                                check(false, "tp4_live_p2p timeout");
                                break;
                            }
                            std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        }
                        check(hipStreamSynchronize(streams[r]) == hipSuccess, "tp4_live_p2p sync");
                    }
                    check(abort_flag.load(std::memory_order_acquire) == 0u, "tp4_live_p2p resumed without abort");
                    if (context.failed != initial_failures) return;

                    std::vector<std::vector<uint16_t>> wides(4, std::vector<uint16_t>(static_cast<size_t>(m_rows) * kW));
                    for (int r = 0; r < 4; ++r) {
                        check(hipSetDevice(r) == hipSuccess, "tp4_live_p2p readback setDevice");
                        check(hipMemcpy(wides[r].data(), envs[r].d_wide.data(),
                                        wides[r].size() * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess,
                              "tp4_live_p2p copy wide");
                        uint32_t err_val = 0u;
                        check(hipMemcpy(&err_val, err_dev[r], sizeof(err_val), hipMemcpyDeviceToHost) == hipSuccess &&
                              err_val == 0u, "tp4_live_p2p clean err");
                        std::vector<uint32_t> h_seq(m_rows, 0u);
                        check(hipMemcpy(h_seq.data(), fg4_seq[r], m_rows * sizeof(uint32_t),
                                        hipMemcpyDeviceToHost) == hipSuccess, "tp4_live_p2p copy seq");
                        for (uint32_t row = 0u; row < m_rows; ++row) {
                            check(h_seq[row] == first_seq + kRounds * 2u, "tp4_live_p2p seq wrap count");
                        }
                        check(envs[r].arena->shutdown().ok(), "tp4_live_p2p arena shutdown");
                    }
                    size_t rank_diffs = 0u;
                    for (int r = 1; r < 4; ++r) {
                        for (size_t i = 0u; i < wides[0].size(); ++i) {
                            if (wides[r][i] != wides[0][i]) ++rank_diffs;
                        }
                    }
                    std::printf("[Live 4-GPU P2P %s M=%u rounds=%u] rank_diffs=%zu\n",
                                label, m_rows, kRounds, rank_diffs);
                    check(rank_diffs == 0u, label);
                };

                const int before = context.failed;
                run_live_p2p4("Decode", 1u);
                for (uint32_t rows : {2u, 3u, 8u, 16u, 48u, 64u}) {
                    if (context.failed != before) break;
                    run_live_p2p4("Verify", rows);
                }
            }
            for (int r = 0; r < 4; ++r) {
                check(hipSetDevice(r) == hipSuccess, "tp4_live_p2p cleanup device");
                for (int q = 0; q < 4; ++q) {
                    if (enabled[r][q]) check(hipDeviceDisablePeerAccess(q) == hipSuccess,
                                             "tp4_live_p2p disable link");
                }
                if (fg4_inbox[r]) check(hipFree(fg4_inbox[r]) == hipSuccess, "tp4_live_p2p free inbox");
                if (fg4_flags[r]) check(hipFree(fg4_flags[r]) == hipSuccess, "tp4_live_p2p free flags");
                if (fg4_seq[r]) check(hipFree(fg4_seq[r]) == hipSuccess, "tp4_live_p2p free seq");
                if (err_dev[r]) check(hipFree(err_dev[r]) == hipSuccess, "tp4_live_p2p free err");
                if (streams[r]) check(hipStreamDestroy(streams[r]) == hipSuccess, "tp4_live_p2p destroy stream");
            }
            (void)hipSetDevice(0);
            if (aborted) check(hipHostFree(aborted) == hipSuccess, "tp4_live_p2p free abort flag");
        }
    }
}

}
