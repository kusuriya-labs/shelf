#include "fixture.h"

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

    auto run_case = [&](const char* label, uint32_t m_rows, bool is_ep2, uint32_t tp_rank,
                        float embed_val, float peer_attn_val, float peer_moe_val) {
        const uint32_t local_experts = is_ep2 ? 128u : 256u;
        const uint32_t expert_begin = is_ep2 ? (tp_rank * 128u) : 0u;
        const uint32_t moe_inter = is_ep2 ? 512u : 256u;
        const bool has_shared = (!is_ep2) || (tp_rank == 0u);

        auto arena_res = shelf::gpu::GpuArena::create(0, 1536ull * 1024ull * 1024ull);
        check(arena_res.ok(), "tp2_ep2_f32ar arena create");
        if (!arena_res.ok()) return;
        shelf::gpu::GpuArena arena = arena_res.release();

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
        auto d_scratch = arena.allocate_aligned(shelf::kernel::kQwen4_35bVerifyTotalFixedScratchBytes, 256u);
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

        const size_t inbox_elems = 2ull * kMaxM * kH;
        std::vector<uint16_t> h_my_inbox(inbox_elems, 0u);
        const uint16_t peer_attn_bf = shelf::f32_to_bf16_rne(peer_attn_val);
        const uint16_t peer_moe_bf = shelf::f32_to_bf16_rne(peer_moe_val);
        for (size_t i = 0u; i < static_cast<size_t>(m_rows) * kH; ++i) {
            h_my_inbox[static_cast<size_t>(kMaxM) * kH + i] = peer_attn_bf;
            h_my_inbox[i] = peer_moe_bf;
        }
        auto d_my_inbox = upload_tensor<uint16_t>(arena, {inbox_elems}, h_my_inbox).release();
        auto d_peer_inbox = upload_tensor<uint16_t>(arena, {inbox_elems}, std::vector<uint16_t>(inbox_elems, 0u)).release();
        std::vector<uint32_t> h_my_flags(8u, 0u);
        h_my_flags[0] = 2u;
        h_my_flags[1] = 1u;
        h_my_flags[4] = 0u;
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

        const hipError_t lerr = shelf::kernel::launch_qwen4_35b_verify_megakernel(args, stream);
        check(lerr == hipSuccess, "tp2_ep2_f32ar launch");
        check(hipStreamSynchronize(stream) == hipSuccess, "tp2_ep2_f32ar sync");

        std::vector<uint16_t> h_wide(static_cast<size_t>(m_rows) * kW);
        std::vector<uint16_t> h_peer_out(inbox_elems);
        check(hipMemcpy(h_wide.data(), d_wide.data(), h_wide.size() * sizeof(uint16_t),
                        hipMemcpyDeviceToHost) == hipSuccess, "tp2_ep2_f32ar copy wide");
        check(hipMemcpy(h_peer_out.data(), d_peer_inbox.data(), h_peer_out.size() * sizeof(uint16_t),
                        hipMemcpyDeviceToHost) == hipSuccess, "tp2_ep2_f32ar copy peer_out");

        const uint16_t embed_bf = shelf::f32_to_bf16_rne(embed_val);
        const float embed_f = bf16_to_f32(embed_bf);
        const float p_attn_f = bf16_to_f32(peer_attn_bf);
        const float p_moe_f = bf16_to_f32(peer_moe_bf);
        size_t f32_exact_mismatches = 0u;
        double max_f32_diff = 0.0;
        double max_bf16_round_gap = 0.0;
        for (uint32_t m = 0u; m < m_rows; ++m) {
            for (uint32_t c = 0u; c < kH; ++c) {
                const float own_attn = bf16_to_f32(h_peer_out[static_cast<size_t>(kMaxM) * kH + m * kH + c]);
                const float own_moe = bf16_to_f32(h_peer_out[static_cast<size_t>(m) * kH + c]);
                const uint16_t ref_attn_bf = shelf::f32_to_bf16_rne(embed_f + (own_attn + p_attn_f) * 1.0f);
                const uint16_t ref_f32_bf = shelf::f32_to_bf16_rne(bf16_to_f32(ref_attn_bf) + (own_moe + p_moe_f) * 1.0f);
                const float ref_f32 = bf16_to_f32(ref_f32_bf);

                const uint16_t old_ar_attn = shelf::f32_to_bf16_rne(own_attn + p_attn_f);
                const uint16_t old_attn_bf = shelf::f32_to_bf16_rne(embed_f + bf16_to_f32(old_ar_attn) * 1.0f);
                const uint16_t old_ar_moe = shelf::f32_to_bf16_rne(own_moe + p_moe_f);
                const uint16_t old_bf = shelf::f32_to_bf16_rne(bf16_to_f32(old_attn_bf) + bf16_to_f32(old_ar_moe) * 1.0f);
                max_bf16_round_gap = std::max(max_bf16_round_gap, std::abs(static_cast<double>(ref_f32) - static_cast<double>(bf16_to_f32(old_bf))));

                for (uint32_t h = 0u; h < kHc; ++h) {
                    const uint16_t got_bf = h_wide[static_cast<size_t>(m) * kW + h * kH + c];
                    if (got_bf != ref_f32_bf) {
                        ++f32_exact_mismatches;
                        max_f32_diff = std::max(max_f32_diff, std::abs(static_cast<double>(bf16_to_f32(got_bf)) - static_cast<double>(ref_f32)));
                    }
                }
            }
        }
        std::printf("[Verify %s M=%u] f32_ar_mismatches=%zu max_f32_diff=%.6f old_bf16_gap=%.6f\n",
                    label, m_rows, f32_exact_mismatches, max_f32_diff, max_bf16_round_gap);
        check(f32_exact_mismatches == 0u, label);
        check(max_bf16_round_gap > 0.05, "tp2_ep2_f32ar adversarial cancellation gap");
    };

    run_case("TP2 attn-cancel", 4u, false, 0u, -128.0f, 128.0f, 0.0f);
    run_case("TP2 moe-cancel", 20u, false, 0u, -64.0f, 0.0f, 64.0f);
    run_case("EP2-r0 attn+moe-cancel", 4u, true, 0u, -64.0f, 0.0f, 64.0f);
    run_case("EP2-r1 moe-cancel", 20u, true, 1u, -64.0f, 0.0f, 64.0f);
}

}
