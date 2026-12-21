#include "support/test_harness.h"

#include <shelf/components/gpu_mcu/execution/micro_fsm.h>
#include <shelf/components/gpu_mcu/infrastructure/aql.h>
#include <shelf/components/gpu_mcu/infrastructure/cu_partition.h>
#include <shelf/components/gpu_mcu/sampling/in_wgp_sampling_engine.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_qwen4_abi.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

namespace mcu = shelf::runtime::gpu_mcu;
namespace smp = shelf::runtime::gpu_mcu::sampling;

__global__ __launch_bounds__(256) void test_in_wgp_sampling_kernel(
    const smp::InWgpSamplingState* s,
    uint32_t row,
    uint32_t dfa_state,
    const int32_t* spec_tokens,
    uint32_t spec_count,
    uint32_t unique_count,
    smp::InWgpSamplingStepResult* out_res) {
    smp::in_wgp_sample_block_candidates_wgp(
        s, row, dfa_state, spec_tokens, spec_count, unique_count,
        out_res);
}

__global__ __launch_bounds__(256) void test_in_wgp_screened_gumbel_kernel(
    const float* row_logits,
    uint32_t vocab_size,
    const int32_t* block_ids,
    uint32_t num_blocks,
    float temperature,
    float top_p,
    float min_p,
    uint32_t top_k,
    uint64_t seed,
    uint64_t sample_index,
    float presence_penalty,
    const uint32_t* presence_bitset,
    uint32_t presence_bitset_words,
    const int32_t* spec_tokens,
    uint32_t spec_count,
    int32_t* out_tok,
    float* out_margin) {
    float margin = -1.0f;
    const int32_t tok = smp::in_wgp_sample_screened_topk_gumbel_wgp(
        row_logits, vocab_size, block_ids, num_blocks,
        temperature, top_p, min_p, top_k, seed, sample_index,
        presence_penalty, presence_bitset, presence_bitset_words,
        spec_tokens, spec_count, &margin);
    if (threadIdx.x == 0u) {
        *out_tok = tok;
        if (out_margin != nullptr) *out_margin = margin;
    }
}

std::vector<std::string> build_test_json_vocab(uint32_t vocab_size) {
    std::vector<std::string> pieces(vocab_size, "word");
    pieces[0] = "{";
    pieces[1] = "}";
    pieces[2] = "\"";
    pieces[3] = ":";
    pieces[4] = ",";
    pieces[5] = " ";
    pieces[6] = "city";
    pieces[7] = "count";
    pieces[8] = "valid";
    pieces[9] = "Osaka";
    pieces[10] = "true";
    pieces[11] = "false";
    pieces[12] = "null";
    pieces[13] = "99";
    pieces[14] = "\": \"";
    pieces[15] = "\", \"";
    pieces[16] = "\"}";
    pieces[17] = "bad\x01";
    pieces[128] = "alpha";
    pieces[129] = "beta";
    pieces[130] = "gamma";
    pieces[131] = "delta";
    pieces[255] = "<eos>";
    return pieces;
}

smp::InWgpSamplingStepResult run_gpu_step(
    const smp::InWgpSamplingState& host_s,
    const std::vector<int32_t>& ring,
    const std::vector<uint32_t>& bitset,
    const std::vector<float>& cand_logits,
    const std::vector<uint32_t>& dfa_tr,
    const std::vector<uint16_t>& dfa_t2c,
    const std::vector<int32_t>& spec_tokens,
    uint32_t row,
    uint32_t dfa_state,
    uint32_t unique_count) {
    int32_t* d_ring = nullptr;
    uint32_t* d_bitset = nullptr;
    float* d_cand = nullptr;
    uint32_t* d_tr = nullptr;
    uint16_t* d_t2c = nullptr;
    int32_t* d_spec = nullptr;
    smp::InWgpSamplingState* d_state = nullptr;
    smp::InWgpSamplingStepResult* d_out = nullptr;

    (void)hipMalloc(&d_ring, ring.size() * sizeof(int32_t));
    (void)hipMalloc(&d_bitset, bitset.size() * sizeof(uint32_t));
    (void)hipMalloc(&d_cand, cand_logits.size() * sizeof(float));
    if (!dfa_tr.empty()) (void)hipMalloc(&d_tr, dfa_tr.size() * sizeof(uint32_t));
    if (!dfa_t2c.empty()) (void)hipMalloc(&d_t2c, dfa_t2c.size() * sizeof(uint16_t));
    if (!spec_tokens.empty()) (void)hipMalloc(&d_spec, spec_tokens.size() * sizeof(int32_t));
    (void)hipMalloc(&d_state, sizeof(smp::InWgpSamplingState));
    (void)hipMalloc(&d_out, sizeof(smp::InWgpSamplingStepResult));

    (void)hipMemcpy(d_ring, ring.data(), ring.size() * sizeof(int32_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_bitset, bitset.data(), bitset.size() * sizeof(uint32_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_cand, cand_logits.data(), cand_logits.size() * sizeof(float), hipMemcpyHostToDevice);
    if (!dfa_tr.empty()) {
        (void)hipMemcpy(d_tr, dfa_tr.data(), dfa_tr.size() * sizeof(uint32_t), hipMemcpyHostToDevice);
    }
    if (!dfa_t2c.empty()) {
        (void)hipMemcpy(d_t2c, dfa_t2c.data(), dfa_t2c.size() * sizeof(uint16_t), hipMemcpyHostToDevice);
    }
    if (!spec_tokens.empty()) {
        (void)hipMemcpy(d_spec, spec_tokens.data(), spec_tokens.size() * sizeof(int32_t), hipMemcpyHostToDevice);
    }

    smp::InWgpSamplingState dev_s = host_s;
    dev_s.history_ring = d_ring;
    dev_s.presence_bitset = d_bitset;
    dev_s.cand_logits = d_cand;
    if (dev_s.dfa.enabled != 0u) {
        dev_s.dfa.transitions = d_tr;
        dev_s.dfa.token_to_class = d_t2c;
    }
    (void)hipMemcpy(d_state, &dev_s, sizeof(dev_s), hipMemcpyHostToDevice);

    hipLaunchKernelGGL(
        test_in_wgp_sampling_kernel, dim3(1), dim3(256), 0, nullptr,
        d_state, row, dfa_state, d_spec, static_cast<uint32_t>(spec_tokens.size()),
        unique_count, d_out);
    (void)hipDeviceSynchronize();

    smp::InWgpSamplingStepResult out{};
    (void)hipMemcpy(&out, d_out, sizeof(out), hipMemcpyDeviceToHost);

    (void)hipFree(d_ring);
    (void)hipFree(d_bitset);
    (void)hipFree(d_cand);
    if (d_tr != nullptr) (void)hipFree(d_tr);
    if (d_t2c != nullptr) (void)hipFree(d_t2c);
    if (d_spec != nullptr) (void)hipFree(d_spec);
    (void)hipFree(d_state);
    (void)hipFree(d_out);
    return out;
}

}

int main() {
    shelf_test::TestContext ctx;

    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count <= 0) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }
    if (hipSetDevice(0) != hipSuccess) {
        std::printf("FAIL: hipSetDevice\n");
        return 1;
    }
    auto local_bytes = mcu::GpuMcuFsm::kernel_local_bytes();
    ctx.check(local_bytes.ok() && local_bytes.value() == 0u,
              "gpu_mcu_fsm_kernel localSizeBytes == 0 with In-WGP sampling");

    constexpr uint32_t kVocab = 256u;
    constexpr uint32_t kBlocks = 2u;
    const std::vector<std::string> vocab = build_test_json_vocab(kVocab);
    const std::vector<int32_t> stops = {255};
    const auto dfa = smp::compile_json_object_dfa_from_vocab(vocab, stops, 32768u);
    ctx.check(dfa.fits_in_wgp, "JSON DFA compiles and fits in WGP budget");

    {
        constexpr uint32_t kRingLen = 64u;
        std::vector<int32_t> ring(kRingLen, -1);
        std::vector<uint32_t> bitset((kVocab + 31u) >> 5u, 0u);
        uint64_t total_steps = 0ull;
        smp::in_wgp_history_ring_push(ring.data(), kRingLen, total_steps, 128);
        smp::presence_bitset_set(bitset.data(), static_cast<uint32_t>(bitset.size()), kVocab, 128);

        std::vector<float> cand(kBlocks * 128u, 0.0f);
        cand[128] = 10.0f;
        cand[129] = 9.75f;
        cand[130] = 9.5f;
        const std::vector<int32_t> spec = {129};

        smp::InWgpSamplingState st{};
        st.layout.lds_budget_bytes = 131072u;
        st.layout.history_ring_len = kRingLen;
        st.layout.penalty_table_entries = 256u;
        st.layout.scratch_bytes = 4096u;
        st.presence.presence_penalty = 0.5f;
        st.host_fallback_enabled = 1u;
        st.in_wgp_execution_allowed = 1u;
        st.vocab_size = kVocab;
        st.history_ring = ring.data();
        st.history_ring_len = kRingLen;
        st.history_total_steps = total_steps;
        st.presence_bitset = bitset.data();
        st.presence_bitset_words = static_cast<uint32_t>(bitset.size());
        st.max_rows = 1u;
        st.max_unique = kBlocks;

        auto sparse = run_gpu_step(st, ring, bitset, cand, {}, {}, {}, 0u, 0u, 1u);
        ctx.check(sparse.fallback_to_host && sparse.fallback_reason ==
                  static_cast<uint32_t>(smp::InWgpSamplingFallbackReason::IncompleteVocabulary),
                  "reject partial HeadScreen coverage before sampling");
        auto mixed = st;
        mixed.presence = {0.5f, 0.25f, 2.0f, 4u};
        std::vector<float> negative(kVocab, -INFINITY);
        negative[128] = -1.0f;
        negative[1] = -3.0f;
        negative[129] = NAN;
        const auto m = run_gpu_step(mixed, ring, bitset, negative, {}, {}, {}, 0u, 0u, kBlocks);
        ctx.check(m.token_id == 128 && m.best_logit == -2.75f, "negative repetition plus frequency");
        cand[1] = 9.875f;
        const auto cross = run_gpu_step(st, ring, bitset, cand, {}, {}, {}, 0u, 0u, kBlocks);
        ctx.check(cross.token_id == 1, "penalty promotes winner in another block");
        cand[1] = 0.0f;
        const auto cpu0 = smp::in_wgp_sample_candidates_cpu(st, 0u, nullptr, 0u, cand.data(), nullptr, kVocab);
        const auto gpu0 = run_gpu_step(st, ring, bitset, cand, {}, {}, {}, 0u, 0u, kBlocks);
        ctx.check(cpu0.token_id == 129 && gpu0.token_id == cpu0.token_id &&
                      gpu0.fallback_to_host == 0u && gpu0.best_logit == cpu0.best_logit,
                  "presence_penalty=0.5 within-block collision matches CPU exactly (row 0 -> 129)");

        const auto cpu1 = smp::in_wgp_sample_candidates_cpu(st, 0u, spec.data(), 1u, cand.data(), nullptr, kVocab);
        const auto gpu1 = run_gpu_step(st, ring, bitset, cand, {}, {}, spec, 0u, 0u, kBlocks);
        ctx.check(cpu1.token_id == 128 && gpu1.token_id == cpu1.token_id &&
                      gpu1.fallback_to_host == 0u && gpu1.best_logit == cpu1.best_logit,
                  "presence_penalty speculative prefix + tie-break matches CPU exactly (row 1 -> 128)");
    }

    {
        constexpr uint32_t kRingLen = 1024u;
        std::vector<int32_t> ring(kRingLen, -1);
        std::vector<uint32_t> bitset((kVocab + 31u) >> 5u, 0u);
        uint64_t total_steps = 0ull;
        for (int rep = 0; rep < 520; ++rep) {
            smp::in_wgp_history_ring_push(ring.data(), kRingLen, total_steps, 128);
            smp::in_wgp_history_ring_push(ring.data(), kRingLen, total_steps, 129);
            smp::in_wgp_history_ring_push(ring.data(), kRingLen, total_steps, 130);
        }
        smp::in_wgp_history_ring_push(ring.data(), kRingLen, total_steps, 128);
        smp::in_wgp_history_ring_push(ring.data(), kRingLen, total_steps, 129);

        std::vector<float> cand(kBlocks * 128u, 0.0f);
        cand[130] = 10.0f;
        cand[131] = 8.5f;

        smp::InWgpSamplingState st{};
        st.layout.lds_budget_bytes = 131072u;
        st.layout.history_ring_len = kRingLen;
        st.layout.penalty_table_entries = 256u;
        st.layout.scratch_bytes = 4096u;
        st.dry.enabled = 1u;
        st.dry.multiplier = 0.8f;
        st.dry.base = 1.75f;
        st.dry.allowed_length = 2u;
        st.dry.max_match_len = 32u;
        st.dry.penalty_cap_milli = 10000u;
        st.host_fallback_enabled = 1u;
        st.in_wgp_execution_allowed = 1u;
        st.vocab_size = kVocab;
        st.history_ring = ring.data();
        st.history_ring_len = kRingLen;
        st.history_total_steps = total_steps;
        st.presence_bitset = bitset.data();
        st.presence_bitset_words = static_cast<uint32_t>(bitset.size());
        st.max_rows = 1u;
        st.max_unique = kBlocks;

        const auto cpu_r = smp::in_wgp_sample_candidates_cpu(st, 0u, nullptr, 0u, cand.data(), nullptr, kVocab);
        const auto gpu_r = run_gpu_step(st, ring, bitset, cand, {}, {}, {}, 0u, 0u, kBlocks);
        ctx.check(cpu_r.token_id == 131 && gpu_r.token_id == 131 &&
                      gpu_r.fallback_to_host == 0u && gpu_r.best_logit == cpu_r.best_logit,
                  "DRY breaks 520x repeat loop across ring wrap on GPU with zero hash overflow and exact CPU parity");
    }

    {
        constexpr uint32_t kRingLen = 64u;
        std::vector<int32_t> ring(kRingLen, -1);
        std::vector<uint32_t> bitset((kVocab + 31u) >> 5u, 0u);

        smp::InWgpSamplingState st{};
        st.layout.lds_budget_bytes = 131072u;
        st.layout.history_ring_len = kRingLen;
        st.layout.penalty_table_entries = 256u;
        st.layout.dfa_table_bytes = dfa.actual_table_bytes;
        st.layout.scratch_bytes = 4096u;
        st.presence.presence_penalty = 0.5f;
        st.dry.enabled = 1u;
        st.dry.multiplier = 0.8f;
        st.dry.base = 1.75f;
        st.dry.allowed_length = 2u;
        st.dry.max_match_len = 16u;
        st.dry.penalty_cap_milli = 10000u;
        st.dfa = dfa.view();
        st.host_fallback_enabled = 1u;
        st.in_wgp_execution_allowed = 1u;
        st.vocab_size = kVocab;
        st.history_ring = ring.data();
        st.history_ring_len = kRingLen;
        st.presence_bitset = bitset.data();
        st.presence_bitset_words = static_cast<uint32_t>(bitset.size());
        st.max_rows = 1u;
        st.max_unique = kBlocks;
        st.dfa_current_state = dfa.start_state;

        const std::vector<int32_t> seq = {0, 2, 6, 14, 9, 15, 7, 2, 3, 5, 13, 1, 255};
        std::string json_out;
        for (int32_t want : seq) {
            std::vector<float> cand(kBlocks * 128u, 0.5f);
            cand[17] = 999.0f;
            cand[128] = 50.0f;
            cand[want] = 100.0f;
            const auto cpu_r = smp::in_wgp_sample_candidates_cpu(
                st, st.dfa_current_state, nullptr, 0u, cand.data(), nullptr, kVocab);
            const auto gpu_r = run_gpu_step(
                st, ring, bitset, cand, dfa.transitions, dfa.token_to_class,
                {}, 0u, st.dfa_current_state, kBlocks);
            ctx.check(gpu_r.fallback_to_host == 0u && gpu_r.token_id == cpu_r.token_id &&
                          gpu_r.next_dfa_state == cpu_r.next_dfa_state &&
                          gpu_r.token_id == want,
                      "GPU combined presence+DRY+JSON DFA step matches CPU exactly");
            smp::in_wgp_history_ring_push(ring.data(), kRingLen, st.history_total_steps, gpu_r.token_id);
            smp::presence_bitset_set(bitset.data(), static_cast<uint32_t>(bitset.size()), kVocab, gpu_r.token_id);
            st.dfa_current_state = gpu_r.next_dfa_state;
            if (gpu_r.token_id != 255) json_out += vocab[static_cast<size_t>(gpu_r.token_id)];
        }
        ctx.check(json_out == "{\"city\": \"Osaka\", \"count\": 99}",
                  "GPU JSON DFA generates exact valid JSON");

        std::vector<float> all_inf(kBlocks * 128u, -INFINITY);
        all_inf[17] = 100.0f;
        const auto dead_gpu = run_gpu_step(
            st, ring, bitset, all_inf, dfa.transitions, dfa.token_to_class,
            {}, 0u, st.dfa_current_state, kBlocks);
        ctx.check(dead_gpu.fallback_to_host == 1u && dead_gpu.token_id == -1 &&
                      dead_gpu.fallback_reason ==
                          static_cast<uint32_t>(smp::InWgpSamplingFallbackReason::DfaDeadEnd),
                  "GPU Dead-End triggers deterministic fallback_to_host=true");

        smp::InWgpSamplingState ov_st = st;
        ov_st.dfa.max_table_bytes = dfa.actual_table_bytes - 4u;
        std::vector<float> norm(kBlocks * 128u, 2.0f);
        const auto ov_gpu = run_gpu_step(
            ov_st, ring, bitset, norm, dfa.transitions, dfa.token_to_class,
            {}, 0u, ov_st.dfa_current_state, kBlocks);
        ctx.check(ov_gpu.fallback_to_host == 1u && ov_gpu.token_id == -1 &&
                      ov_gpu.fallback_reason ==
                          static_cast<uint32_t>(smp::InWgpSamplingFallbackReason::DfaTableOverflow),
                  "GPU DFA table overflow triggers fail-closed fallback_to_host=true");

        smp::InWgpSamplingState unsup_st = st;
        unsup_st.unsupported_constraints = 1u;
        unsup_st.in_wgp_execution_allowed = 0u;
        const auto un_gpu = run_gpu_step(
            unsup_st, ring, bitset, norm, dfa.transitions, dfa.token_to_class,
            {}, 0u, unsup_st.dfa_current_state, kBlocks);
        ctx.check(un_gpu.fallback_to_host == 1u && un_gpu.token_id == -1 &&
                      un_gpu.fallback_reason ==
                          static_cast<uint32_t>(smp::InWgpSamplingFallbackReason::UnsupportedConstraints),
                  "GPU unsupported_constraints triggers fail-closed fallback_to_host=true");
    }

    {
        auto part = mcu::GpuMcuCuPartition::create(0, 1u);
        ctx.check(part.ok(), "GpuMcuCuPartition::create(0, 1) succeeds");
        if (part.ok()) {
            auto q = mcu::GpuMcuAqlQueue::create_with_mask(
                0, mcu::AqlQueueOwner::GpuMcu, mcu::kAqlDefaultQueueSize,
                part.value().hsa_worker_cu_mask_view());
            ctx.check(q.ok(), "GpuMcuAqlQueue::create_with_mask succeeds");
            auto fsm_res = mcu::GpuMcuFsm::create_aql(0, part.value().hsa_control_cu_mask_view());
            ctx.check(fsm_res.ok(), "GpuMcuFsm::create_aql succeeds");
            if (q.ok() && fsm_res.ok()) {
                auto fsm = fsm_res.release();
                auto queue = q.release();

                constexpr uint32_t kNodes = 4u;
                constexpr uint32_t kRingLen = 64u;
                void* vram_ka = nullptr;
                uint32_t* dummy_out = nullptr;
                uint64_t* dummy_ts = nullptr;
                mcu::GpuMcuDeviceCompletion* comps = nullptr;
                mcu::McuPlanNode* d_plan = nullptr;
                mcu::McuKernelVariantDesc* d_vars = nullptr;
                mcu::GpuMcuRetainedPacket* d_ret = nullptr;
                mcu::McuKernargSourceDesc* d_srcs = nullptr;
                mcu::McuRuntimeNodeBinding* d_bind = nullptr;
                mcu::McuPtrArg* d_ptrs = nullptr;
                mcu::GpuMcuFsmRunContext* d_rctx = nullptr;
                uint32_t* h_sig = nullptr;
                uint32_t* d_sig = nullptr;
                mcu::McuMtpAcceptArgs* d_acc = nullptr;
                mcu::McuMtpAcceptOutput* h_acc_out = nullptr;
                mcu::McuMtpAcceptOutput* d_acc_out = nullptr;
                smp::InWgpSamplingState* d_samp = nullptr;
                int32_t* d_vtok = nullptr;
                float* d_rmax_v = nullptr;
                int32_t* d_rmax_i = nullptr;
                uint32_t* d_uc = nullptr;
                int32_t* d_ring = nullptr;
                uint32_t* d_bitset = nullptr;
                float* d_cand = nullptr;
                uint32_t* d_tr = nullptr;
                uint16_t* d_t2c = nullptr;

                (void)hipMalloc(&vram_ka, 4096u);
                (void)hipMalloc(&dummy_out, 64u);
                (void)hipMalloc(&dummy_ts, 64u);
                (void)hipMalloc(&comps, sizeof(mcu::GpuMcuDeviceCompletion));
                (void)hipMalloc(&d_plan, kNodes * sizeof(mcu::McuPlanNode));
                (void)hipMalloc(&d_vars, sizeof(mcu::McuKernelVariantDesc));
                (void)hipMalloc(&d_ret, sizeof(mcu::GpuMcuRetainedPacket));
                (void)hipMalloc(&d_srcs, kNodes * sizeof(mcu::McuKernargSourceDesc));
                (void)hipMalloc(&d_bind, kNodes * sizeof(mcu::McuRuntimeNodeBinding));
                (void)hipMalloc(&d_ptrs, sizeof(mcu::McuPtrArg));
                (void)hipMalloc(&d_rctx, sizeof(mcu::GpuMcuFsmRunContext));
                (void)hipHostMalloc(&h_sig, 8u * sizeof(uint32_t),
                                    hipHostMallocMapped | hipHostMallocCoherent);
                (void)hipHostGetDevicePointer(reinterpret_cast<void**>(&d_sig), h_sig, 0u);
                (void)hipMalloc(&d_acc, sizeof(mcu::McuMtpAcceptArgs));
                (void)hipHostMalloc(&h_acc_out, sizeof(mcu::McuMtpAcceptOutput),
                                    hipHostMallocMapped | hipHostMallocCoherent);
                (void)hipHostGetDevicePointer(reinterpret_cast<void**>(&d_acc_out), h_acc_out, 0u);
                (void)hipMalloc(&d_samp, sizeof(smp::InWgpSamplingState));
                (void)hipMalloc(&d_vtok, 8u * sizeof(int32_t));
                (void)hipMalloc(&d_rmax_v, 16u * sizeof(float));
                (void)hipMalloc(&d_rmax_i, 16u * sizeof(int32_t));
                (void)hipMalloc(&d_uc, sizeof(uint32_t));
                (void)hipMalloc(&d_ring, kRingLen * sizeof(int32_t));
                (void)hipMalloc(&d_bitset, 8u * sizeof(uint32_t));
                (void)hipMalloc(&d_cand, 6u * kBlocks * 128u * sizeof(float));
                (void)hipMalloc(&d_tr, dfa.transitions.size() * sizeof(uint32_t));
                (void)hipMalloc(&d_t2c, dfa.token_to_class.size() * sizeof(uint16_t));

                std::memset(h_sig, 0, 8u * sizeof(uint32_t));
                (void)hipMemset(d_rctx, 0, sizeof(mcu::GpuMcuFsmRunContext));
                (void)hipMemset(d_bitset, 0, 8u * sizeof(uint32_t));
                std::vector<int32_t> init_ring(kRingLen, -1);
                (void)hipMemcpy(d_ring, init_ring.data(), kRingLen * sizeof(int32_t), hipMemcpyHostToDevice);
                const uint32_t uc_h = kBlocks;
                (void)hipMemcpy(d_uc, &uc_h, sizeof(uc_h), hipMemcpyHostToDevice);
                (void)hipMemcpy(d_tr, dfa.transitions.data(),
                                dfa.transitions.size() * sizeof(uint32_t), hipMemcpyHostToDevice);
                (void)hipMemcpy(d_t2c, dfa.token_to_class.data(),
                                dfa.token_to_class.size() * sizeof(uint16_t), hipMemcpyHostToDevice);

                std::array<mcu::McuPlanNode, kNodes> h_plan{};
                h_plan[0].flags = mcu::kMcuNodeInWgpMtpAccept;
                h_plan[0].next = 1u;
                h_plan[1].flags = mcu::kMcuNodeEnd;
                h_plan[1].next = mcu::kMcuNoNext;
                std::array<mcu::McuKernargSourceDesc, kNodes> h_srcs{};
                h_srcs[0] = {reinterpret_cast<uint64_t>(d_ptrs), sizeof(mcu::McuPtrArg),
                             mcu::kMcuKernargSourcePrepared};
                std::array<mcu::McuRuntimeNodeBinding, kNodes> h_bind{};
                for (auto& b : h_bind) {
                    b.enabled = 1u;
                    b.variant_override = 0xFFFFFFFFu;
                }
                mcu::McuPtrArg h_ptr{reinterpret_cast<uint64_t>(d_acc)};
                mcu::McuKernelVariantDesc h_var{};
                h_var.variant_id = 0u;
                h_var.workgroup_x = 256u;
                h_var.workgroup_count_x = 1u;
                mcu::GpuMcuRetainedPacket h_ret{};
                (void)hipMemcpy(d_vars, &h_var, sizeof(h_var), hipMemcpyHostToDevice);
                (void)hipMemcpy(d_ret, &h_ret, sizeof(h_ret), hipMemcpyHostToDevice);
                (void)hipMemcpy(d_ptrs, &h_ptr, sizeof(h_ptr), hipMemcpyHostToDevice);
                (void)hipMemcpy(d_plan, h_plan.data(), sizeof(h_plan), hipMemcpyHostToDevice);
                (void)hipMemcpy(d_srcs, h_srcs.data(), sizeof(h_srcs), hipMemcpyHostToDevice);
                (void)hipMemcpy(d_bind, h_bind.data(), sizeof(h_bind), hipMemcpyHostToDevice);

                mcu::GpuMcuFsmConfig cfg{};
                cfg.queue = queue.device_queue_view();
                cfg.plan = d_plan;
                cfg.node_count = kNodes;
                cfg.plan_id = 0x53414d50u;
                cfg.variants = d_vars;
                cfg.variant_count = 1u;
                cfg.retained = d_ret;
                cfg.retained_count = 1u;
                cfg.runtime_node_bindings = d_bind;
                cfg.runtime_node_binding_count = kNodes;
                cfg.kernarg_sources = d_srcs;
                cfg.kernarg_source_count = kNodes;
                cfg.kernarg_base = reinterpret_cast<uint64_t>(vram_ka);
                cfg.kernarg_slot_stride = 512u;
                cfg.kernarg_slot_count = 4u;
                cfg.completions = comps;
                cfg.completion_count = 1u;
                cfg.output_base = reinterpret_cast<uint64_t>(dummy_out);
                cfg.timestamps_base = reinterpret_cast<uint64_t>(dummy_ts);
                cfg.lds_budget_bytes = 2048u;
                cfg.prepared_enabled = 1u;
                cfg.idle_sleep = 1u;
                cfg.start_signal = d_sig + 0;
                cfg.done_signal = d_sig + 1;
                cfg.result_code = d_sig + 2;
                cfg.external_active_rows = d_sig + 3;
                cfg.external_pc_range = d_sig + 4;
                cfg.device_run_ctx = d_rctx;

                ctx.check(fsm.configure(cfg).ok(), "FSM configure succeeds");
                ctx.check(fsm.start().ok(), "FSM start succeeds");

                auto run_fsm_accept_k = [&](uint32_t epoch,
                                            uint32_t drafts_k,
                                            const std::vector<int32_t>& vtok,
                                            const std::vector<float>& cand_all,
                                            const smp::InWgpSamplingState& s_cfg) {
                    (void)hipMemcpy(d_vtok, vtok.data(), vtok.size() * sizeof(int32_t), hipMemcpyHostToDevice);
                    (void)hipMemcpy(d_cand, cand_all.data(), cand_all.size() * sizeof(float), hipMemcpyHostToDevice);
                    (void)hipMemcpy(d_samp, &s_cfg, sizeof(s_cfg), hipMemcpyHostToDevice);
                    mcu::McuMtpAcceptArgs acc{};
                    acc.verify_tokens = d_vtok;
                    acc.refine_max_val = d_rmax_v;
                    acc.refine_max_id = d_rmax_i;
                    acc.unique_count = d_uc;
                    acc.output = d_acc_out;
                    acc.drafts = drafts_k;
                    acc.max_drafts = drafts_k;
                    acc.max_unique = kBlocks;
                    acc.remaining_tokens = 16u;
                    acc.stop_token_count = 1u;
                    acc.stop_tokens[0] = 255;
                    acc.sampling_state = d_samp;
                    *h_acc_out = mcu::McuMtpAcceptOutput{};
                    (void)hipMemcpy(d_acc, &acc, sizeof(acc), hipMemcpyHostToDevice);
                    (void)hipDeviceSynchronize();

                    h_sig[3] = drafts_k + 1u;
                    h_sig[4] = 0u;
                    h_sig[5] = kNodes;
                    h_sig[6] = 0u;
                    std::atomic_ref<uint32_t>(h_sig[0]).store(epoch, std::memory_order_release);
                    const auto t0 = std::chrono::steady_clock::now();
                    while (std::atomic_ref<uint32_t>(h_sig[1]).load(std::memory_order_acquire) != epoch) {
                        if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5)) break;
                    }
                };
                auto run_fsm_accept = [&](uint32_t epoch,
                                          const std::vector<int32_t>& vtok,
                                          const std::vector<float>& cand_all,
                                          const smp::InWgpSamplingState& s_cfg) {
                    run_fsm_accept_k(epoch, 2u, vtok, cand_all, s_cfg);
                };

                smp::InWgpSamplingState s_cfg{};
                s_cfg.layout.lds_budget_bytes = 131072u;
                s_cfg.layout.history_ring_len = kRingLen;
                s_cfg.layout.penalty_table_entries = 256u;
                s_cfg.layout.dfa_table_bytes = dfa.actual_table_bytes;
                s_cfg.layout.scratch_bytes = 4096u;
                s_cfg.presence.presence_penalty = 0.5f;
                s_cfg.dry.enabled = 1u;
                s_cfg.dry.multiplier = 0.8f;
                s_cfg.dry.base = 1.75f;
                s_cfg.dry.allowed_length = 2u;
                s_cfg.dry.max_match_len = 16u;
                s_cfg.dry.penalty_cap_milli = 10000u;
                s_cfg.dfa = dfa.view();
                s_cfg.dfa.transitions = d_tr;
                s_cfg.dfa.token_to_class = d_t2c;
                s_cfg.host_fallback_enabled = 1u;
                s_cfg.in_wgp_execution_allowed = 1u;
                s_cfg.vocab_size = kVocab;
                s_cfg.history_ring = d_ring;
                s_cfg.history_ring_len = kRingLen;
                s_cfg.presence_bitset = d_bitset;
                s_cfg.presence_bitset_words = 8u;
                s_cfg.cand_logits = d_cand;
                s_cfg.max_rows = 4u;
                s_cfg.max_unique = kBlocks;
                s_cfg.dfa_current_state = dfa.start_state;

                std::vector<float> cand_all(4u * kBlocks * 128u, 0.5f);
                cand_all[0u * kVocab + 17] = 500.0f;
                cand_all[0u * kVocab + 0] = 20.0f;
                cand_all[1u * kVocab + 17] = 500.0f;
                cand_all[1u * kVocab + 2] = 20.0f;
                cand_all[2u * kVocab + 17] = 500.0f;
                cand_all[2u * kVocab + 6] = 20.0f;
                run_fsm_accept(1u, {5, 0, 2}, cand_all, s_cfg);
                ctx.check(h_sig[2] == 0u, "FSM InWgpMtpAccept returns rc=0");
                ctx.check(h_acc_out->fallback_to_host == 0u && h_acc_out->accepted_drafts == 2u &&
                              h_acc_out->emitted_count == 3u && h_acc_out->emitted[0] == 0 &&
                              h_acc_out->emitted[1] == 2 && h_acc_out->emitted[2] == 6,
                          "FSM InWgpMtpAccept accepts 2 JSON drafts and emits { \" city");

                std::vector<float> cand_dead(4u * kBlocks * 128u, -INFINITY);
                cand_dead[0u * kVocab + 17] = 100.0f;
                run_fsm_accept(2u, {6, 17, 17}, cand_dead, s_cfg);
                ctx.check(h_sig[2] == 0u, "FSM Dead-End returns rc=0 cleanly");
                ctx.check(h_acc_out->fallback_to_host == 1u && h_acc_out->committed == 0u &&
                              h_acc_out->emitted_count == 0u &&
                              h_acc_out->fallback_reason ==
                                  static_cast<uint32_t>(smp::InWgpSamplingFallbackReason::DfaDeadEnd),
                          "FSM InWgpMtpAccept Dead-End triggers clean host fallback");

                ctx.check(fsm.external_epoch_seen() == 2u,
                          "FSM tracks external_epoch_seen == 2 before stop/restart");
                ctx.check(fsm.stop(&queue).ok(), "FSM stop succeeds before monotonic restart");
                ctx.check(fsm.external_epoch_seen() == 2u,
                          "FSM preserves external_epoch_seen == 2 across stop");
                ctx.check(fsm.start().ok(), "FSM monotonic restart succeeds");
                run_fsm_accept(3u, {5, 0, 2}, cand_all, s_cfg);
                ctx.check(h_sig[2] == 0u && h_acc_out->fallback_to_host == 0u &&
                              h_acc_out->accepted_drafts == 2u && fsm.external_epoch_seen() == 3u,
                          "FSM monotonic restart executes epoch=3 cleanly without epoch reset");

                {
                    smp::InWgpSamplingState k4_cfg{};
                    k4_cfg.layout.lds_budget_bytes = 131072u;
                    k4_cfg.layout.history_ring_len = kRingLen;
                    k4_cfg.layout.penalty_table_entries = 256u;
                    k4_cfg.layout.scratch_bytes = 4096u;
                    k4_cfg.presence.presence_penalty = 1.5f;
                    k4_cfg.stochastic.temperature = 0.7f;
                    k4_cfg.stochastic.top_p = 0.80f;
                    k4_cfg.stochastic.top_k = 20u;
                    k4_cfg.stochastic.seed = 20261217ull;
                    k4_cfg.stochastic.sample_index = 100ull;
                    k4_cfg.host_fallback_enabled = 1u;
                    k4_cfg.in_wgp_execution_allowed = 1u;
                    k4_cfg.vocab_size = kVocab;
                    k4_cfg.history_ring = d_ring;
                    k4_cfg.history_ring_len = kRingLen;
                    k4_cfg.presence_bitset = d_bitset;
                    k4_cfg.presence_bitset_words = 8u;
                    k4_cfg.cand_logits = d_cand;
                    k4_cfg.max_rows = 5u;
                    k4_cfg.max_unique = kBlocks;

                    (void)hipMemset(d_bitset, 0, 8u * sizeof(uint32_t));
                    std::vector<float> cand_k4(5u * kVocab, -20.0f);
                    const std::array<int32_t, 5> expected_k4{10, 20, 30, 40, 50};
                    for (uint32_t r = 0u; r < 5u; ++r) {
                        cand_k4[r * kVocab + static_cast<uint32_t>(expected_k4[r])] = 12.0f;
                        if (r == 4u) {
                            cand_k4[r * kVocab + 40u] = 13.0f;
                        }
                    }
                    const std::vector<int32_t> vtok_k4{5, 10, 20, 30, 40};
                    run_fsm_accept_k(4u, 4u, vtok_k4, cand_k4, k4_cfg);
                    ctx.check(h_sig[2] == 0u && h_acc_out->fallback_to_host == 0u &&
                                  h_acc_out->accepted_drafts == 4u && h_acc_out->committed == 5u &&
                                  h_acc_out->emitted_count == 5u &&
                                  h_acc_out->emitted[0] == 10 && h_acc_out->emitted[1] == 20 &&
                                  h_acc_out->emitted[2] == 30 && h_acc_out->emitted[3] == 40 &&
                                  h_acc_out->emitted[4] == 50,
                              "FSM InWgpMtpAccept K=4 (5 rows) stochastic+presence accepts 4 drafts and penalizes 4th spec token");
                }

                {
                    smp::InWgpSamplingState stoch_s{};
                    stoch_s.layout.history_ring_len = kRingLen;
                    stoch_s.layout.penalty_table_entries = 64u;
                    stoch_s.layout.scratch_bytes = 16384u;
                    stoch_s.layout.lds_budget_bytes = smp::kInWgpSamplingLdsBudgetBytes;
                    stoch_s.presence.presence_penalty = 1.0f;
                    stoch_s.dry.enabled = 1u;
                    stoch_s.dry.multiplier = 0.8f;
                    stoch_s.dry.base = 1.75f;
                    stoch_s.dry.allowed_length = 2u;
                    stoch_s.dry.max_match_len = 16u;
                    stoch_s.dry.penalty_cap_milli = 10000u;
                    stoch_s.host_fallback_enabled = 1u;
                    stoch_s.in_wgp_execution_allowed = 1u;
                    stoch_s.vocab_size = 1024u;
                    stoch_s.history_ring_len = kRingLen;
                    stoch_s.presence_bitset_words = 32u;
                    stoch_s.max_rows = 4u;
                    stoch_s.max_unique = 8u;

                    std::vector<int32_t> s_ring(kRingLen, -1);
                    std::vector<uint32_t> s_bits(32u, 0u);
                    for (int32_t tok : {10, 20, 30, 10, 20}) {
                        smp::in_wgp_history_ring_push(s_ring.data(), kRingLen, stoch_s.history_total_steps, tok);
                        smp::presence_bitset_set(s_bits.data(), 32u, 1024u, tok);
                    }
                    std::vector<float> s_logits(4u * 1024u, -3.0f);
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        for (uint32_t i = 0u; i < 64u; ++i) {
                            s_logits[r * 1024u + i] = 4.0f - static_cast<float>(i) * 0.08f + static_cast<float>(r) * 0.01f;
                        }
                    }

                    bool topk_all_match = true;
                    for (uint64_t seed : {1ull, 42ull, 2026ull}) {
                        for (uint32_t row = 0u; row < 3u; ++row) {
                            smp::InWgpSamplingState st = stoch_s;
                            st.stochastic.temperature = 0.7f;
                            st.stochastic.top_p = 0.95f;
                            st.stochastic.top_k = 20u;
                            st.stochastic.min_p = 0.02f;
                            st.stochastic.seed = seed;
                            st.stochastic.sample_index = 10u;

                            const std::vector<int32_t> full_sp{12, 14};
                            const std::vector<int32_t> sp(full_sp.begin(), full_sp.begin() + row);
                            const auto gpu_r = run_gpu_step(
                                st, s_ring, s_bits, s_logits, {}, {}, sp, row, 0u, 8u);
                            st.history_ring = s_ring.data();
                            st.presence_bitset = s_bits.data();
                            st.stochastic.sample_index = 10u + row;
                            const auto cpu_r = smp::in_wgp_sample_candidates_cpu(
                                st, 0u, sp.empty() ? nullptr : sp.data(), row,
                                s_logits.data() + row * 1024u, nullptr, 1024u);
                            if (gpu_r.fallback_to_host != 0u || cpu_r.fallback_to_host != 0u ||
                                gpu_r.token_id != cpu_r.token_id ||
                                std::fabs(gpu_r.best_logit - cpu_r.best_logit) > 1e-6f) {
                                topk_all_match = false;
                            }
                        }
                    }
                    ctx.check(topk_all_match,
                              "Stochastic top_k=20 + top_p + min_p + presence + DRY GPU == CPU bit-exact");

                    bool full_all_match = true;
                    for (uint64_t seed : {7ull, 99ull}) {
                        smp::InWgpSamplingState st = stoch_s;
                        st.stochastic.temperature = 0.8f;
                        st.stochastic.top_p = 0.9f;
                        st.stochastic.top_k = 0u;
                        st.stochastic.min_p = 0.05f;
                        st.stochastic.seed = seed;
                        st.stochastic.sample_index = 3u;

                        const auto gpu_r = run_gpu_step(
                            st, s_ring, s_bits, s_logits, {}, {}, {}, 1u, 0u, 8u);
                        st.history_ring = s_ring.data();
                        st.presence_bitset = s_bits.data();
                        st.stochastic.sample_index = 4u;
                        const auto cpu_r = smp::in_wgp_sample_candidates_cpu(
                            st, 0u, nullptr, 0u, s_logits.data() + 1024u, nullptr, 1024u);
                        if (gpu_r.fallback_to_host != 0u || cpu_r.fallback_to_host != 0u ||
                            gpu_r.token_id != cpu_r.token_id) {
                            full_all_match = false;
                        }
                    }
                    ctx.check(full_all_match,
                              "Stochastic full-vocab (top_k=0) top_p + min_p + presence + DRY GPU == CPU");

                    std::vector<float> tied_logits(4u * 1024u, 2.5f);
                    smp::InWgpSamplingState tied_st = stoch_s;
                    tied_st.presence.presence_penalty = 0.0f;
                    tied_st.dry.enabled = 0u;
                    tied_st.stochastic.temperature = 0.6f;
                    tied_st.stochastic.top_p = 0.95f;
                    tied_st.stochastic.top_k = 20u;
                    tied_st.stochastic.seed = 12345ull;
                    tied_st.stochastic.sample_index = 0u;
                    const auto gpu_tied = run_gpu_step(
                        tied_st, s_ring, s_bits, tied_logits, {}, {}, {}, 0u, 0u, 8u);
                    tied_st.history_ring = s_ring.data();
                    tied_st.presence_bitset = s_bits.data();
                    const auto cpu_tied = smp::in_wgp_sample_candidates_cpu(
                        tied_st, 0u, nullptr, 0u, tied_logits.data(), nullptr, 1024u);
                    ctx.check(gpu_tied.fallback_to_host == 0u && cpu_tied.fallback_to_host == 0u &&
                                  gpu_tied.token_id == cpu_tied.token_id &&
                                  gpu_tied.token_id >= 0 && gpu_tied.token_id < 20,
                              "Stochastic top_k=20 radix tie-fallback GPU == CPU bit-exact");

                    smp::InWgpSamplingState budget_ln = stoch_s;
                    budget_ln.layout.history_ring_len = smp::kInWgpDefaultHistoryRingLen;
                    budget_ln.history_ring_len = smp::kInWgpDefaultHistoryRingLen;
                    budget_ln.presence.penalty_last_n = 4096u;
                    budget_ln.stochastic.temperature = 0.7f;
                    budget_ln.stochastic.top_k = 0u;
                    budget_ln.stochastic.top_p = 0.95f;
                    std::vector<int32_t> big_ring(smp::kInWgpDefaultHistoryRingLen, -1);
                    const auto gpu_ln = run_gpu_step(
                        budget_ln, big_ring, s_bits, s_logits, {}, {}, {}, 0u, 0u, 8u);
                    ctx.check(gpu_ln.fallback_to_host == 1u &&
                                  gpu_ln.fallback_reason ==
                                      static_cast<uint32_t>(smp::InWgpSamplingFallbackReason::SamplingBudgetExceeded),
                              "GPU full-vocab top_k=0 + penalty_last_n=4096 falls back with SamplingBudgetExceeded");

                    smp::InWgpSamplingState budget_fr = budget_ln;
                    budget_fr.stochastic.top_k = 256u;
                    budget_fr.presence.presence_penalty = 0.0f;
                    budget_fr.presence.frequency_penalty = 0.5f;
                    budget_fr.presence.penalty_last_n = 0u;
                    const auto gpu_fr = run_gpu_step(
                        budget_fr, big_ring, s_bits, s_logits, {}, {}, {}, 0u, 0u, 8u);
                    ctx.check(gpu_fr.fallback_to_host == 1u &&
                                  gpu_fr.fallback_reason ==
                                      static_cast<uint32_t>(smp::InWgpSamplingFallbackReason::SamplingBudgetExceeded),
                              "GPU full-vocab top_k=256 + frequency_penalty!=0 falls back with SamplingBudgetExceeded");

                    smp::InWgpSamplingState high_rej = stoch_s;
                    high_rej.presence.presence_penalty = 0.0f;
                    high_rej.dry.enabled = 0u;
                    high_rej.stochastic.temperature = 1.0f;
                    high_rej.stochastic.top_k = 0u;
                    high_rej.stochastic.top_p = 1e-4f;
                    high_rej.stochastic.min_p = 0.0f;
                    high_rej.stochastic.seed = 2026u;
                    high_rej.stochastic.sample_index = 0u;
                    const auto gpu_rej = run_gpu_step(
                        high_rej, s_ring, s_bits, tied_logits, {}, {}, {}, 0u, 0u, 8u);
                    high_rej.history_ring = s_ring.data();
                    high_rej.presence_bitset = s_bits.data();
                    const auto cpu_rej = smp::in_wgp_sample_candidates_cpu(
                        high_rej, 0u, nullptr, 0u, tied_logits.data(), nullptr, 1024u);
                    ctx.check(gpu_rej.fallback_to_host == 1u && cpu_rej.fallback_to_host == 1u &&
                                  gpu_rej.fallback_reason == cpu_rej.fallback_reason &&
                                  gpu_rej.fallback_reason ==
                                      static_cast<uint32_t>(smp::InWgpSamplingFallbackReason::SamplingBudgetExceeded),
                              "GPU high-rejection full-vocab sampling hits 32-attempt cap and matches CPU");
                }

                ctx.check(fsm.shutdown(&queue).ok(), "FSM shutdown succeeds");
                ctx.check(queue.shutdown().ok(), "queue shutdown succeeds");

                (void)hipFree(vram_ka);
                (void)hipFree(dummy_out);
                (void)hipFree(dummy_ts);
                (void)hipFree(comps);
                (void)hipFree(d_plan);
                (void)hipFree(d_vars);
                (void)hipFree(d_ret);
                (void)hipFree(d_srcs);
                (void)hipFree(d_bind);
                (void)hipFree(d_ptrs);
                (void)hipFree(d_rctx);
                (void)hipHostFree(h_sig);
                (void)hipFree(d_acc);
                (void)hipHostFree(h_acc_out);
                (void)hipFree(d_samp);
                (void)hipFree(d_vtok);
                (void)hipFree(d_rmax_v);
                (void)hipFree(d_rmax_i);
                (void)hipFree(d_uc);
                (void)hipFree(d_ring);
                (void)hipFree(d_bitset);
                (void)hipFree(d_cand);
                (void)hipFree(d_tr);
                (void)hipFree(d_t2c);
            }
            (void)part.value().shutdown();
        }
    }

    {
        constexpr uint32_t kV = 2048u;
        constexpr uint32_t kBlks = 10u;
        constexpr uint32_t kWords = (kV + 31u) >> 5u;
        std::vector<float> h_logits(kV, -6.0f);
        for (uint32_t i = 0u; i < kV; ++i) {
            h_logits[i] = std::cos(static_cast<float>(i) * 0.097f) * 3.0f -
                          static_cast<float>(i % 17u) * 0.05f;
        }
        h_logits[256] = 4.0f;
        h_logits[257] = 4.0f;
        const std::array<int32_t, kBlks> h_blks{0, 2, 3, 5, 7, 8, 9, 11, 13, 15};
        std::vector<uint32_t> h_bits(kWords, 0u);
        smp::presence_bitset_set(h_bits.data(), kWords, kV, 256);
        const std::array<int32_t, 4> h_spec{257, 640, 128, 384};

        float* d_logits = nullptr;
        int32_t* d_blks = nullptr;
        uint32_t* d_bits = nullptr;
        int32_t* d_spec = nullptr;
        int32_t* d_out = nullptr;
        float* d_margin = nullptr;
        ctx.check(hipMalloc(&d_logits, kV * sizeof(float)) == hipSuccess &&
                  hipMalloc(&d_blks, kBlks * sizeof(int32_t)) == hipSuccess &&
                  hipMalloc(&d_bits, kWords * sizeof(uint32_t)) == hipSuccess &&
                  hipMalloc(&d_spec, h_spec.size() * sizeof(int32_t)) == hipSuccess &&
                  hipMalloc(&d_out, sizeof(int32_t)) == hipSuccess &&
                  hipMalloc(&d_margin, sizeof(float)) == hipSuccess,
                  "screened gumbel gpu alloc");
        if (d_logits && d_blks && d_bits && d_spec && d_out && d_margin) {
            ctx.check(hipMemcpy(d_logits, h_logits.data(), kV * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                      hipMemcpy(d_blks, h_blks.data(), kBlks * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                      hipMemcpy(d_bits, h_bits.data(), kWords * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess &&
                      hipMemcpy(d_spec, h_spec.data(), h_spec.size() * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess,
                      "screened gumbel gpu upload");

            bool parity_ok = true;
            auto check_margin = [&](uint32_t blocks, uint32_t k, float pp, float expected, bool valid) {
                ctx.check(hipMemcpy(d_logits, h_logits.data(), kV * sizeof(float), hipMemcpyHostToDevice) == hipSuccess,
                          "screened margin upload");
                hipLaunchKernelGGL(
                    test_in_wgp_screened_gumbel_kernel, dim3(1), dim3(256), 0, nullptr,
                    d_logits, kV, d_blks, blocks, 1.0f, 1.0f, 0.0f, k,
                    77777ull, 19ull, pp, d_bits, kWords, d_spec, 4u, d_out, d_margin);
                int32_t token = -99;
                float margin = -1.0f;
                ctx.check(hipGetLastError() == hipSuccess && hipDeviceSynchronize() == hipSuccess &&
                              hipMemcpy(&token, d_out, sizeof(token), hipMemcpyDeviceToHost) == hipSuccess &&
                              hipMemcpy(&margin, d_margin, sizeof(margin), hipMemcpyDeviceToHost) == hipSuccess &&
                              (valid ? (token == 384 || token == 7) : token == -1) && margin == expected,
                          "screened margin and candidate validity");
            };
            const auto saved_logits = h_logits;
            std::fill(h_logits.begin(), h_logits.end(), -INFINITY);
            check_margin(0u, 20u, 0.0f, INFINITY, false);
            check_margin(kBlks, 20u, 0.0f, INFINITY, false);
            h_logits[384] = 6.0f;
            check_margin(kBlks, 20u, 0.0f, INFINITY, true);
            h_logits[7] = 6.0f;
            check_margin(kBlks, 1u, 0.0f, INFINITY, true);
            check_margin(kBlks, 20u, 0.0f, 0.0f, true);
            check_margin(kBlks, 64u, 1.5f, 1.5f, true);
            h_logits[7] = 4.0f;
            check_margin(kBlks, 20u, 1.5f, 0.5f, true);
            h_logits[640] = NAN;
            check_margin(kBlks, 20u, 0.0f, INFINITY, false);
            h_logits[640] = INFINITY;
            check_margin(kBlks, 64u, 0.0f, INFINITY, false);
            h_logits = saved_logits;
            ctx.check(hipMemcpy(d_logits, h_logits.data(), kV * sizeof(float), hipMemcpyHostToDevice) == hipSuccess,
                      "restore screened logits");
            for (uint32_t scnt : {2u, 3u, 4u}) {
                for (uint32_t k : {1u, 20u, 32u, 33u, 64u}) {
                    for (float pp : {0.0f, 1.5f}) {
                        hipLaunchKernelGGL(
                            test_in_wgp_screened_gumbel_kernel, dim3(1), dim3(256), 0, nullptr,
                            d_logits, kV, d_blks, kBlks, 0.85f, 0.90f, 0.02f, k,
                            77777ull, 19ull, pp, d_bits, kWords, d_spec, scnt, d_out, d_margin);
                        int32_t gpu_tok = -99;
                        float gpu_margin = -1.0f;
                        ctx.check(hipGetLastError() == hipSuccess && hipDeviceSynchronize() == hipSuccess &&
                                  hipMemcpy(&gpu_tok, d_out, sizeof(int32_t), hipMemcpyDeviceToHost) == hipSuccess &&
                                  hipMemcpy(&gpu_margin, d_margin, sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                                  "screened gumbel gpu launch and readback");
                        float cpu_margin = -1.0f;
                        const int32_t cpu_tok = smp::in_wgp_sample_screened_topk_gumbel_cpu(
                            h_logits.data(), kV, h_blks.data(), kBlks,
                            0.85f, 0.90f, 0.02f, k, 77777ull, 19ull,
                            pp, h_bits.data(), kWords, h_spec.data(), scnt, &cpu_margin);
                        const bool margin_match =
                            (std::isinf(gpu_margin) && std::isinf(cpu_margin) &&
                             (gpu_margin > 0.0f) == (cpu_margin > 0.0f)) ||
                            (std::isfinite(gpu_margin) && std::isfinite(cpu_margin) &&
                             std::fabs(gpu_margin - cpu_margin) <= 1e-5f);
                        if (gpu_tok != cpu_tok || cpu_tok < 0 || !margin_match ||
                            (k == 1u ? !std::isinf(gpu_margin) : (!std::isfinite(gpu_margin) || gpu_margin < 0.0f))) {
                            std::fprintf(stderr, "screened gumbel mismatch: scnt=%u k=%u pp=%.2f gpu=(%d,%.4f) cpu=(%d,%.4f)\n",
                                         scnt, k, pp, gpu_tok, gpu_margin, cpu_tok, cpu_margin);
                            parity_ok = false;
                        }
                    }
                }
            }
            ctx.check(parity_ok,
                      "in_wgp_sample_screened_topk_gumbel_wgp matches CPU bit-exact for spec_count=2,3,4 K=1,20,32,33,64 and valid margin");
        }
        if (d_logits) (void)hipFree(d_logits);
        if (d_blks) (void)hipFree(d_blks);
        if (d_bits) (void)hipFree(d_bits);
        if (d_spec) (void)hipFree(d_spec);
        if (d_out) (void)hipFree(d_out);
        if (d_margin) (void)hipFree(d_margin);
    }

    {
        auto part = mcu::GpuMcuCuPartition::create(0, 1u);
        ctx.check(part.ok(), "coupled draft CU partition create succeeds");
        if (part.ok()) {
            auto q = mcu::GpuMcuAqlQueue::create_with_mask(
                0, mcu::AqlQueueOwner::GpuMcu, mcu::kAqlDefaultQueueSize,
                part.value().hsa_worker_cu_mask_view());
            auto fsm_res = mcu::GpuMcuFsm::create_aql(0, part.value().hsa_control_cu_mask_view());
            ctx.check(q.ok() && fsm_res.ok(), "coupled draft AQL queue and FSM create succeed");
            if (q.ok() && fsm_res.ok()) {
                auto fsm = fsm_res.release();
                auto queue = q.release();

                constexpr uint32_t kV = 512u;
                constexpr uint32_t kBlks = 4u;
                constexpr uint32_t kWords = (kV + 31u) >> 5u;
                constexpr uint32_t kNodes = 2u;
                constexpr uint32_t kBindings = 8u;
                void* vram_ka = nullptr;
                uint32_t* dummy_out = nullptr;
                uint64_t* dummy_ts = nullptr;
                mcu::GpuMcuDeviceCompletion* comps = nullptr;
                mcu::McuPlanNode* d_plan = nullptr;
                mcu::McuKernelVariantDesc* d_vars = nullptr;
                mcu::GpuMcuRetainedPacket* d_ret = nullptr;
                mcu::McuKernargSourceDesc* d_srcs = nullptr;
                mcu::McuRuntimeNodeBinding* d_bind = nullptr;
                mcu::McuPtrArg* d_ptrs = nullptr;
                mcu::GpuMcuFsmRunContext* d_rctx = nullptr;
                uint32_t* h_sig = nullptr;
                uint32_t* d_sig = nullptr;
                mcu::McuMtpDraftStepArgs* d_step = nullptr;
                smp::InWgpSamplingState* d_samp = nullptr;
                float* d_logits = nullptr;
                int32_t* d_blks = nullptr;
                uint32_t* d_bits = nullptr;
                uint32_t* d_uc = nullptr;
                float* d_rmax_v = nullptr;
                int32_t* d_rmax_i = nullptr;
                int32_t* d_vtok = nullptr;
                uint32_t* d_vpos = nullptr;
                uint32_t* d_vrows = nullptr;
                uint32_t* d_hrows = nullptr;
                uint32_t* d_bflag = nullptr;
                uint32_t* d_lstep = nullptr;
                uint32_t* d_pfa = nullptr;
                mcu::McuMtpAcceptArgs* d_acc = nullptr;

                const bool alloc_ok =
                    hipMalloc(&vram_ka, 4096u) == hipSuccess &&
                    hipMalloc(&dummy_out, 64u) == hipSuccess &&
                    hipMalloc(&dummy_ts, 64u) == hipSuccess &&
                    hipMalloc(&comps, sizeof(mcu::GpuMcuDeviceCompletion)) == hipSuccess &&
                    hipMalloc(&d_plan, kNodes * sizeof(mcu::McuPlanNode)) == hipSuccess &&
                    hipMalloc(&d_vars, sizeof(mcu::McuKernelVariantDesc)) == hipSuccess &&
                    hipMalloc(&d_ret, sizeof(mcu::GpuMcuRetainedPacket)) == hipSuccess &&
                    hipMalloc(&d_srcs, kNodes * sizeof(mcu::McuKernargSourceDesc)) == hipSuccess &&
                    hipMalloc(&d_bind, kBindings * sizeof(mcu::McuRuntimeNodeBinding)) == hipSuccess &&
                    hipMalloc(&d_ptrs, sizeof(mcu::McuPtrArg)) == hipSuccess &&
                    hipMalloc(&d_rctx, sizeof(mcu::GpuMcuFsmRunContext)) == hipSuccess &&
                    hipHostMalloc(&h_sig, 8u * sizeof(uint32_t),
                                  hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess &&
                    hipHostGetDevicePointer(reinterpret_cast<void**>(&d_sig), h_sig, 0u) == hipSuccess &&
                    hipMalloc(&d_step, sizeof(mcu::McuMtpDraftStepArgs)) == hipSuccess &&
                    hipMalloc(&d_samp, sizeof(smp::InWgpSamplingState)) == hipSuccess &&
                    hipMalloc(&d_logits, kV * sizeof(float)) == hipSuccess &&
                    hipMalloc(&d_blks, kBlks * sizeof(int32_t)) == hipSuccess &&
                    hipMalloc(&d_bits, kWords * sizeof(uint32_t)) == hipSuccess &&
                    hipMalloc(&d_uc, sizeof(uint32_t)) == hipSuccess &&
                    hipMalloc(&d_rmax_v, 16u * sizeof(float)) == hipSuccess &&
                    hipMalloc(&d_rmax_i, 16u * sizeof(int32_t)) == hipSuccess &&
                    hipMalloc(&d_vtok, 16u * sizeof(int32_t)) == hipSuccess &&
                    hipMalloc(&d_vpos, 16u * sizeof(uint32_t)) == hipSuccess &&
                    hipMalloc(&d_vrows, sizeof(uint32_t)) == hipSuccess &&
                    hipMalloc(&d_hrows, sizeof(uint32_t)) == hipSuccess &&
                    hipMalloc(&d_bflag, sizeof(uint32_t)) == hipSuccess &&
                    hipMalloc(&d_lstep, sizeof(uint32_t)) == hipSuccess &&
                    hipMalloc(&d_pfa, sizeof(uint32_t)) == hipSuccess &&
                    hipMalloc(&d_acc, sizeof(mcu::McuMtpAcceptArgs)) == hipSuccess;
                ctx.check(alloc_ok, "coupled draft GPU allocations succeed");

                bool fsm_stopped = true;
                if (alloc_ok) {
                    std::memset(h_sig, 0, 8u * sizeof(uint32_t));
                    (void)hipMemset(d_rctx, 0, sizeof(mcu::GpuMcuFsmRunContext));
                    (void)hipMemset(d_bits, 0, kWords * sizeof(uint32_t));
                    const std::array<int32_t, kBlks> h_blks{0, 1, 2, 3};
                    (void)hipMemcpy(d_blks, h_blks.data(), kBlks * sizeof(int32_t), hipMemcpyHostToDevice);
                    const uint32_t uc_h = kBlks;
                    (void)hipMemcpy(d_uc, &uc_h, sizeof(uc_h), hipMemcpyHostToDevice);
                    std::array<uint32_t, 16> h_vpos{};
                    for (uint32_t i = 0u; i < 16u; ++i) h_vpos[i] = 10u + i;
                    (void)hipMemcpy(d_vpos, h_vpos.data(), 16u * sizeof(uint32_t), hipMemcpyHostToDevice);

                    std::array<mcu::McuPlanNode, kNodes> h_plan{};
                    h_plan[0].flags = mcu::kMcuNodeInWgpMtpDraftStep;
                    h_plan[0].next = 1u;
                    h_plan[1].flags = mcu::kMcuNodeEnd;
                    h_plan[1].next = mcu::kMcuNoNext;
                    std::array<mcu::McuKernargSourceDesc, kNodes> h_srcs{};
                    h_srcs[0] = {reinterpret_cast<uint64_t>(d_ptrs), sizeof(mcu::McuPtrArg),
                                 mcu::kMcuKernargSourcePrepared};
                    std::array<mcu::McuRuntimeNodeBinding, kBindings> h_bind{};
                    for (auto& b : h_bind) {
                        b.enabled = 1u;
                        b.variant_override = 0xFFFFFFFFu;
                        b.workgroup_count_x = 1u;
                        b.workgroup_count_y = 1u;
                        b.workgroup_count_z = 1u;
                    }
                    mcu::McuPtrArg h_ptr{reinterpret_cast<uint64_t>(d_step)};
                    mcu::McuKernelVariantDesc h_var{};
                    h_var.variant_id = 0u;
                    h_var.workgroup_x = 256u;
                    h_var.workgroup_count_x = 1u;
                    mcu::GpuMcuRetainedPacket h_ret{};
                    (void)hipMemcpy(d_plan, h_plan.data(), sizeof(h_plan), hipMemcpyHostToDevice);
                    (void)hipMemcpy(d_srcs, h_srcs.data(), sizeof(h_srcs), hipMemcpyHostToDevice);
                    (void)hipMemcpy(d_bind, h_bind.data(), sizeof(h_bind), hipMemcpyHostToDevice);
                    (void)hipMemcpy(d_ptrs, &h_ptr, sizeof(h_ptr), hipMemcpyHostToDevice);
                    (void)hipMemcpy(d_vars, &h_var, sizeof(h_var), hipMemcpyHostToDevice);
                    (void)hipMemcpy(d_ret, &h_ret, sizeof(h_ret), hipMemcpyHostToDevice);

                    mcu::GpuMcuFsmConfig cfg{};
                    cfg.queue = queue.device_queue_view();
                    cfg.plan = d_plan;
                    cfg.node_count = kNodes;
                    cfg.plan_id = 0x534D5032u;
                    cfg.variants = d_vars;
                    cfg.variant_count = 1u;
                    cfg.retained = d_ret;
                    cfg.retained_count = 1u;
                    cfg.runtime_node_bindings = d_bind;
                    cfg.runtime_node_binding_count = kBindings;
                    cfg.kernarg_sources = d_srcs;
                    cfg.kernarg_source_count = kNodes;
                    cfg.kernarg_base = reinterpret_cast<uint64_t>(vram_ka);
                    cfg.kernarg_slot_stride = 512u;
                    cfg.kernarg_slot_count = 4u;
                    cfg.completions = comps;
                    cfg.completion_count = 1u;
                    cfg.output_base = reinterpret_cast<uint64_t>(dummy_out);
                    cfg.timestamps_base = reinterpret_cast<uint64_t>(dummy_ts);
                    cfg.lds_budget_bytes = 2048u;
                    cfg.prepared_enabled = 1u;
                    cfg.idle_sleep = 1u;
                    cfg.start_signal = d_sig + 0;
                    cfg.done_signal = d_sig + 1;
                    cfg.result_code = d_sig + 2;
                    cfg.external_active_rows = d_sig + 3;
                    cfg.external_pc_range = d_sig + 4;
                    cfg.device_run_ctx = d_rctx;

                    const bool cfg_ok = fsm.configure(cfg).ok();
                    const bool start_ok = cfg_ok && fsm.start().ok();
                    ctx.check(cfg_ok, "coupled draft FSM configure succeeds");
                    ctx.check(start_ok, "coupled draft FSM start succeeds");
                    if (start_ok) {
                        uint32_t epoch = 0u;
                        auto run_coupled_step_ex = [&](
                            const std::vector<float>& logits,
                            uint32_t step_idx,
                            uint32_t loop_step,
                            uint32_t dyn_k,
                            float margin_th,
                            uint32_t elastic_max,
                            float elastic_th,
                            uint32_t prev_full,
                            uint32_t top_k,
                            float presence_penalty,
                            const std::vector<uint32_t>& presence_bits,
                            const std::vector<int32_t>& init_spec_toks,
                            uint32_t remaining_tokens,
                            uint32_t& out_branch,
                            uint32_t& out_vrows,
                            uint32_t& out_lstep,
                            int32_t& out_tok,
                            std::array<mcu::McuRuntimeNodeBinding, kBindings>& out_binds) -> bool {
                            smp::InWgpSamplingState st{};
                            st.vocab_size = kV;
                            st.max_unique = kBlks;
                            st.stochastic.temperature = 0.6f;
                            st.stochastic.top_p = 0.95f;
                            st.stochastic.min_p = 0.0f;
                            st.stochastic.top_k = top_k;
                            st.stochastic.seed = 2026ull;
                            st.stochastic.sample_index = 10ull;
                            st.presence.presence_penalty = presence_penalty;
                            st.presence.repetition_penalty = 1.0f;
                            st.presence_bitset = presence_bits.empty() ? nullptr : d_bits;
                            st.presence_bitset_words = presence_bits.empty() ? 0u : kWords;

                            mcu::McuMtpAcceptArgs acc{};
                            acc.cur_target_pos = 10u;
                            acc.max_target_pos = 100u;
                            acc.max_draft_pos = 100u;
                            acc.remaining_tokens = remaining_tokens;
                            acc.drafts = 2u;

                            mcu::McuMtpDraftStepArgs sa{};
                            sa.refine_max_val = d_rmax_v;
                            sa.refine_max_id = d_rmax_i;
                            sa.unique_count = d_uc;
                            sa.verify_tokens_dev = d_vtok;
                            sa.verify_positions_dev = d_vpos;
                            sa.verify_rows_ptr = d_vrows;
                            sa.head_rows_ptr = d_hrows;
                            sa.branch_flag_ptr = d_bflag;
                            sa.accept_args = d_acc;
                            sa.step_idx = step_idx;
                            sa.max_unique = kBlks;
                            sa.verify_pc = 3u;
                            sa.verify_var_small = 0u;
                            sa.verify_var_m5 = 22u;
                            sa.verify_var_m16 = 19u;
                            sa.verify_rot_pc = 4u;
                            sa.verify_fwd_pc = 5u;
                            sa.verify_pick_pc = 6u;
                            sa.verify_refine_pc = 7u;
                            sa.verify_hot = 4u;
                            sa.verify_max_unique = 32u;
                            sa.max_drafts = 2u;
                            sa.dyn_k_enabled = dyn_k;
                            sa.margin_thresh = margin_th;
                            sa.sampling_state = d_samp;
                            sa.elastic_max_drafts = elastic_max;
                            sa.elastic_margin_thresh = elastic_th;
                            sa.prev_full_accept_ptr = d_pfa;
                            sa.hs_unique_blocks = d_blks;
                            sa.hs_unique_count = d_uc;
                            sa.loop_step_ptr = d_lstep;
                            sa.draft_cand_logits = d_logits;
                            sa.draft_gumbel_coupling = 1u;

                            const uint32_t zero = 0u;
                            int32_t init_toks[16]{};
                            for (size_t i = 0u; i < init_spec_toks.size() && i < 15u; ++i) {
                                init_toks[1u + i] = init_spec_toks[i];
                            }
                            if (!presence_bits.empty()) {
                                (void)hipMemcpy(d_bits, presence_bits.data(), kWords * sizeof(uint32_t),
                                                hipMemcpyHostToDevice);
                            } else {
                                (void)hipMemset(d_bits, 0, kWords * sizeof(uint32_t));
                            }
                            (void)hipMemcpy(d_bind, h_bind.data(), sizeof(h_bind), hipMemcpyHostToDevice);
                            (void)hipMemcpy(d_logits, logits.data(), kV * sizeof(float), hipMemcpyHostToDevice);
                            (void)hipMemcpy(d_samp, &st, sizeof(st), hipMemcpyHostToDevice);
                            (void)hipMemcpy(d_acc, &acc, sizeof(acc), hipMemcpyHostToDevice);
                            (void)hipMemcpy(d_step, &sa, sizeof(sa), hipMemcpyHostToDevice);
                            (void)hipMemcpy(d_vtok, init_toks, sizeof(init_toks), hipMemcpyHostToDevice);
                            (void)hipMemcpy(d_vrows, &zero, sizeof(zero), hipMemcpyHostToDevice);
                            (void)hipMemcpy(d_hrows, &zero, sizeof(zero), hipMemcpyHostToDevice);
                            (void)hipMemcpy(d_bflag, &zero, sizeof(zero), hipMemcpyHostToDevice);
                            (void)hipMemcpy(d_lstep, &loop_step, sizeof(loop_step), hipMemcpyHostToDevice);
                            (void)hipMemcpy(d_pfa, &prev_full, sizeof(prev_full), hipMemcpyHostToDevice);
                            (void)hipDeviceSynchronize();

                            ++epoch;
                            h_sig[3] = 1u;
                            h_sig[4] = 0u;
                            h_sig[5] = kNodes;
                            h_sig[6] = 0u;
                            std::atomic_ref<uint32_t>(h_sig[0]).store(epoch, std::memory_order_release);
                            const auto t0 = std::chrono::steady_clock::now();
                            while (std::atomic_ref<uint32_t>(h_sig[1]).load(std::memory_order_acquire) < epoch) {
                                if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5)) {
                                    return false;
                                }
                            }
                            if (std::atomic_ref<uint32_t>(h_sig[2]).load(std::memory_order_acquire) != 0u) {
                                return false;
                            }
                            int32_t h_vtok[16]{};
                            (void)hipMemcpy(&out_branch, d_bflag, sizeof(out_branch), hipMemcpyDeviceToHost);
                            (void)hipMemcpy(&out_vrows, d_vrows, sizeof(out_vrows), hipMemcpyDeviceToHost);
                            (void)hipMemcpy(&out_lstep, d_lstep, sizeof(out_lstep), hipMemcpyDeviceToHost);
                            (void)hipMemcpy(h_vtok, d_vtok, sizeof(h_vtok), hipMemcpyDeviceToHost);
                            (void)hipMemcpy(out_binds.data(), d_bind, sizeof(out_binds), hipMemcpyDeviceToHost);
                            out_tok = h_vtok[(step_idx == 0u) ? 1u : (loop_step + 1u)];
                            return true;
                        };
                        auto run_coupled_step = [&](
                            const std::vector<float>& logits,
                            uint32_t step_idx,
                            uint32_t loop_step,
                            uint32_t dyn_k,
                            float margin_th,
                            uint32_t elastic_max,
                            float elastic_th,
                            uint32_t prev_full,
                            uint32_t& out_branch,
                            uint32_t& out_vrows,
                            uint32_t& out_lstep,
                            int32_t& out_tok) -> bool {
                            std::array<mcu::McuRuntimeNodeBinding, kBindings> tmp_binds{};
                            return run_coupled_step_ex(
                                logits, step_idx, loop_step, dyn_k, margin_th, elastic_max, elastic_th,
                                prev_full, 20u, 0.0f, {}, {}, 32u,
                                out_branch, out_vrows, out_lstep, out_tok, tmp_binds);
                        };

                        std::vector<float> flat_logits(kV, 0.0f);
                        std::vector<float> peak_logits(kV, -10.0f);
                        peak_logits[42] = 15.0f;

                        uint32_t br = 0u, vr = 0u, ls = 0u;
                        int32_t tok = -1;
                        std::array<mcu::McuRuntimeNodeBinding, kBindings> out_binds{};
                        const bool ok_low_dyn = run_coupled_step(
                            flat_logits, 0u, 1u, 1u, 5.0f, 2u, 4.0f, 0u, br, vr, ls, tok);
                        ctx.check(ok_low_dyn && br == 1u && vr == 2u && tok >= 0,
                                  "Coupled draft DynK triggers K=1 early verify on low Gumbel margin");

                        const bool ok_high_dyn = run_coupled_step(
                            peak_logits, 0u, 1u, 1u, 5.0f, 2u, 4.0f, 0u, br, vr, ls, tok);
                        ctx.check(ok_high_dyn && br == 0u && ls == 1u && tok == 42,
                                  "Coupled draft DynK continues to draft1 on high Gumbel margin");

                        const bool ok_high_el = run_coupled_step(
                            peak_logits, 1u, 1u, 1u, 1.0f, 4u, 4.0f, 1u, br, vr, ls, tok);
                        ctx.check(ok_high_el && br == 1u && ls == 2u && tok == 42,
                                  "Coupled draft Elastic K extends past K=2 on high Gumbel margin");

                        const bool ok_low_el = run_coupled_step(
                            flat_logits, 1u, 1u, 1u, 1.0f, 4u, 4.0f, 1u, br, vr, ls, tok);
                        ctx.check(ok_low_el && br == 0u && vr == 3u && tok >= 0,
                                  "Coupled draft Elastic K stops at K=2 verify on low Gumbel margin");

                        const bool ok_nopfa_el = run_coupled_step(
                            peak_logits, 1u, 1u, 1u, 1.0f, 4u, 4.0f, 0u, br, vr, ls, tok);
                        ctx.check(ok_nopfa_el && br == 0u && vr == 3u && tok == 42,
                                  "Coupled draft Elastic K respects prev_full_accept==0 gate");

                        std::vector<float> pp_logits(kV, -10.0f);
                        pp_logits[42] = 15.0f;
                        pp_logits[43] = 14.5f;
                        std::vector<uint32_t> pp_bits(kWords, 0u);
                        smp::presence_bitset_set(pp_bits.data(), kWords, kV, 44);
                        const std::vector<int32_t> spec_prev{42};
                        float cpu_pp_m = 0.0f;
                        const int32_t cpu_pp_tok = smp::in_wgp_sample_screened_topk_gumbel_cpu(
                            pp_logits.data(), kV, h_blks.data(), kBlks,
                            0.6f, 0.95f, 0.0f, 20u, 2026ull, 11ull,
                            1.5f, pp_bits.data(), kWords, spec_prev.data(), 1u, &cpu_pp_m);
                        const bool ok_pp = run_coupled_step_ex(
                            pp_logits, 1u, 1u, 1u, 1.0f, 4u, 100.0f, 1u,
                            20u, 1.5f, pp_bits, spec_prev, 32u,
                            br, vr, ls, tok, out_binds);
                        ctx.check(ok_pp && tok == cpu_pp_tok && tok == 43 && br == 0u && vr == 3u,
                                  "Coupled draft FSM applies presence_penalty to spec_tokens and matches CPU");

                        const bool ok_k1_dyn = run_coupled_step_ex(
                            flat_logits, 0u, 1u, 1u, 100.0f, 4u, 100.0f, 1u,
                            1u, 0.0f, {}, {}, 32u,
                            br, vr, ls, tok, out_binds);
                        ctx.check(ok_k1_dyn && br == 0u && ls == 1u && tok == 0,
                                  "Coupled draft top_k=1 produces infinite margin and bypasses DynK cutoff");

                        const bool ok_k1_el = run_coupled_step_ex(
                            flat_logits, 1u, 1u, 1u, 100.0f, 4u, 100.0f, 1u,
                            1u, 0.0f, {}, {}, 32u,
                            br, vr, ls, tok, out_binds);
                        ctx.check(ok_k1_el && br == 1u && ls == 2u && tok == 0,
                                  "Coupled draft top_k=1 extends Elastic K past K=2");

                        std::vector<float> nan_logits = peak_logits;
                        nan_logits[100] = std::numeric_limits<float>::quiet_NaN();
                        const bool ok_nan = run_coupled_step_ex(
                            nan_logits, 1u, 1u, 1u, 1.0f, 4u, 4.0f, 1u,
                            20u, 0.0f, {}, {}, 32u,
                            br, vr, ls, tok, out_binds);
                        ctx.check(ok_nan && br == 0u && vr == 3u,
                                  "Coupled draft NaN logit fails closed to zero margin without Elastic extension");

                        const bool ok_room = run_coupled_step_ex(
                            peak_logits, 1u, 1u, 1u, 1.0f, 4u, 4.0f, 1u,
                            20u, 0.0f, {}, {}, 3u,
                            br, vr, ls, tok, out_binds);
                        ctx.check(ok_room && br == 0u && vr == 3u && tok == 42,
                                  "Coupled draft Elastic K clamps to remaining_tokens boundary");

                        const bool ok_m5 = run_coupled_step_ex(
                            peak_logits, 1u, 3u, 1u, 1.0f, 4u, 4.0f, 1u,
                            20u, 0.0f, {}, {}, 32u,
                            br, vr, ls, tok, out_binds);
                        ctx.check(ok_m5 && br == 0u && vr == 5u && tok == 42 &&
                                      out_binds[3].variant_id == 22u &&
                                      out_binds[4].variant_id == 17u &&
                                      out_binds[4].workgroup_count_x == 5u &&
                                      out_binds[5].variant_id == 18u &&
                                      out_binds[6].workgroup_count_x == 5u,
                                  "Coupled draft Elastic K=4 switches Verify to M5 and HeadScreen to M16");

                        const bool ok_m16 = run_coupled_step_ex(
                            peak_logits, 1u, 4u, 1u, 1.0f, 5u, 4.0f, 1u,
                            20u, 0.0f, {}, {}, 32u,
                            br, vr, ls, tok, out_binds);
                        ctx.check(ok_m16 && br == 0u && vr == 6u && tok == 42 &&
                                      out_binds[3].variant_id == 19u &&
                                      out_binds[4].variant_id == 17u &&
                                      out_binds[4].workgroup_count_x == 6u &&
                                      out_binds[5].variant_id == 18u &&
                                      out_binds[6].workgroup_count_x == 6u,
                                  "Coupled draft Elastic K=5 switches Verify and HeadScreen bindings to M16");
                    }

                    fsm_stopped = fsm.shutdown(&queue).ok();
                    ctx.check(fsm_stopped, "coupled draft FSM shutdown succeeds");
                    if (fsm_stopped) {
                        ctx.check(queue.shutdown().ok(), "coupled draft queue shutdown succeeds");
                    }
                } else {
                    (void)queue.shutdown();
                }

                if (fsm_stopped) {
                    if (vram_ka) (void)hipFree(vram_ka);
                    if (dummy_out) (void)hipFree(dummy_out);
                    if (dummy_ts) (void)hipFree(dummy_ts);
                    if (comps) (void)hipFree(comps);
                    if (d_plan) (void)hipFree(d_plan);
                    if (d_vars) (void)hipFree(d_vars);
                    if (d_ret) (void)hipFree(d_ret);
                    if (d_srcs) (void)hipFree(d_srcs);
                    if (d_bind) (void)hipFree(d_bind);
                    if (d_ptrs) (void)hipFree(d_ptrs);
                    if (d_rctx) (void)hipFree(d_rctx);
                    if (h_sig) (void)hipHostFree(h_sig);
                    if (d_step) (void)hipFree(d_step);
                    if (d_samp) (void)hipFree(d_samp);
                    if (d_logits) (void)hipFree(d_logits);
                    if (d_blks) (void)hipFree(d_blks);
                    if (d_bits) (void)hipFree(d_bits);
                    if (d_uc) (void)hipFree(d_uc);
                    if (d_rmax_v) (void)hipFree(d_rmax_v);
                    if (d_rmax_i) (void)hipFree(d_rmax_i);
                    if (d_vtok) (void)hipFree(d_vtok);
                    if (d_vpos) (void)hipFree(d_vpos);
                    if (d_vrows) (void)hipFree(d_vrows);
                    if (d_hrows) (void)hipFree(d_hrows);
                    if (d_bflag) (void)hipFree(d_bflag);
                    if (d_lstep) (void)hipFree(d_lstep);
                    if (d_pfa) (void)hipFree(d_pfa);
                    if (d_acc) (void)hipFree(d_acc);
                }
            }
            (void)part.value().shutdown();
        }
    }

    return ctx.finish("test_gpu_mcu_in_wgp_sampling_gpu");
}
