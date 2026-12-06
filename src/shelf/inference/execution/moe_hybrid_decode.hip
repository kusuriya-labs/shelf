#include <shelf/inference/execution/moe_hybrid_decode.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/physical_launch.h>
#include <shelf/inference/execution/program_executor.h>
#include <shelf/kernels/fused/moe/hybrid_decode.h>
#include <cstdlib>
#include <cstring>

namespace shelf::execution {

bool moe_hybrid_decode_enabled(const runtime::Program& p, const HostExecutionContext& ctx, bool rank_local_conv) {
    static const bool enabled = [] {
        const char* value = std::getenv("SHELF_QWEN35MOE_FAST_DECODE");
        return (!value || std::strcmp(value, "0") != 0) &&
            !std::getenv("SHELF_OP_DUMP") && !std::getenv("SHELF_OP_SYNC") &&
            !std::getenv("SHELF_LINEAR_INPUT_DUMP");
    }();
    return enabled && p.execution_class == runtime::ExecutionClass::DECODE &&
        ctx.role == runtime::ExecutionRole::Decode && ctx.actual_rows == 1u &&
        ctx.num_requests == 1u && !ctx.num_prefill_requests && !ctx.num_verify_requests &&
        !ctx.layer_override_count && !ctx.value_trace && (!ctx.tp_active || rank_local_conv) &&
        p.plan_scratch_slot != runtime::kNoWorkspace;
}

namespace {
using namespace runtime;

constexpr OptimizedLaunchResult kMiss{OptimizedLaunchKind::NotApplicable};

bool disjoint(uintptr_t a, size_t as, uintptr_t b, size_t bs) {
    return a + as <= b || b + bs <= a;
}

bool workspace_only(const Program& p, uint32_t slot) {
    const auto* value = p.find_value(ValueId{slot});
    return value && value->storage == ValueStorage::WORKSPACE;
}

Result<OptimizedLaunchResult> finish(hipError_t err, uint32_t dispatches = 2u) {
    if (err != hipSuccess)
        return Status::hip_error("hybrid MoE decode fusion", hipGetErrorString(err), __FILE__, __LINE__);
    record_physical_launch(1u);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, dispatches};
}

Result<OptimizedLaunchResult> try_attn_prep(
    const Program& p, size_t i, size_t end, HostExecutionContext& ctx, hipStream_t stream) {
    if (i + 6u >= end || i == 0u || p.dispatches[i - 1u].kernel_id != KernelId::LINEAR_EXL3_INT8)
        return kMiss;
    const auto& split = p.dispatches[i];
    const auto& q_norm = p.dispatches[i + 1u];
    const auto& q_rope = p.dispatches[i + 2u];
    const auto& k_norm = p.dispatches[i + 3u];
    const auto& k_rope = p.dispatches[i + 4u];
    const auto& append = p.dispatches[i + 5u];
    const auto& attn = p.dispatches[i + 6u];
    if (split.input_count != 1u || split.output_count != 2u ||
        q_norm.kernel_id != KernelId::RMS_NORM || k_norm.kernel_id != KernelId::RMS_NORM ||
        q_rope.kernel_id != KernelId::ROPE || k_rope.kernel_id != KernelId::ROPE ||
        append.kernel_id != KernelId::KV_APPEND || attn.kernel_id != KernelId::PAGED_ATTENTION ||
        q_norm.input_count != 1u || q_norm.output_count != 1u ||
        k_norm.input_count != 1u || k_norm.output_count != 1u ||
        q_rope.input_count != 1u || q_rope.output_count != 1u ||
        k_rope.input_count != 1u || k_rope.output_count != 1u ||
        append.input_count != 2u || attn.input_count == 0u ||
        q_norm.input_slots[0] != split.output_slots[0] ||
        q_rope.input_slots[0] != q_norm.output_slots[0] ||
        k_rope.input_slots[0] != k_norm.output_slots[0] ||
        append.input_slots[0] != k_rope.output_slots[0] ||
        attn.input_slots[0] != q_rope.output_slots[0])
        return kMiss;
    const uint32_t dead[] = {split.output_slots[0], q_norm.output_slots[0],
                             k_norm.output_slots[0], k_rope.output_slots[0]};
    for (uint32_t slot : dead) if (!workspace_only(p, slot)) return kMiss;
    for (size_t j = i + 6u; j < p.dispatches.size(); ++j)
        for (uint32_t k = 0; k < p.dispatches[j].input_count; ++k)
            for (uint32_t slot : dead)
                if (p.dispatches[j].input_slots[k] == slot) return kMiss;
    PhysicalElementwiseLaunch s{};
    PhysicalRmsNormLaunch q{}, k{};
    PhysicalRopeLaunch qr{}, kr{};
    PhysicalKvAppendLaunch kv{};
    for (auto resolved : {resolve_elementwise_physical(p, split, ctx, s),
                          resolve_rmsnorm_physical(p, q_norm, ctx, q),
                          resolve_rope_physical(p, q_rope, ctx, qr),
                          resolve_rmsnorm_physical(p, k_norm, ctx, k),
                          resolve_rope_physical(p, k_rope, ctx, kr),
                          resolve_kv_append_physical(p, i + 5u, ctx, kv)}) {
        if (!resolved.ok()) return resolved.status();
        if (resolved.value() != PhysicalResolveStatus::Applicable) return kMiss;
    }
    const uint32_t q_features = s.features;
    const uint32_t kv_heads = kv.common.kv_heads;
    const uint32_t kv_features = kv_heads * 256u;
    if (s.profile != ElementwiseProfile::SplitBf16InterleavedHeads ||
        (q_features != 3072u && q_features != 4096u && q_features != 6144u) ||
        s.aux != 256u || s.rows != 1u ||
        q.variant != PhysicalRmsNormVariant::Bf16F32PgOnePlus || q.features != q_features ||
        k.variant != PhysicalRmsNormVariant::Bf16F32PgOnePlus || k.features != kv_features ||
        q.group_size != 256u || k.group_size != 256u || q.workgroup != 64u || k.workgroup != 64u ||
        !q.weight || !k.weight ||
        qr.variant != PhysicalRopeVariant::F32Bf16Pair || kr.variant != qr.variant ||
        qr.features != q_features || kr.features != kv_features || !qr.inv_freq || !kr.inv_freq ||
        kv.variant != PhysicalKvAppendVariant::Bf16 || kv.common.head_dim != 256u ||
        (kv_heads != 1u && kv_heads != 2u) || kv.common.rows != 1u)
        return kMiss;
    const size_t q_in_bytes = size_t(q_features) * 4u;
    const size_t q_out_bytes = size_t(q_features) * 2u;
    const size_t kv_bytes = size_t(kv_features) * 2u;
    const auto v = reinterpret_cast<uintptr_t>(kv.common.v_input);
    if (((s.in0 | s.out1 | k.input | qr.output | v | kv.k_pool | kv.v_pool) & 7u) ||
        !disjoint(s.in0, q_in_bytes, s.out1, q_out_bytes) ||
        !disjoint(s.in0, q_in_bytes, qr.output, q_out_bytes) ||
        !disjoint(s.out1, q_out_bytes, qr.output, q_out_bytes) ||
        !disjoint(k.input, kv_bytes, s.out1, q_out_bytes) ||
        !disjoint(k.input, kv_bytes, qr.output, q_out_bytes) ||
        !disjoint(v, kv_bytes, s.out1, q_out_bytes) ||
        !disjoint(v, kv_bytes, qr.output, q_out_bytes))
        return kMiss;
    kernel::MoeHybridAttnPrep args{
        reinterpret_cast<const bf16_t*>(s.in0), reinterpret_cast<const bf16_t*>(k.input),
        reinterpret_cast<const bf16_t*>(q.weight), reinterpret_cast<const bf16_t*>(k.weight),
        reinterpret_cast<bf16_t*>(qr.output), reinterpret_cast<bf16_t*>(s.out1),
        reinterpret_cast<bf16_t*>(kv.k_pool), reinterpret_cast<bf16_t*>(kv.v_pool),
        reinterpret_cast<const double*>(qr.inv_freq), reinterpret_cast<const double*>(kr.inv_freq),
        reinterpret_cast<const uint32_t*>(qr.positions), reinterpret_cast<const uint32_t*>(kr.positions),
        kv.common, q.eps, k.eps, qr.attention_factor, kr.attention_factor,
        q_features / 256u, kv_heads};
    return finish(kernel::launch_moe_hybrid_attn_prep(args, stream), 6u);
}
}

Result<OptimizedLaunchResult> try_moe_hybrid_decode_fusion(
    const Program& p, size_t i, size_t end, HostExecutionContext& ctx, hipStream_t stream) {
    if (i + 1u >= end) return kMiss;
    const auto& op = p.dispatches[i];
    const auto& next = p.dispatches[i + 1u];
    const bool rank_local = op.kernel_id == KernelId::STATEFUL_CAUSAL_CONV1D ||
                            op.kernel_id == KernelId::SPLIT;
    if (!moe_hybrid_decode_enabled(p, ctx, rank_local)) return kMiss;
    if (op.kernel_id == KernelId::SPLIT) return try_attn_prep(p, i, end, ctx, stream);
    if (op.kernel_id == KernelId::STATEFUL_CAUSAL_CONV1D && next.kernel_id == KernelId::SILU &&
        op.output_count == 1u && next.input_count == 1u && next.input_slots[0] == op.output_slots[0]) {
        const auto dead = op.output_slots[0];
        if (!workspace_only(p, dead)) return kMiss;
        for (size_t j = i + 2u; j < p.dispatches.size(); ++j)
            for (uint32_t k = 0; k < p.dispatches[j].input_count; ++k)
                if (p.dispatches[j].input_slots[k] == dead) return kMiss;
        PhysicalGdnConv1dLaunch conv{};
        PhysicalElementwiseLaunch silu{};
        auto c = resolve_gdn_conv1d_physical(p, op, ctx, conv);
        auto s = resolve_elementwise_physical(p, next, ctx, silu);
        if (!c.ok()) return c.status();
        if (!s.ok()) return s.status();
        if (ctx.tp_peer_armed &&
            (op.output_slots[0] == ctx.tp_peer_value || next.output_slots[0] == ctx.tp_peer_value))
            return kMiss;
        if (c.value() != PhysicalResolveStatus::Applicable ||
            s.value() != PhysicalResolveStatus::Applicable ||
            silu.profile != ElementwiseProfile::SiluF32ToBf16 || silu.rows != 1u ||
            silu.features != conv.args.conv_dim ||
            (conv.args.conv_dim != 5120u && conv.args.conv_dim != 8192u &&
             conv.args.conv_dim != 10240u) ||
            conv.args.num_requests != 1u || conv.args.max_request_rows != 1u ||
            conv.args.row_parent || conv.args.conv_history_store ||
            !disjoint(reinterpret_cast<uintptr_t>(conv.args.input),
                      size_t(conv.args.conv_dim) * 2u, silu.out0,
                      size_t(conv.args.conv_dim) * 2u))
            return kMiss;
        return finish(kernel::launch_moe_hybrid_conv_silu(
            conv.args, reinterpret_cast<bf16_t*>(silu.out0), stream));
    }
    if (op.kernel_id == KernelId::RESIDUAL_ADD && next.kernel_id == KernelId::RMS_NORM &&
        i + 3u < end && p.dispatches[i + 2u].kernel_id == KernelId::LINEAR_BF16 &&
        p.dispatches[i + 3u].kernel_id == KernelId::MOE_ROUTER &&
        op.output_count == 1u && next.input_count == 1u && next.input_slots[0] == op.output_slots[0]) {
        PhysicalElementwiseLaunch add{};
        PhysicalRmsNormLaunch norm{};
        auto a = resolve_elementwise_physical(p, op, ctx, add);
        auto n = resolve_rmsnorm_physical(p, next, ctx, norm);
        if (!a.ok()) return a.status();
        if (!n.ok()) return n.status();
        const uint32_t feats = add.features;
        const size_t feat_bytes = size_t(feats) * 2u;
        if (a.value() != PhysicalResolveStatus::Applicable || n.value() != PhysicalResolveStatus::Applicable ||
            add.profile != ElementwiseProfile::ResidualBf16 || add.rows != 1u ||
            (feats != 2048u && feats != 2560u) ||
            norm.variant != PhysicalRmsNormVariant::Bf16PfOnePlus || norm.features != feats ||
            norm.group_size != feats || norm.workgroup != 256u || norm.rows != 1u ||
            !norm.weight || norm.input != add.out0 || !disjoint(add.out0, feat_bytes, norm.output, feat_bytes))
            return kMiss;
        return finish(kernel::launch_moe_hybrid_residual_norm(
            reinterpret_cast<const bf16_t*>(add.in0), reinterpret_cast<const bf16_t*>(add.in1),
            reinterpret_cast<bf16_t*>(add.out0), reinterpret_cast<const bf16_t*>(norm.weight),
            reinterpret_cast<bf16_t*>(norm.output), norm.eps, stream, feats));
    }
    return kMiss;
}

}
