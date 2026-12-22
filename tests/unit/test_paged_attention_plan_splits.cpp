#include <shelf/inference/execution/paged_attention_dispatch.h>
#include <shelf/inference/execution/execution_context.h>
#include <shelf/inference/execution/physical_launch.h>
#include <shelf/inference/execution/qsa_dispatch.h>
#include <shelf/kernels/optimized/attention/paged_attention.h>
#include <shelf/kernels/optimized/attention/paged_verify.h>
#include <shelf/kernels/arch/qsa/qsa_sparse.h>
#include <shelf/runtime/execution/qsa_mask_policy.h>

#include <cstdio>
#include <initializer_list>
#include <cstdint>
#include <tuple>

namespace {

int failed = 0;

void check(bool cond, const char* name) {
    if (!cond) {
        std::printf("FAIL: %s\n", name);
        ++failed;
    }
}

using shelf::execution::HostExecutionContext;
using shelf::execution::PagedAttentionPlan;
using shelf::execution::PagedAttentionResolvedArgs;
using shelf::kernel::KVCacheDType;
using shelf::runtime::ValueDType;

// The pointer members only feed the workspace-size comparison; they are never read here.
alignas(64) uint8_t kPartials[64] = {};
alignas(64) uint8_t kBlockMask[64] = {};
uint32_t kTreeAnc[2] = {0u, 1u};

PagedAttentionPlan plan_for(uint32_t q_heads, uint32_t kv_heads, uint32_t visible,
                            uint32_t partial_bytes, bool tree,
                            KVCacheDType kv_dtype = KVCacheDType::BF16) {
    PagedAttentionResolvedArgs a;
    a.kv_dtype = kv_dtype;
    a.output_dtype = ValueDType::F32;
    a.common.rows = 1u;
    a.common.q_heads = q_heads;
    a.common.kv_heads = kv_heads;
    a.common.head_dim = 256u;
    a.common.page_tokens = 16u;
    a.common.tree_anc_offsets = tree ? kTreeAnc : nullptr;

    HostExecutionContext ctx;
    ctx.spec.max_visible_tokens = visible;
    ctx.decode_attn_partials = partial_bytes == 0u ? nullptr : kPartials;
    ctx.decode_attn_partial_bytes = partial_bytes;
    return shelf::execution::plan_paged_attention(a, ctx, false);
}

constexpr uint32_t kPlentyBytes = 1u << 20;

PagedAttentionPlan masked_plan(bool prefill_intent, uint32_t rows = 1u,
                               KVCacheDType dtype = KVCacheDType::BF16) {
    PagedAttentionResolvedArgs a;
    a.kv_dtype = dtype;
    a.output_dtype = ValueDType::F32;
    a.common.rows = rows;
    a.common.q_heads = dtype == KVCacheDType::ROTG4 ? 24u : 16u;
    a.common.kv_heads = 4u;
    a.common.head_dim = 256u;
    a.common.page_tokens = 16u;
    a.common.block_mask = kBlockMask;
    a.common.mask_stride = 8u;
    a.common.mask_blocks = 64u;
    a.common.mask_block_shift = 2u;
    HostExecutionContext ctx;
    ctx.spec.max_visible_tokens = 4096u;
    ctx.decode_attn_partials = kPartials;
    ctx.decode_attn_partial_bytes = kPlentyBytes;
    return shelf::execution::plan_paged_attention(a, ctx, prefill_intent);
}

}

int main() {
    check(shelf::kernel::qsa_sparse_union8_scratch_bytes(9u, 2u) == 21248u &&
          shelf::kernel::qsa_sparse_union8_q_rot_bytes(4096u, 16u) == 33558528u &&
          shelf::kernel::qsa_sparse_union8_q_rot_bytes(UINT32_MAX, UINT32_MAX) == UINT64_MAX,
          "union workspace includes the partial tile, aligned flags and overflow guard");
    for (auto dtype : {KVCacheDType::BF16, KVCacheDType::FP8_E4M3, KVCacheDType::ROTG4}) {
        PagedAttentionResolvedArgs args{};
        args.kv_dtype = dtype;
        args.output_dtype = ValueDType::F32;
        auto& c = args.common;
        c.output_dtype = shelf::kernel::PagedAttentionOutputDType::F32;
        c.rows = 16; c.q_heads = 24; c.kv_heads = 4; c.head_dim = 256; c.page_tokens = 16;
        HostExecutionContext ctx{};
        ctx.num_requests = 1;
        ctx.num_verify_requests = 1;
        ctx.spec.max_visible_tokens = 2048;
        ctx.decode_attn_partials = kPartials;
        ctx.decode_attn_partial_bytes = shelf::kernel::paged_verify_workspace_bytes(
            c.rows, c.q_heads, shelf::kernel::kPagedVerifySplits, dtype);
        auto plan = [&] { return shelf::execution::plan_paged_attention(args, ctx, false); };
        const auto tiled = plan();
        for (auto blocks : {4096u, 16384u, 65536u}) {
            auto masked = tiled;
            masked.prefill_kv_blocks = blocks;
            masked.mask_all_visible = false;
            auto visible = masked;
            visible.mask_all_visible = true;
            auto short_plan = masked;
            short_plan.prefill_kv_blocks = 0u;
            check(shelf::execution::make_paged_attention_plan_key(masked) !=
                  shelf::execution::make_paged_attention_plan_key(visible) &&
                  shelf::execution::make_paged_attention_plan_key(masked) !=
                  shelf::execution::make_paged_attention_plan_key(short_plan),
                  "長文のブロック数と全可視マスクを区別する");
        }
        check(tiled.verify_tile && tiled.splits == shelf::kernel::kPagedVerifySplits,
              "単一要求の長文 verify");
        --ctx.decode_attn_partial_bytes;
        check(!plan().verify_tile, "一時領域の容量境界");
        ++ctx.decode_attn_partial_bytes;
        ctx.num_requests = 2;
        check(!plan().verify_tile, "複数要求のページ表を分離する");
        ctx.num_requests = 1;
        ctx.spec.max_visible_tokens = 2047;
        check(!plan().verify_tile && shelf::execution::make_paged_attention_plan_key(plan()) !=
              shelf::execution::make_paged_attention_plan_key(tiled), "長文境界の Graph 再選択");
        ctx.spec.max_visible_tokens = 2048;
        c.tree_anc_offsets = kTreeAnc;
        check(!plan().verify_tile, "木の可視性を維持する");
        c.tree_anc_offsets = nullptr;
        c.block_mask = kBlockMask;
        check(!plan().verify_tile, "ブロックマスクを維持する");
    }
    {
        PagedAttentionResolvedArgs a;
        a.kv_dtype = KVCacheDType::BF16;
        a.output_dtype = ValueDType::F32;
        a.common.rows = 64u;
        a.common.q_heads = 24u;
        a.common.kv_heads = 4u;
        a.common.head_dim = 256u;
        a.common.page_tokens = 16u;
        HostExecutionContext ctx;
        ctx.spec.max_visible_tokens = 2048u;
        check(shelf::execution::plan_paged_attention(a, ctx, true).use_prefill,
              "head_dim 256 の静的 prefill 指定では短い行バケットも受理する");
    }
    for (auto dtype : {KVCacheDType::BF16, KVCacheDType::FP8_E4M3}) {
        for (uint32_t rows : {1u, 23u, 64u, 127u}) {
            PagedAttentionResolvedArgs a;
            a.kv_dtype = dtype;
            a.output_dtype = ValueDType::BF16;
            a.common.rows = rows; a.common.q_heads = 16; a.common.kv_heads = 1;
            a.common.head_dim = 128; a.common.page_tokens = 16;
            HostExecutionContext ctx;
            ctx.spec.max_visible_tokens = 2048;
            ctx.decode_attn_partials = kPartials;
            ctx.decode_attn_partial_bytes = kPlentyBytes;
            auto plan = shelf::execution::plan_paged_attention(a, ctx, true);
            check(plan.optimized && !plan.use_prefill,
                  "head_dim 128 uses decode kernel below prefill min rows");
        }
        {
            PagedAttentionResolvedArgs a;
            a.kv_dtype = dtype;
            a.output_dtype = ValueDType::F32;
            a.common.rows = 1u; a.common.q_heads = 32u; a.common.kv_heads = 2u;
            a.common.head_dim = 128u; a.common.page_tokens = 16u;
            HostExecutionContext ctx;
            ctx.spec.max_visible_tokens = 131072u;
            ctx.decode_attn_partials = kPartials;
            ctx.decode_attn_partial_bytes = shelf::execution::kDecodeAttnPartialBytes;
            auto global_plan = shelf::execution::plan_paged_attention(a, ctx, false);
            check(global_plan.optimized && !global_plan.use_prefill && global_plan.splits == 128u,
                  "head_dim 128 q_per_kv 16 global 128K selects 128-way split-K");
            a.common.sliding_window = 2048u;
            auto swa_plan = shelf::execution::plan_paged_attention(a, ctx, false);
            check(swa_plan.optimized && !swa_plan.use_prefill && swa_plan.splits == 32u &&
                  swa_plan.splits < global_plan.splits,
                  "head_dim 128 q_per_kv 16 SWA caps visible tokens for split planning");
            check(shelf::execution::make_paged_attention_plan_key(global_plan) !=
                  shelf::execution::make_paged_attention_plan_key(swa_plan),
                  "128-way split key stays distinct from 32-way SWA key");
        }
        for (KVCacheDType vdt : {dtype, KVCacheDType::ROTG4}) {
            PagedAttentionResolvedArgs a;
            a.kv_dtype = vdt;
            a.output_dtype = ValueDType::F32;
            a.common.output_dtype = shelf::kernel::PagedAttentionOutputDType::F32;
            a.common.rows = 16u; a.common.q_heads = 32u; a.common.kv_heads = 2u;
            a.common.head_dim = 128u; a.common.page_tokens = 16u;
            HostExecutionContext ctx;
            ctx.num_requests = 1u;
            ctx.num_verify_requests = 1u;
            ctx.spec.max_visible_tokens = 131072u;
            ctx.decode_attn_partials = kPartials;
            ctx.decode_attn_partial_bytes = shelf::execution::kDecodeAttnPartialBytes;
            auto v_global = shelf::execution::plan_paged_attention(a, ctx, false);
            check(v_global.optimized && v_global.verify_tile && v_global.splits == 64u,
                  "head_dim 128 q=32 kv=2 global 128K verify rows=16 uses 64-split tiled verify");
            a.common.rows = 8u;
            auto v_global_r8 = shelf::execution::plan_paged_attention(a, ctx, false);
            check(v_global_r8.optimized && v_global_r8.verify_tile && v_global_r8.splits == 128u,
                  "head_dim 128 q=32 kv=2 global 128K verify rows=8 uses 128-split tiled verify");
            a.common.rows = 16u;
            a.common.sliding_window = 2048u;
            auto v_swa = shelf::execution::plan_paged_attention(a, ctx, false);
            check(v_swa.optimized && v_swa.verify_tile && v_swa.splits == 16u,
                  "head_dim 128 q=32 kv=2 SWA 2048 verify uses 16-split tiled verify");
            a.common.sliding_window = 0u;
            ctx.spec.max_visible_tokens = 256u;
            auto v_short = shelf::execution::plan_paged_attention(a, ctx, false);
            check(v_short.optimized && v_short.verify_tile && v_short.splits == 8u,
                  "head_dim 128 q=32 kv=2 short ctx=256 verify uses 8-split tiled verify");
        }
        for (const auto [qh, kvh, max_vis] : {
                 std::tuple{16u, 1u, 2048u},
                 std::tuple{16u, 4u, 262144u},
                 std::tuple{24u, 4u, 2048u},
                 std::tuple{32u, 4u, 2048u},
                 std::tuple{32u, 8u, 262144u}}) {
            for (uint32_t rows : {128u, 255u, 256u, 2048u}) {
                PagedAttentionResolvedArgs a;
                a.kv_dtype = dtype;
                a.output_dtype = ValueDType::BF16;
                a.common.rows = rows; a.common.q_heads = qh; a.common.kv_heads = kvh;
                a.common.head_dim = 128; a.common.page_tokens = 16;
                HostExecutionContext ctx;
                ctx.spec.max_visible_tokens = max_vis;
                ctx.decode_attn_partials = kPartials;
                ctx.decode_attn_partial_bytes = kPlentyBytes;
                auto plan = shelf::execution::plan_paged_attention(a, ctx, true);
                check(plan.optimized && plan.use_prefill && plan.splits == 1,
                      "head_dim 128 selects tiled prefill at or above min rows");
                a.common.tree_anc_offsets = kTreeAnc;
                check(!shelf::execution::plan_paged_attention(a, ctx, true).use_prefill,
                      "head_dim 128 tree visibility falls back to decode");
                a.common.tree_anc_offsets = nullptr;
                a.common.block_mask = kBlockMask;
                auto masked = shelf::execution::plan_paged_attention(a, ctx, true);
                check(masked.use_prefill == (rows >= 256u),
                      "head_dim 128 masked prefill follows masked min rows");
            }
        }
    }
    {
        PagedAttentionResolvedArgs a;
        a.kv_dtype = KVCacheDType::BF16;
        a.output_dtype = ValueDType::BF16;
        a.common.rows = 1u;
        a.common.q_heads = 16u;
        a.common.kv_heads = 1u;
        a.common.head_dim = 128u;
        a.common.page_tokens = 16u;
        a.common.block_mask = kBlockMask;
        a.qsa_top_k = 512u;
        HostExecutionContext ctx;
        ctx.spec.max_visible_tokens = 1024u;
        check(shelf::execution::plan_paged_attention(a, ctx, false).mask_all_visible,
              "visible blocks within the QSA budget drop the dense mask");
        ctx.spec.max_visible_tokens = 4096u;
        check(!shelf::execution::plan_paged_attention(a, ctx, false).mask_all_visible,
              "over-budget visible blocks keep the dense mask");
        a.common.block_mask = nullptr;
        ctx.spec.max_visible_tokens = 1024u;
        check(!shelf::execution::plan_paged_attention(a, ctx, false).mask_all_visible,
              "a batch without a mask has nothing to drop");
    }
    check(plan_for(16, 2, 4096, kPlentyBytes, false).optimized,
          "q_per_kv 8 is still the optimized path");
    check(plan_for(16, 2, 4096, kPlentyBytes, false, KVCacheDType::FP8_E4M3).splits == 16u,
          "fp8 q_per_kv 8 takes splits");
    check(plan_for(16, 2, 4096, kPlentyBytes, false, KVCacheDType::FP8_E4M3).optimized,
          "fp8 q_per_kv 8 is the optimized path");
    check(plan_for(16, 2, 4096, 0u, false, KVCacheDType::FP8_E4M3).splits == 1u,
          "fp8 q_per_kv 8 without a partial workspace stays non-split");

    check(plan_for(16, 4, 1024, kPlentyBytes, false).splits == 1u,
          "short visible stays non-split");
    check(plan_for(16, 4, 4096, 0u, false).splits == 1u,
          "no partial workspace stays non-split");
    check(plan_for(16, 4, 4096, 1024u, false).splits == 1u,
          "partial workspace too small stays non-split");
    check(plan_for(16, 4, 4096, kPlentyBytes, true).splits == 1u,
          "tree rows stay non-split");
    check(masked_plan(false).splits == 1u,
          "a block mask disables the split decode kernel");
    check(!masked_plan(false).use_prefill && !masked_plan(true).use_prefill,
          "a block mask keeps the decode kernel below the prefill row threshold");
    check(masked_plan(true, 256u).use_prefill,
          "bf16 block mask uses the tiled prefill at 256 rows");
    check(masked_plan(true, 256u, KVCacheDType::FP8_E4M3).use_prefill,
          "fp8 block mask uses the tiled prefill at 256 rows");
    check(masked_plan(true, 256u, KVCacheDType::ROTG4).use_prefill,
          "rotg4 block mask uses the tiled prefill at 256 rows");

    check(::shelf::kernel::paged_attention_bf16_split_supports(4u) &&
              ::shelf::kernel::paged_attention_bf16_split_supports(6u) &&
              ::shelf::kernel::paged_attention_bf16_split_supports(8u) &&
              !::shelf::kernel::paged_attention_bf16_split_supports(1u),
          "bf16 split capability is the single source and covers 4 / 6 / 8");
    check(::shelf::kernel::paged_attention_fp8_split_supports(4u) &&
              ::shelf::kernel::paged_attention_fp8_split_supports(6u) &&
              ::shelf::kernel::paged_attention_fp8_split_supports(8u) &&
              !::shelf::kernel::paged_attention_fp8_split_supports(1u),
          "fp8 split capability is the single source and covers 4 / 6 / 8");

    {
        PagedAttentionResolvedArgs a;
        a.kv_dtype = KVCacheDType::ROTG4;
        a.output_dtype = ValueDType::F32;
        a.common.rows = 256u;
        a.common.q_heads = 16u;
        a.common.kv_heads = 2u;
        a.common.head_dim = 256u;
        a.common.page_tokens = 16u;
        a.common.block_mask = kBlockMask;
        a.common.mask_block_shift = 2u;
        a.qsa_top_k = 512u;
        HostExecutionContext ctx{};
        ctx.decode_attn_partials = kPartials;
        ctx.decode_attn_partial_bytes = kPlentyBytes;
        ctx.spec.max_visible_tokens = 4095u;
        const auto below = shelf::execution::plan_paged_attention(a, ctx, true);
        check(below.use_prefill && !below.qsa_sparse,
              "qsa sparse prefill stays disabled below 4096 visible tokens");
        ctx.spec.max_visible_tokens = 4096u;
        const auto at_chunk = shelf::execution::plan_paged_attention(a, ctx, true);
        check(at_chunk.use_prefill && !at_chunk.qsa_sparse,
              "a full 4096-token prefill chunk keeps tiled attention");
        ctx.spec.max_visible_tokens = 4097u;
        const auto at_min = shelf::execution::plan_paged_attention(a, ctx, true);
        check(at_min.use_prefill && at_min.qsa_sparse && at_min.splits == 1u,
              "qsa sparse prefill activates at 4097 visible tokens");
    }
    std::printf("\nResults: %d failed\n", failed);
    return failed > 0 ? 1 : 0;
}
