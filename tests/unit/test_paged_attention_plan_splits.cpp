#include <shelf/inference/execution/paged_attention_dispatch.h>
#include <shelf/inference/execution/program_executor.h>
#include <shelf/inference/execution/physical_launch.h>
#include <shelf/inference/execution/qsa_dispatch.h>
#include <shelf/kernels/optimized/attention/paged_attention.h>
#include <shelf/kernels/optimized/attention/paged_verify.h>
#include <shelf/kernels/optimized/attention/qsa_sparse.h>
#include <shelf/runtime/program/qsa_mask_policy.h>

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

void test_previous_verify_descriptors() {
    namespace rt = shelf::runtime;
    rt::Program program;
    auto& attention = program.dispatches.emplace_back();
    attention.kernel_id = rt::KernelId::PAGED_ATTENTION;
    attention.descriptor_slot = 1u;
    attention.group_size = 256u;
    attention.input_count = attention.output_count = 1u;
    attention.output_slots[0] = 1u;
    program.states.emplace_back();
    constexpr uint32_t width = 16u * 256u;
    program.values = {
        {rt::ValueId{0}, rt::ValueStorage::WORKSPACE, ValueDType::BF16,
         rt::ValueRowDomain::TOKEN_ROWS, 0u, width, width},
        {rt::ValueId{1}, rt::ValueStorage::WORKSPACE, ValueDType::F32,
         rt::ValueRowDomain::TOKEN_ROWS, 0u, width, width},
    };
    rt::DeviceRequestDescriptor previous[3]{};
    for (uint32_t i = 0; i < 3u; ++i) {
        previous[i].execution_class = rt::ExecutionClass::SPEC_VERIFY;
        previous[i].row_begin = 8u * i;
        previous[i].row_count = 8u;
    }
    rt::DeviceBatchContext device{};
    device.requests = previous;
    device.num_requests = 3u;
    rt::DeviceRequestDescriptor current{};
    current.execution_class = rt::ExecutionClass::DECODE;
    current.row_count = 1u;
    HostExecutionContext ctx{};
    ctx.batch_context = &device;
    ctx.staged_requests = &current;
    ctx.staged_request_count = ctx.num_requests = ctx.num_decode_requests = ctx.actual_rows = 1u;
    ctx.spec.max_visible_tokens = 16u;
    static uint8_t workspace[24u * width * sizeof(float)]{};
    shelf::bf16_t kv{};
    uint32_t positions[24]{};
    ctx.workspace = workspace;
    ctx.row_positions = ctx.row_sequence_slots = positions;
    ctx.model_state.block_table = {positions, 1u, 1u};
    ctx.model_state.kv_bf16 = {&kv, &kv, 16u, 1u, 1u, 4u, 256u, 1024u, 16384u, 16384u};
    shelf::execution::PhysicalPagedAttentionPlan plan;
    auto status = shelf::execution::resolve_paged_attention_physical(program, 0u, ctx, plan);
    check(status.ok() && status.value() == shelf::execution::PhysicalResolveStatus::Applicable &&
          plan.physical_count == 1u && plan.kernels[0].common.rows == 1u,
          "直前の verify の行数を次の decode に持ち越さない");

    ctx.model_state.kv_dtype = static_cast<uint32_t>(KVCacheDType::ROTG4);
    auto& pool = ctx.model_state.kv_rotg4;
    pool.k_pool = pool.v_pool = kPartials;
    pool.page_tokens = 16;
    pool.num_pages = pool.num_attention_layers = 1;
    pool.kv_heads = 4;
    pool.head_dim = 256;
    pool.k_slot_bytes = pool.v_slot_bytes = 136;
    attention.input_count = 2;
    attention.input_slots[1] = 2;
    attention.rotary_dim = 4;
    program.values.push_back({rt::ValueId{2}, rt::ValueStorage::WORKSPACE, ValueDType::U8,
                              rt::ValueRowDomain::TOKEN_ROWS, 0u, 4u, 4u});
    ctx.spec.tree_anc_offsets = ctx.spec.tree_anc_positions = kTreeAnc;
    ctx.decode_attn_partials = kPartials;
    ctx.decode_attn_partial_bytes = 16u * 258u * sizeof(float);
    status = shelf::execution::resolve_paged_attention_physical(program, 0u, ctx, plan);
    check(status.ok() && status.value() == shelf::execution::PhysicalResolveStatus::Applicable &&
          plan.physical_count == 2 && plan.kernels[0].variant ==
              shelf::execution::PhysicalPagedAttentionVariant::QsaSparseRotG4,
          "masked tree verify uses RotG4 mask");
    --ctx.decode_attn_partial_bytes;
    status = shelf::execution::resolve_paged_attention_physical(program, 0u, ctx, plan);
    check(status.ok() && status.value() == shelf::execution::PhysicalResolveStatus::NotApplicable,
          "one split still requires a complete partial vector");
}

}  // namespace

int main() {
    check(shelf::kernel::qsa_sparse_union8_scratch_bytes(9u, 2u) == 21248u &&
          shelf::kernel::qsa_sparse_union8_q_rot_bytes(4096u, 16u) == 33558528u &&
          shelf::kernel::qsa_sparse_union8_q_rot_bytes(UINT32_MAX, UINT32_MAX) == UINT64_MAX,
          "union workspace includes the partial tile, aligned flags and overflow guard");
    test_previous_verify_descriptors();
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
        namespace rt = shelf::runtime;
        rt::Program program;
        auto& attention = program.dispatches.emplace_back();
        attention.kernel_id = rt::KernelId::PAGED_ATTENTION;
        attention.descriptor_slot = 1u;
        attention.group_size = 128u;
        attention.input_count = attention.output_count = 1u;
        attention.output_slots[0] = 1u;
        program.states.emplace_back();
        constexpr uint32_t width = 32u * 128u;
        program.values = {
            {rt::ValueId{0}, rt::ValueStorage::WORKSPACE, ValueDType::BF16,
             rt::ValueRowDomain::TOKEN_ROWS, 0u, width, width},
            {rt::ValueId{1}, rt::ValueStorage::WORKSPACE, ValueDType::BF16,
             rt::ValueRowDomain::TOKEN_ROWS, 0u, width, width},
        };
        rt::DeviceRequestDescriptor reqs[3]{};
        reqs[0].execution_class = rt::ExecutionClass::DECODE;
        reqs[0].row_begin = 0u;
        reqs[0].row_count = 1u;
        reqs[1].execution_class = rt::ExecutionClass::PREFILL;
        reqs[1].row_begin = 1u;
        reqs[1].row_count = 128u;
        reqs[2].execution_class = rt::ExecutionClass::PREFILL;
        reqs[2].row_begin = 129u;
        reqs[2].row_count = 32u;
        HostExecutionContext ctx{};
        ctx.staged_requests = reqs;
        ctx.staged_request_count = ctx.num_requests = 3u;
        ctx.num_decode_requests = 1u;
        ctx.num_prefill_requests = 2u;
        ctx.actual_rows = 161u;
        ctx.spec.max_visible_tokens = 256u;
        static uint8_t workspace[161u * width * 2u]{};
        shelf::bf16_t kv{};
        uint32_t positions[161]{};
        ctx.workspace = workspace;
        ctx.row_positions = ctx.row_sequence_slots = positions;
        ctx.model_state.block_table = {positions, 1u, 16u};
        ctx.model_state.kv_bf16 = {&kv, &kv, 16u, 1u, 1u, 8u, 128u, 1024u, 16384u, 16384u};
        shelf::execution::PhysicalPagedAttentionPlan plan;
        auto status = shelf::execution::resolve_paged_attention_physical(program, 0u, ctx, plan);
        check(status.ok() && status.value() == shelf::execution::PhysicalResolveStatus::Applicable &&
              plan.physical_count == 3u &&
              plan.kernels[0].variant == shelf::execution::PhysicalPagedAttentionVariant::Bf16PartialHead &&
              plan.kernels[1].variant == shelf::execution::PhysicalPagedAttentionVariant::Bf16Prefill &&
              plan.kernels[1].row_begin == 1u &&
              plan.kernels[1].common.rows == 128u &&
              plan.kernels[2].variant == shelf::execution::PhysicalPagedAttentionVariant::Bf16PartialHead &&
              plan.kernels[2].row_begin == 129u &&
              plan.kernels[2].common.rows == 32u,
              "mixed batch dispatches head_dim 128 prefill region to Bf16Prefill");

        uint8_t fp8_kv{};
        float fp8_scale{};
        ctx.model_state.kv_dtype = static_cast<uint32_t>(KVCacheDType::FP8_E4M3);
        ctx.model_state.kv_fp8 = {&fp8_kv, &fp8_kv, &fp8_scale, &fp8_scale,
                                  16u, 1u, 1u, 8u, 128u, 1024u, 16384u, 16384u};
        status = shelf::execution::resolve_paged_attention_physical(program, 0u, ctx, plan);
        check(status.ok() && status.value() == shelf::execution::PhysicalResolveStatus::Applicable &&
              plan.physical_count == 3u &&
              plan.kernels[0].variant == shelf::execution::PhysicalPagedAttentionVariant::Fp8E4M3 &&
              plan.kernels[1].variant == shelf::execution::PhysicalPagedAttentionVariant::Fp8E4M3Prefill &&
              plan.kernels[1].row_begin == 1u &&
              plan.kernels[1].common.rows == 128u &&
              plan.kernels[2].variant == shelf::execution::PhysicalPagedAttentionVariant::Fp8E4M3 &&
              plan.kernels[2].row_begin == 129u &&
              plan.kernels[2].common.rows == 32u,
              "mixed batch dispatches head_dim 128 prefill region to Fp8E4M3Prefill");
    }
    check(plan_for(16, 4, 4096, kPlentyBytes, false).splits == 16u,
          "q_per_kv 4 with long visible takes splits");
    check(plan_for(12, 2, 4096, kPlentyBytes, false).splits == 16u,
          "q_per_kv 6 with long visible takes splits");
    check(plan_for(16, 2, 4096, kPlentyBytes, false).splits == 16u,
          "q_per_kv 8 takes splits in bf16");
    check(plan_for(16, 2, 262144, kPlentyBytes, false).splits == 16u,
          "q_per_kv 8 takes splits at the measured max visible");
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
        namespace rt = shelf::runtime;
        rt::Program program;
        auto& qsa_sel = program.dispatches.emplace_back();
        qsa_sel.kernel_id = rt::KernelId::QSA_SELECT;
        qsa_sel.output_count = 1u;
        qsa_sel.output_slots[0] = 2u;
        qsa_sel.compute_spec = 512u;

        auto& attention = program.dispatches.emplace_back();
        attention.kernel_id = rt::KernelId::PAGED_ATTENTION;
        attention.descriptor_slot = 1u;
        attention.group_size = 256u;
        attention.input_count = 2u;
        attention.output_count = 1u;
        attention.input_slots[0] = 0u;
        attention.input_slots[1] = 2u;
        attention.output_slots[0] = 1u;
        attention.rotary_dim = 4u;
        program.states.emplace_back();
        constexpr uint32_t width = 16u * 256u;
        program.values = {
            {rt::ValueId{0}, rt::ValueStorage::WORKSPACE, ValueDType::BF16,
             rt::ValueRowDomain::TOKEN_ROWS, 0u, width, width},
            {rt::ValueId{1}, rt::ValueStorage::WORKSPACE, ValueDType::F32,
             rt::ValueRowDomain::TOKEN_ROWS, 0u, width, width},
            {rt::ValueId{2}, rt::ValueStorage::WORKSPACE, ValueDType::U8,
             rt::ValueRowDomain::TOKEN_ROWS, 0u, 8192u, 8192u},
        };
        rt::DeviceRequestDescriptor reqs[2]{};
        reqs[0].execution_class = rt::ExecutionClass::DECODE;
        reqs[0].row_begin = 0u;
        reqs[0].row_count = 1u;
        reqs[1].execution_class = rt::ExecutionClass::DECODE;
        reqs[1].row_begin = 1u;
        reqs[1].row_count = 1u;
        HostExecutionContext ctx{};
        ctx.staged_requests = reqs;
        ctx.staged_request_count = ctx.num_requests = ctx.num_decode_requests = ctx.actual_rows = 2u;
        ctx.spec.max_visible_tokens = 65536u;
        static uint8_t workspace[2u * width * sizeof(float) + 2u * 8192u]{};
        static uint32_t positions[4096]{};
        static uint8_t sink_bytes[128]{};
        ctx.workspace = workspace;
        ctx.row_positions = ctx.row_sequence_slots = positions;
        ctx.model_state.block_table = {positions, 2u, 4096u};
        ctx.model_state.kv_dtype = static_cast<uint32_t>(KVCacheDType::ROTG4);
        auto& pool = ctx.model_state.kv_rotg4;
        pool.k_pool = pool.v_pool = sink_bytes;
        pool.page_tokens = 16u;
        pool.num_pages = pool.num_attention_layers = 1u;
        pool.kv_heads = 2u;
        pool.head_dim = 256u;
        pool.k_slot_bytes = pool.v_slot_bytes = 136u;
        pool.format = {4u, 4u, 16u};
        ctx.decode_attn_partials = kPartials;
        ctx.decode_attn_partial_bytes = kPlentyBytes;
        shelf::execution::PhysicalPagedAttentionPlan phys{};
        const auto st = shelf::execution::resolve_paged_attention_physical(program, 1u, ctx, phys);
        check(st.ok() && st.value() == shelf::execution::PhysicalResolveStatus::Applicable &&
                  phys.physical_count == 2u &&
                  phys.kernels[0].variant ==
                      shelf::execution::PhysicalPagedAttentionVariant::QsaSparseRotG4Compact &&
                  phys.kernels[0].workgroup == 128u &&
                  phys.kernels[0].splits > 1u &&
                  phys.kernels[1].variant == shelf::execution::PhysicalPagedAttentionVariant::QsaReduce,
              "rotg4 q_per_kv=8 qsa resolves to QsaSparseRotG4Compact + QsaReduce");
        for (const uint8_t k_bits : {4, 5}) {
            pool.format.k_bits = k_bits;
            pool.k_slot_bytes = shelf::kernel::rotg4_k_slot_bytes(pool.format);
            const auto resolved = shelf::execution::resolve_paged_attention_physical(program, 1u, ctx, phys);
            check(resolved.ok() && resolved.value() == shelf::execution::PhysicalResolveStatus::Applicable &&
                  phys.physical_count == 2 && phys.kernels[0].splits > 1 &&
                  phys.kernels[0].rotg4_format == pool.format &&
                  phys.kernels[1].splits == phys.kernels[0].splits &&
                  phys.kernels[1].partials == phys.kernels[0].partials,
                  "split QSA retains independent K and V slot widths");
        }
    }
    {
        check(shelf::execution::qsa_active_block_limit(32768u, 4u, 32768u, true) == 8192u,
              "active block limit stays 8192 at 32768 tokens");
        check(shelf::execution::qsa_active_block_limit(32768u, 4u, 32769u, true) == 16384u,
              "active block limit expands to 16384 at 32769 tokens");
        check(shelf::execution::qsa_active_window_count(32768u, 4u, 32768u) == 1u,
              "window count is 1 at 32768 tokens");
        check(shelf::execution::qsa_active_window_count(32768u, 4u, 32769u) == 2u,
              "window count is 2 at 32769 tokens");

        namespace rt = shelf::runtime;
        rt::Program tp_program;
        auto& qsa = tp_program.dispatches.emplace_back();
        qsa.kernel_id = rt::KernelId::QSA_SELECT;
        qsa.flags = 32768u;
        qsa.scalar_b = 4.0f;
        qsa.compute_spec = 512u;

        HostExecutionContext ctx{};
        ctx.role = rt::ExecutionRole::Decode;
        ctx.actual_rows = 1u;
        ctx.num_requests = 1u;
        ctx.bucket_m = 1u;

        uint32_t sig_10k = 0u, sig_32k = 0u, sig_32k_plus1 = 0u;
        ctx.spec.max_visible_tokens = 10000u;
        check(shelf::execution::tp_graph_dispatch_signature(tp_program, ctx, sig_10k),
              "tp signature at 10000 tokens");
        rt::DeviceRequestDescriptor descriptor{};
        ctx.staged_requests = &descriptor;
        ctx.staged_request_count = 1;
        ctx.actual_outputs = ctx.actual_sampled_outputs = 1;
        const auto greedy = shelf::execution::tp_segment_graph_key(tp_program, ctx);
        uint64_t replacement_tag = 0u;
        ctx.model_state.kv_rotg4.far_lru.tags = &replacement_tag;
        const auto replaced = shelf::execution::tp_segment_graph_key(tp_program, ctx);
        check(replaced != greedy, "new far cache invalidates the captured graph");
        ctx.model_state.kv_rotg4.far_lru.num_sets = 1u;
        check(shelf::execution::tp_segment_graph_key(tp_program, ctx) != replaced,
              "changed cache geometry invalidates the captured graph");
        ctx.model_state.kv_rotg4.far_lru = {};

        auto& sampling = tp_program.dispatches.emplace_back();
        sampling.kernel_id = rt::KernelId::SAMPLING;
        sampling.rotary_dim = 120832;
        ctx.actual_stochastic_outputs = 1;
        const auto stochastic = shelf::execution::tp_segment_graph_key(tp_program, ctx);
        int32_t top_ids = 0;
        float top_logits = 0;
        ctx.stochastic_top_k = 8;
        ctx.stochastic_topk_ids = &top_ids;
        ctx.stochastic_topk_logits = &top_logits;
        ctx.stochastic_topk_scratch = &top_ids;
        ctx.stochastic_topk_scratch_bytes = sizeof(top_ids);
        auto slow = shelf::execution::tp_segment_graph_key(tp_program, ctx);
        ctx.stochastic_topk_eligible = true;
        auto fast = shelf::execution::tp_segment_graph_key(tp_program, ctx);
        check(slow.sampling_implementation != fast.sampling_implementation && slow != fast,
              "same output shape distinguishes selected sampling kernels");
        uint32_t mask = 0;
        descriptor.sampling.token_bitmask = &mask;
        const auto masked = shelf::execution::tp_segment_graph_key(tp_program, ctx);
        check(greedy != stochastic && stochastic != masked, "sampling and mask changes invalidate a stable descriptor address");
        const auto key_10k = shelf::execution::tp_segment_graph_key(tp_program, ctx);

        ctx.spec.max_visible_tokens = 32768u;
        check(shelf::execution::tp_graph_dispatch_signature(tp_program, ctx, sig_32k),
              "tp signature at 32768 tokens");
        const auto key_32k = shelf::execution::tp_segment_graph_key(tp_program, ctx);

        ctx.spec.max_visible_tokens = 32769u;
        check(shelf::execution::tp_graph_dispatch_signature(tp_program, ctx, sig_32k_plus1),
              "tp signature at 32769 tokens");
        const auto key_32k_plus1 = shelf::execution::tp_segment_graph_key(tp_program, ctx);

        check(sig_10k == sig_32k && key_10k == key_32k,
              "tp graph key matches within the same 8192-block window");
        check(sig_32k != sig_32k_plus1 && !(key_32k == key_32k_plus1),
              "tp graph key changes across the 32768-token window boundary");
    }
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
    {
        namespace rt = shelf::runtime;
        rt::Program program;
        auto& qsa_sel = program.dispatches.emplace_back();
        qsa_sel.kernel_id = rt::KernelId::QSA_SELECT;
        qsa_sel.output_count = 1u;
        qsa_sel.output_slots[0] = 2u;
        qsa_sel.compute_spec = 512u;

        auto& attention = program.dispatches.emplace_back();
        attention.kernel_id = rt::KernelId::PAGED_ATTENTION;
        attention.descriptor_slot = 1u;
        attention.group_size = 256u;
        attention.input_count = 2u;
        attention.output_count = 1u;
        attention.input_slots[0] = 0u;
        attention.input_slots[1] = 2u;
        attention.output_slots[0] = 1u;
        attention.rotary_dim = 4u;
        program.states.emplace_back();
        constexpr uint32_t width = 16u * 256u;
        constexpr uint64_t q_bytes = 128ull * width * 2ull;
        constexpr uint64_t out_bytes = 128ull * width * sizeof(float);
        program.values = {
            {rt::ValueId{0}, rt::ValueStorage::WORKSPACE, ValueDType::BF16,
             rt::ValueRowDomain::TOKEN_ROWS, 0u, width, width, 0u, q_bytes},
            {rt::ValueId{1}, rt::ValueStorage::WORKSPACE, ValueDType::F32,
             rt::ValueRowDomain::TOKEN_ROWS, 0u, width, width, q_bytes, out_bytes},
            {rt::ValueId{2}, rt::ValueStorage::WORKSPACE, ValueDType::U8,
             rt::ValueRowDomain::TOKEN_ROWS, 0u, 2048u, 2048u, q_bytes + out_bytes,
             128ull * 2048ull},
        };
        rt::DeviceRequestDescriptor reqs[2]{};
        reqs[0].execution_class = rt::ExecutionClass::DECODE;
        reqs[0].row_begin = 0u;
        reqs[0].row_count = 1u;
        reqs[1].execution_class = rt::ExecutionClass::PREFILL;
        reqs[1].row_begin = 1u;
        reqs[1].row_count = 64u;
        HostExecutionContext ctx{};
        ctx.staged_requests = reqs;
        ctx.staged_request_count = ctx.num_requests = 2u;
        ctx.num_decode_requests = 1u;
        ctx.num_prefill_requests = 1u;
        ctx.actual_rows = 65u;
        ctx.spec.max_visible_tokens = 4096u;
        std::vector<uint8_t> workspace(q_bytes + out_bytes + 128ull * 2048ull, 0u);
        std::vector<uint32_t> positions(65u, 4095u);
        std::vector<uint32_t> slots(65u, 0u);
        std::vector<uint32_t> block_table(256u, 0u);
        static uint8_t sink_bytes[128]{};
        static int32_t dense_blocks[65u * 516u]{};
        static uint32_t dense_counts[65u]{};
        ctx.workspace = workspace.data();
        ctx.row_positions = positions.data();
        ctx.row_sequence_slots = slots.data();
        ctx.model_state.block_table = {block_table.data(), 1u, 256u};
        ctx.model_state.kv_dtype = static_cast<uint32_t>(KVCacheDType::ROTG4);
        auto& pool = ctx.model_state.kv_rotg4;
        pool.k_pool = pool.v_pool = sink_bytes;
        pool.page_tokens = 16u;
        pool.num_pages = pool.num_attention_layers = 1u;
        pool.kv_heads = 2u;
        pool.head_dim = 256u;
        pool.k_slot_bytes = pool.v_slot_bytes = 136u;
        pool.format = {4u, 4u, 16u};
        ctx.decode_attn_partials = kPartials;
        ctx.decode_attn_partial_bytes = kPlentyBytes;
        static float qsa_scores_buf[16];
        ctx.qsa_scores = qsa_scores_buf;
        ctx.qsa_scores_bytes = sizeof(qsa_scores_buf);
        ctx.qsa_dense_blocks = dense_blocks;
        ctx.qsa_dense_counts = dense_counts;
        ctx.qsa_dense_mask_ptr = workspace.data() + q_bytes + out_bytes;
        ctx.qsa_dense_row_stride = 516u;
        ctx.qsa_dense_rows = 65u;

        shelf::execution::PhysicalPagedAttentionPlan phys{};
        const auto st = shelf::execution::resolve_paged_attention_physical(program, 1u, ctx, phys);
        check(st.ok() && st.value() == shelf::execution::PhysicalResolveStatus::Applicable &&
                  phys.physical_count == 2u &&
                  phys.kernels[0].qsa_dense_blocks == reinterpret_cast<uint64_t>(dense_blocks) &&
                  phys.kernels[0].qsa_dense_counts == reinterpret_cast<uint64_t>(dense_counts) &&
                  phys.kernels[0].qsa_dense_row_stride == 516u &&
                  phys.kernels[0].qsa_union_scratch == reinterpret_cast<uint64_t>(kPartials) &&
                  phys.kernels[0].qsa_union_scratch_bytes == kPlentyBytes &&
                  phys.kernels[0].qsa_q_rot_scratch == reinterpret_cast<uint64_t>(qsa_scores_buf) &&
                  phys.kernels[0].qsa_q_rot_scratch_bytes == sizeof(qsa_scores_buf) &&
                  phys.kernels[1].qsa_dense_blocks ==
                      reinterpret_cast<uint64_t>(dense_blocks + 1u * 516u) &&
                  phys.kernels[1].qsa_dense_counts ==
                      reinterpret_cast<uint64_t>(dense_counts + 1u) &&
                  phys.kernels[1].qsa_dense_row_stride == 516u &&
                  phys.kernels[1].qsa_union_scratch == reinterpret_cast<uint64_t>(kPartials) &&
                  phys.kernels[1].qsa_q_rot_scratch == reinterpret_cast<uint64_t>(qsa_scores_buf),
              "resolve_paged_attention_physical binds offset dense block tables and union scratch per region");

        ctx.qsa_dense_mask_ptr = sink_bytes;
        shelf::execution::PhysicalPagedAttentionPlan phys_mismatch{};
        const auto st2 =
            shelf::execution::resolve_paged_attention_physical(program, 1u, ctx, phys_mismatch);
        check(st2.ok() && st2.value() == shelf::execution::PhysicalResolveStatus::Applicable &&
                  phys_mismatch.kernels[0].qsa_dense_blocks == 0u &&
                  phys_mismatch.kernels[0].qsa_dense_counts == 0u &&
                  phys_mismatch.kernels[0].qsa_union_scratch == 0u &&
                  phys_mismatch.kernels[0].qsa_q_rot_scratch == 0u,
              "mismatched qsa_dense_mask_ptr falls back to bitmask safely");
    }

    {
        namespace rt = shelf::runtime;
        constexpr uint32_t kRows = 256u;
        constexpr uint32_t kMaskBytes = 132u;
        constexpr uint32_t kMaskStride = 144u;
        const uint32_t width = 16u * 256u;
        const uint64_t q_bytes = uint64_t(kRows) * width * 2u;
        const uint64_t out_bytes = uint64_t(kRows) * width * 4u;
        const uint64_t mask_bytes = uint64_t(kRows) * kMaskStride;

        rt::Program program{};
        program.states = {{rt::StateId{0}, rt::PrimitiveStateKind::KV_CACHE, 0u, 0u}};
        rt::DispatchBinding sel{};
        sel.kernel_id = rt::KernelId::QSA_SELECT;
        sel.output_count = 1u;
        sel.output_slots[0] = 2u;
        sel.compute_spec = 512u;
        rt::DispatchBinding pa{};
        pa.kernel_id = rt::KernelId::PAGED_ATTENTION;
        pa.descriptor_slot = 1u;
        pa.group_size = 256u;
        pa.rotary_dim = 4u;
        pa.input_count = 2u;
        pa.input_slots[0] = 0u;
        pa.input_slots[1] = 2u;
        pa.output_count = 1u;
        pa.output_slots[0] = 1u;
        pa.scalar_a = 1.0f / 16.0f;
        program.dispatches = {sel, pa};
        program.values = {
            {rt::ValueId{0}, rt::ValueStorage::WORKSPACE, ValueDType::BF16,
             rt::ValueRowDomain::TOKEN_ROWS, 0u, width, width, 0u, q_bytes},
            {rt::ValueId{1}, rt::ValueStorage::WORKSPACE, ValueDType::F32,
             rt::ValueRowDomain::TOKEN_ROWS, 0u, width, width, q_bytes, out_bytes},
            {rt::ValueId{2}, rt::ValueStorage::WORKSPACE, ValueDType::U8,
             rt::ValueRowDomain::TOKEN_ROWS, 0u, kMaskBytes, kMaskStride,
             q_bytes + out_bytes, mask_bytes},
        };
        rt::DeviceRequestDescriptor req{};
        req.execution_class = rt::ExecutionClass::PREFILL;
        req.row_begin = 0u;
        req.row_count = kRows;
        HostExecutionContext ctx{};
        ctx.staged_requests = &req;
        ctx.staged_request_count = ctx.num_requests = 1u;
        ctx.num_prefill_requests = 1u;
        ctx.actual_rows = kRows;
        std::vector<uint8_t> workspace(q_bytes + out_bytes + mask_bytes, 0u);
        std::vector<uint32_t> positions(kRows, 4095u);
        std::vector<uint32_t> slots(kRows, 0u);
        std::vector<uint32_t> block_table(4096u, 0u);
        static uint8_t sink_bytes[128]{};
        std::vector<int32_t> dense_blocks(kRows * 516u, 0);
        std::vector<uint32_t> dense_counts(kRows, 0u);
        ctx.workspace = workspace.data();
        ctx.row_positions = positions.data();
        ctx.row_sequence_slots = slots.data();
        ctx.model_state.block_table = {block_table.data(), 1u, 524288u};
        ctx.model_state.kv_dtype = static_cast<uint32_t>(KVCacheDType::ROTG4);
        auto& pool = ctx.model_state.kv_rotg4;
        pool.k_pool = pool.v_pool = sink_bytes;
        pool.page_tokens = 16u;
        pool.num_pages = pool.num_attention_layers = 1u;
        pool.kv_heads = 2u;
        pool.head_dim = 256u;
        pool.k_slot_bytes = pool.v_slot_bytes = 136u;
        pool.format = {4u, 4u, 16u};
        ctx.decode_attn_partials = kPartials;
        ctx.decode_attn_partial_bytes = kPlentyBytes;
        static float qsa_scores_buf[16];
        ctx.qsa_scores = qsa_scores_buf;
        ctx.qsa_scores_bytes = sizeof(qsa_scores_buf);

        ctx.spec.max_visible_tokens = 4096u;
        auto res_4k = shelf::execution::resolve_paged_attention_args(program, 1u, ctx);
        check(res_4k.ok() && res_4k.value().mask_covers_visible,
              "capped 132B QSA mask covers ctx == 4096");
        const auto plan_4k =
            shelf::execution::plan_paged_attention(res_4k.value(), ctx, true);
        check(plan_4k.use_prefill && !plan_4k.qsa_sparse,
              "ctx == 4096 uses tiled masked prefill with capped bitmask");

        ctx.spec.max_visible_tokens = 4097u;
        auto res_4k1 = shelf::execution::resolve_paged_attention_args(program, 1u, ctx);
        check(res_4k1.ok() && res_4k1.value().mask_covers_visible,
              "capped 132B QSA mask still covers ctx == 4097");
        const auto plan_4k1 =
            shelf::execution::plan_paged_attention(res_4k1.value(), ctx, true);
        check(plan_4k1.qsa_sparse, "ctx == 4097 routes capped mask to QSA sparse");

        for (uint32_t visible : {4095u, 4224u}) {
            ctx.spec.max_visible_tokens = visible;
            const auto args = shelf::execution::resolve_paged_attention_args(program, 1u, ctx);
            check(args.ok() && args.value().mask_covers_visible, "visible range fits short mask");
        }
        ctx.qsa_dense_blocks = dense_blocks.data();
        ctx.qsa_dense_counts = dense_counts.data();
        ctx.qsa_dense_mask_ptr = workspace.data() + q_bytes + out_bytes;
        ctx.qsa_dense_row_stride = 516u;
        ctx.qsa_dense_rows = kRows;
        ctx.spec.max_visible_tokens = 4225u;
        auto res_over = shelf::execution::resolve_paged_attention_args(program, 1u, ctx);
        check(res_over.ok() && !res_over.value().mask_covers_visible,
              "capped 132B QSA mask marks mask_covers_visible=false above 4224 tokens");

        ctx.spec.max_visible_tokens = 2097152u;
        shelf::execution::PhysicalPagedAttentionPlan phys_2m{};
        const auto st_2m =
            shelf::execution::resolve_paged_attention_physical(program, 1u, ctx, phys_2m);
        check(st_2m.ok() && st_2m.value() == shelf::execution::PhysicalResolveStatus::Applicable &&
                  phys_2m.physical_count >= 1u &&
                  phys_2m.kernels[0].qsa_dense_blocks ==
                      reinterpret_cast<uint64_t>(dense_blocks.data()) &&
                  phys_2m.kernels[0].common.block_mask == nullptr &&
                  phys_2m.kernels[0].common.mask_stride == 0u &&
                  phys_2m.kernels[0].common.mask_blocks == 0u,
              "capped QSA mask at 2Mi binds dense blocks and clears block_mask/mask_blocks");

        rt::DeviceRequestDescriptor mixed[] = {req, req};
        mixed[0].execution_class = rt::ExecutionClass::DECODE;
        mixed[0].row_count = 1u;
        mixed[0].sequence_length = 4095u;
        mixed[1].row_begin = 1u;
        mixed[1].row_count = kRows - 1u;
        mixed[1].sequence_length = 16384u;
        ctx.spec.max_visible_tokens = 16384u;
        ctx.staged_requests = mixed;
        ctx.staged_request_count = ctx.num_requests = 2u;
        const auto mixed_plan =
            shelf::execution::resolve_paged_attention_physical(program, 1u, ctx, phys_2m);
        bool second_region = false;
        for (uint32_t i = 0; i < phys_2m.physical_count; ++i) {
            const auto& k = phys_2m.kernels[i];
            if (k.row_begin == 1u && k.qsa_dense_blocks != 0u) {
                second_region = k.qsa_dense_blocks == reinterpret_cast<uint64_t>(
                    dense_blocks.data() + ctx.qsa_dense_row_stride) &&
                    k.qsa_dense_counts == reinterpret_cast<uint64_t>(dense_counts.data() + 1u) &&
                    k.common.block_mask == nullptr;
            }
        }
        check(mixed_plan.ok() && second_region, "mixed decode and prefill bind per-region dense rows");
        mixed[1].execution_class = rt::ExecutionClass::SPEC_VERIFY;
        ctx.num_prefill_requests = 0u;
        ctx.num_verify_requests = 1u;
        for (uint32_t rows : {3u, 64u, 65u}) {
            ctx.actual_rows = rows;
            mixed[1].row_count = rows - 1u;
            shelf::execution::PhysicalPagedAttentionPlan verify{};
            const auto status =
                shelf::execution::resolve_paged_attention_physical(program, 1u, ctx, verify);
            check(status.ok() && status.value() == shelf::execution::PhysicalResolveStatus::Applicable &&
                      verify.physical_count != 0u && verify.kernels[0].common.rows == (rows <= 64u ? rows : 1u) &&
                      verify.kernels[0].qsa_dense_counts == reinterpret_cast<uint64_t>(dense_counts.data()),
                  "異なる系列長の QSA Verify は 64 行までまとめる");
        }
        ctx.actual_rows = 64u;
        check(!shelf::execution::resolve_paged_attention_physical(program, 1u, ctx, phys_2m).ok(),
              "QSA Verify の範囲外の行を拒否する");
        ctx.actual_rows = kRows;
        ctx.num_prefill_requests = 1u;
        ctx.num_verify_requests = 0u;
        ctx.staged_requests = &req;
        ctx.staged_request_count = ctx.num_requests = 1u;
        ctx.spec.tree_anc_offsets = positions.data();
        ctx.spec.tree_anc_positions = positions.data();
        ctx.decode_attn_partial_bytes = shelf::execution::kDecodeAttnPartialBytes;
        std::vector<float> tree_mask(128u * 512u / sizeof(float));
        ctx.qsa_scores = tree_mask.data();
        ctx.qsa_scores_bytes = tree_mask.size() * sizeof(float);
        const auto tree =
            shelf::execution::resolve_paged_attention_physical(program, 1u, ctx, phys_2m);
        check(tree.ok() && tree.value() == shelf::execution::PhysicalResolveStatus::Applicable &&
                  phys_2m.physical_count == 6u &&
                  phys_2m.kernels[3].qsa_dense_counts ==
                      reinterpret_cast<uint64_t>(dense_counts.data() + 128u) &&
                  phys_2m.kernels[4].common.tree_anc_offsets == positions.data() + 128u,
              "large tree verify restores mask in bounded tiles with matching ancestor rows");
        ctx.spec.tree_anc_offsets = ctx.spec.tree_anc_positions = nullptr;

        ctx.qsa_dense_mask_ptr = sink_bytes;
        shelf::execution::PhysicalPagedAttentionPlan phys_missing{};
        const auto st_missing =
            shelf::execution::resolve_paged_attention_physical(program, 1u, ctx, phys_missing);
        check(!st_missing.ok(),
              "capped QSA mask at 2Mi rejects missing dense table instead of OOB bitmask read");

        check(!shelf::execution::resolve_paged_attention_physical_static_prefill(
                  program, 1u, ctx, phys_missing).ok(),
              "static plan also requires the matching dense table");

        program.dispatches[0].compute_spec = 0u;
        ctx.qsa_dense_blocks = nullptr;
        ctx.qsa_dense_counts = nullptr;
        ctx.qsa_dense_mask_ptr = nullptr;
        const auto st_ext = shelf::execution::resolve_paged_attention_args(program, 1u, ctx);
        check(!st_ext.ok(),
              "non-QSA external mask still requires full visibility coverage");

        check(rt::qsa_multi_window_dense_row_tile(2048u, 512u, rt::kQsaTopkWorkspaceBytes) == 2048u,
              "multi-window dense layout fits full 2048-row tile for top_k 512");
        check(rt::qsa_multi_window_dense_row_tile(8192u, 512u, rt::kQsaTopkWorkspaceBytes) >= 1024u,
              "multi-window dense layout fits 8192-row batch for top_k 512");
        check(rt::qsa_multi_window_dense_row_tile(2048u, 1024u, rt::kQsaTopkWorkspaceBytes) >= 1024u,
              "multi-window dense layout fits 2048-row batch for top_k 1024");
        check(rt::qsa_multi_window_dense_row_tile(8192u, 1024u, rt::kQsaTopkWorkspaceBytes) == 0u,
              "multi-window dense layout rejects 8192 rows x top_k 1024 overflow");
    }
    {
        namespace rt = shelf::runtime;
        rt::Program program;
        auto& attention = program.dispatches.emplace_back();
        attention.kernel_id = rt::KernelId::PAGED_ATTENTION;
        attention.descriptor_slot = 1u;
        attention.group_size = 256u;
        attention.input_count = attention.output_count = 1u;
        attention.output_slots[0] = 1u;
        program.states.emplace_back();
        constexpr uint32_t width = 16u * 256u;
        program.values = {
            {rt::ValueId{0}, rt::ValueStorage::WORKSPACE, ValueDType::BF16,
             rt::ValueRowDomain::TOKEN_ROWS, 0u, width, width},
            {rt::ValueId{1}, rt::ValueStorage::WORKSPACE, ValueDType::F32,
             rt::ValueRowDomain::TOKEN_ROWS, 0u, width, width},
        };
        rt::DeviceRequestDescriptor reqs[3]{};
        reqs[0].execution_class = rt::ExecutionClass::DECODE;
        reqs[0].row_begin = 0u;
        reqs[0].row_count = 1u;
        reqs[0].sequence_length = 16384u;
        reqs[1].execution_class = rt::ExecutionClass::PREFILL;
        reqs[1].row_begin = 1u;
        reqs[1].row_count = 256u;
        reqs[1].sequence_length = 256u;
        HostExecutionContext ctx{};
        ctx.staged_requests = reqs;
        ctx.staged_request_count = ctx.num_requests = 2u;
        ctx.num_decode_requests = 1u;
        ctx.num_prefill_requests = 1u;
        ctx.actual_rows = 257u;
        ctx.spec.max_visible_tokens = 16384u;
        static uint8_t workspace[513u * width * 4u]{};
        uint8_t rot_pool[64]{};
        uint32_t positions[513]{};
        ctx.workspace = workspace;
        ctx.row_positions = ctx.row_sequence_slots = positions;
        ctx.decode_attn_partials = kPartials;
        ctx.decode_attn_partial_bytes = shelf::execution::kDecodeAttnPartialBytes;
        ctx.model_state.kv_dtype = static_cast<uint32_t>(KVCacheDType::ROTG4);
        ctx.model_state.block_table = {positions, 2u, 1024u};
        ctx.model_state.kv_rotg4.k_pool = rot_pool;
        ctx.model_state.kv_rotg4.v_pool = rot_pool;
        ctx.model_state.kv_rotg4.page_tokens = 16u;
        ctx.model_state.kv_rotg4.num_pages = 1024u;
        ctx.model_state.kv_rotg4.num_attention_layers = 1u;
        ctx.model_state.kv_rotg4.kv_heads = 2u;
        ctx.model_state.kv_rotg4.head_dim = 256u;
        ctx.model_state.kv_rotg4.format = shelf::kernel::RotG4KVCacheFormat{4u, 4u, 16u};
        shelf::execution::PhysicalPagedAttentionPlan plan{};
        const auto status = shelf::execution::resolve_paged_attention_physical(program, 0u, ctx, plan);
        check(status.ok() && status.value() == shelf::execution::PhysicalResolveStatus::Applicable &&
                  plan.physical_count == 3u &&
                  plan.kernels[2].variant == shelf::execution::PhysicalPagedAttentionVariant::RotG4Prefill &&
                  plan.kernels[2].partials != 0u &&
                  plan.kernels[2].splits == 256u,
              "mixed batch RotG4 prefill bounds splitkv blocks by request sequence length");
        reqs[2] = reqs[1];
        reqs[2].row_begin = 257u;
        reqs[2].prefix_length = 1793u;
        reqs[2].sequence_length = 2049u;
        ctx.staged_request_count = ctx.num_requests = 3u;
        ctx.num_prefill_requests = 2u;
        ctx.actual_rows = 513u;
        ctx.model_state.block_table.max_sequences = 3u;
        auto resolve = [&] {
            return shelf::execution::resolve_paged_attention_physical(program, 0u, ctx, plan);
        };
        for (uint32_t length : {2047u, 2048u, 2049u, 0u}) {
            reqs[1].prefix_length = length ? length - 256u : 2048u;
            reqs[1].sequence_length = length;
            const auto res = resolve();
            check(res.ok() && res.value() == shelf::execution::PhysicalResolveStatus::Applicable &&
                      plan.physical_count == 4u && plan.kernels[2].row_begin == 1u &&
                      plan.kernels[2].splits == (length ? length : 16384u) &&
                      plan.kernels[3].row_begin == 257u && plan.kernels[3].splits == 2049u,
                  "independent prefills include cached prefixes and fall back to batch visibility");
        }
        ctx.role = rt::ExecutionRole::Verify;
        reqs[0].execution_class = rt::ExecutionClass::SPEC_VERIFY;
        ctx.num_decode_requests = 0u;
        ctx.num_verify_requests = 1u;
        const auto key = [&] { return shelf::execution::tp_segment_graph_key(program, ctx); };
        const auto unspecified = key();
        reqs[1].sequence_length = 2304u;
        const auto first = key();
        ++reqs[1].sequence_length;
        ++reqs[1].prefix_length;
        check(first != unspecified && key() != first,
              "RotG4 graph distinguishes different visible lengths");
        reqs[1].execution_class = rt::ExecutionClass::SPEC_VERIFY;
        ctx.num_verify_requests = 2u;
        ctx.num_prefill_requests = 1u;
        const auto verify = key();
        --ctx.spec.max_visible_tokens;
        check(key() != verify, "tiled verify graph uses batch visibility");
        ++ctx.spec.max_visible_tokens;
        reqs[1].execution_class = rt::ExecutionClass::PREFILL;
        ctx.num_verify_requests = 1u;
        ctx.num_prefill_requests = 2u;
        reqs[1].sequence_length = 2048u;
        check(!resolve().ok(), "incomplete prefill length cannot expose stale scratch");
        reqs[1].sequence_length = 16385u;
        check(!resolve().ok(), "prefill length exceeds batch visibility");
        reqs[1].sequence_length = 0u;
        reqs[1].prefix_length = UINT32_MAX;
        check(!resolve().ok(), "prefill prefix plus row count cannot wrap around");
        reqs[1].prefix_length = 2048u;
        ctx.spec.max_visible_tokens = 0u;
        const auto fallback = resolve();
        check(fallback.ok() && fallback.value() == shelf::execution::PhysicalResolveStatus::NotApplicable &&
                  plan.physical_count == 0u,
              "missing batch visibility disables optimized launches");
    }

    std::printf("\nResults: %d failed\n", failed);
    return failed > 0 ? 1 : 0;
}
