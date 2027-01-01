#include <shelf/kernels/optimized/attention/paged_verify.h>
#include <shelf/kernels/fused/attention/sr_kv.h>
#include <shelf/inference/execution/paged_attention_dispatch.h>
#include <shelf/inference/execution/execution_context.h>
#include <shelf/kernels/correctness/model_dispatch_correctness.h>
#include <shelf/inference/execution/physical_launch.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/selectors/elementwise_selector.h>
#include <shelf/inference/execution/selectors/embedding_selector.h>
#include <shelf/inference/execution/selectors/gdn_conv_selector.h>
#include <shelf/inference/execution/selectors/gdn_recurrence_selector.h>
#include <shelf/inference/execution/selectors/kv_append_selector.h>
#include <shelf/inference/execution/selectors/l2_normalize_selector.h>
#include <shelf/inference/execution/selectors/linear_selector.h>
#include <shelf/inference/execution/selectors/paged_attention_selector.h>
#include <shelf/inference/execution/selectors/rmsnorm_selector.h>
#include <shelf/inference/execution/selectors/rope_selector.h>
#include <shelf/inference/execution/selectors/sampling_selector.h>
#include <shelf/inference/execution/selectors/selector_limits.h>
#include <shelf/kernels/arch/qsa/qsa_sparse.h>
#include <shelf/kernels/arch/qsa/qsa.h>
#include <shelf/quantization/codec/e4m3_detail.h>
#include <shelf/runtime/execution/qsa_mask_policy.h>
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstddef>
#include <cstdio>

namespace shelf::execution {
namespace {

using ::shelf::state::PagedKVPoolBF16View;
using ::shelf::state::PagedKVPoolFP8View;
using ::shelf::state::PagedKVPoolRotG4View;
using ::shelf::state::PagedKVPoolSrKVView;
using ::shelf::runtime::KernelId;

bool qsa_sparse_supported(const PagedAttentionResolvedArgs& args,
                          const HostExecutionContext& ctx) {
    const auto& c = args.common;
    const bool rotg4_ok =
        args.kv_dtype == ::shelf::kernel::KVCacheDType::ROTG4 &&
        ::shelf::kernel::rotg4_format_valid(args.rotg4_format);
    const bool dtype_ok =
        args.kv_dtype == ::shelf::kernel::KVCacheDType::BF16 ||
        args.kv_dtype == ::shelf::kernel::KVCacheDType::FP8_E4M3 || rotg4_ok;
    const bool q_per_kv_ok =
        c.q_heads == c.kv_heads * ::shelf::kernel::kQsaSparseQPerKv ||
        c.q_heads == c.kv_heads * ::shelf::kernel::kQsaSparseQPerKvOct ||
        c.q_heads == c.kv_heads * ::shelf::kernel::kQsaSparseQPerKvWide;
    return dtype_ok &&
           args.output_dtype == ::shelf::runtime::ValueDType::F32 && c.block_mask != nullptr &&
           c.tree_anc_offsets == nullptr &&
           c.head_dim == ::shelf::kernel::kQsaSparseHeadDim &&
           q_per_kv_ok &&
           c.mask_block_shift == 2u && c.page_tokens != 0u &&
           (c.page_tokens % ::shelf::kernel::kQsaSparseBlockTokens) == 0u &&
           ctx.decode_attn_partials != nullptr;
}

constexpr uint32_t kPrefillKernelMinRows = kPagedAttentionPrefillMinRows;
constexpr uint32_t kMaskedPrefillMinRows = 256u;
constexpr uint32_t kQsaSparsePrefillMinTokens = ::shelf::runtime::kQsaSparsePrefillMinTokens;

bool tiled_prefill_supported(const ::shelf::kernel::PagedAttentionCommonArgs& c,
                            ::shelf::kernel::KVCacheDType kv_dtype) {
    if (kv_dtype == ::shelf::kernel::KVCacheDType::SR_KV) {
        return c.tree_anc_offsets == nullptr && c.block_mask == nullptr &&
               (c.head_dim == 128u || c.head_dim == 256u) && c.page_tokens == 16u;
    }
    return c.tree_anc_offsets == nullptr &&
           (c.head_dim == 256u ||
            (c.head_dim == 128u && c.rows >= kPrefillKernelMinRows &&
             (kv_dtype == ::shelf::kernel::KVCacheDType::BF16 ||
              kv_dtype == ::shelf::kernel::KVCacheDType::FP8_E4M3 ||
              kv_dtype == ::shelf::kernel::KVCacheDType::ROTG4)));
}

bool should_use_paged_attention_prefill(uint32_t rows, const HostExecutionContext& ctx) {
    if (rows < kPrefillKernelMinRows) return false;
    if (ctx.staged_request_count != 1u || ctx.num_prefill_requests != 1u) return false;
    const auto& req = ctx.staged_requests[0];
    return req.row_begin == 0u && req.row_count >= rows;
}

}  // namespace

Result<PagedAttentionResolvedArgs> resolve_paged_attention_args_direct(
    const DirectPagedAttentionRequest& req,
    const HostExecutionContext& ctx) {
    if (req.q == nullptr || req.output == nullptr || req.q_features == 0u)
        return Status::invalid_state("paged-attention: invalid q/output", __FILE__, __LINE__);
    if (req.output_dtype != ::shelf::runtime::ValueDType::BF16 &&
        req.output_dtype != ::shelf::runtime::ValueDType::F32)
        return Status::invalid_state("paged-attention: output dtype != BF16/F32", __FILE__, __LINE__);
    if (req.q_row_stride < req.q_features || req.output_row_stride < req.q_features)
        return Status::invalid_state("paged-attention: row_stride < feature_count", __FILE__, __LINE__);
    if (req.head_dim == 0u || req.head_dim > 256u || req.q_features % req.head_dim != 0u)
        return Status::invalid_state("paged-attention: head_dim invalid", __FILE__, __LINE__);
    const uint32_t q_heads = req.q_features / req.head_dim;

    const uint32_t dtype_raw = ctx.model_state.kv_dtype;
    if (dtype_raw > static_cast<uint32_t>(::shelf::kernel::KVCacheDType::SR_KV))
        return Status::invalid_state("paged-attention: unknown KV dtype", __FILE__, __LINE__);
    const ::shelf::kernel::KVCacheDType kv_dtype =
        static_cast<::shelf::kernel::KVCacheDType>(dtype_raw);
    const bool fp8 = kv_dtype == ::shelf::kernel::KVCacheDType::FP8_E4M3;
    const bool rotg4 = kv_dtype == ::shelf::kernel::KVCacheDType::ROTG4;
    const bool sr_kv = kv_dtype == ::shelf::kernel::KVCacheDType::SR_KV;

    uint32_t page_tokens = 0, num_pages = 0, num_layers = 0, kv_heads = 0, pool_head_dim = 0;
    uint32_t ept = 0, epp = 0, epl = 0;
    PagedAttentionResolvedArgs out_args;
    out_args.kv_dtype = kv_dtype;
    out_args.output_dtype = req.output_dtype;
    out_args.qsa_top_k = req.qsa_top_k;

    if (sr_kv) {
        const PagedKVPoolSrKVView& kv = ctx.model_state.kv_sr_kv;
        if (kv.k_pool == nullptr || kv.v_pool == nullptr)
            return Status::invalid_state("paged-attention: SR-KV pool null", __FILE__, __LINE__);
        page_tokens = kv.page_tokens; num_pages = kv.num_pages;
        num_layers = kv.num_attention_layers; kv_heads = kv.kv_heads; pool_head_dim = kv.head_dim;
        ept = kv.kv_heads * kv.head_dim;
        epp = kv.page_tokens * ept;
        epl = kv.num_pages * epp;
        out_args.k_sr_kv_pool = kv.k_pool; out_args.v_sr_kv_pool = kv.v_pool;
        out_args.k_sr_kv_sink_pool = kv.k_sink_pool;
        out_args.v_sr_kv_sink_pool = kv.v_sink_pool;
        out_args.sr_kv_page_sink_ids = kv.page_sink_ids;
        out_args.sr_kv_stats_pool = kv.stats_pool;
        out_args.sr_kv_stats_state = kv.stats_state;
        out_args.sr_kv_sink_slots = kv.sink_slots;
        out_args.sr_kv_sink_slot_tokens = kv.sink_slot_tokens;
        out_args.sr_kv_format = kv.format;
    } else if (rotg4) {
        const PagedKVPoolRotG4View& kv = ctx.model_state.kv_rotg4;
        if (kv.k_pool == nullptr || kv.v_pool == nullptr)
            return Status::invalid_state("paged-attention: RotG4 pool null", __FILE__, __LINE__);
        page_tokens = kv.page_tokens; num_pages = kv.num_pages;
        num_layers = kv.num_attention_layers; kv_heads = kv.kv_heads; pool_head_dim = kv.head_dim;
        ept = kv.kv_heads * kv.head_dim;
        epp = kv.page_tokens * ept;
        epl = kv.num_pages * epp;
        out_args.k_rotg4_pool = kv.k_pool; out_args.v_rotg4_pool = kv.v_pool;
        out_args.k_rotg4_host_pool = kv.k_host_pool; out_args.v_rotg4_host_pool = kv.v_host_pool;
        out_args.rotg4_vram_num_pages = kv.vram_num_pages != 0u ? kv.vram_num_pages : kv.num_pages;
        out_args.rotg4_host_num_pages = kv.host_num_pages;
        out_args.k_rotg4_sink_pool = kv.k_sink_pool;
        out_args.v_rotg4_sink_pool = kv.v_sink_pool;
        out_args.rotg4_page_sink_ids = kv.page_sink_ids;
        out_args.rotg4_sink_slots = kv.sink_slots;
        out_args.rotg4_sink_slot_tokens = kv.sink_slot_tokens;
        out_args.rotg4_format = kv.format;
        out_args.rotg4_source_layer = req.layer;
    } else if (fp8) {
        const PagedKVPoolFP8View& kv = ctx.model_state.kv_fp8;
        if (kv.k_pool == nullptr || kv.v_pool == nullptr ||
            kv.k_scale_pool == nullptr || kv.v_scale_pool == nullptr)
            return Status::invalid_state("paged-attention: fp8 pool null", __FILE__, __LINE__);
        page_tokens = kv.page_tokens; num_pages = kv.num_pages;
        num_layers = kv.num_attention_layers; kv_heads = kv.kv_heads; pool_head_dim = kv.head_dim;
        ept = kv.elems_per_token; epp = kv.elems_per_page; epl = kv.elems_per_layer;
        out_args.k_fp8_pool = kv.k_pool; out_args.v_fp8_pool = kv.v_pool;
        out_args.k_scale_pool = kv.k_scale_pool; out_args.v_scale_pool = kv.v_scale_pool;
    } else {
        const PagedKVPoolBF16View& kv = ctx.model_state.kv_bf16;
        if (kv.k_pool == nullptr || kv.v_pool == nullptr)
            return Status::invalid_state("paged-attention: bf16 pool null", __FILE__, __LINE__);
        page_tokens = kv.page_tokens; num_pages = kv.num_pages;
        num_layers = kv.num_attention_layers; kv_heads = kv.kv_heads; pool_head_dim = kv.head_dim;
        ept = kv.elems_per_token; epp = kv.elems_per_page; epl = kv.elems_per_layer;
        out_args.k_bf16_pool = kv.k_pool; out_args.v_bf16_pool = kv.v_pool;
    }

    if (page_tokens == 0u || num_pages == 0u || num_layers == 0u || kv_heads == 0u || pool_head_dim == 0u)
        return Status::invalid_state("paged-attention: pool geometry invalid", __FILE__, __LINE__);
    if (req.layer >= num_layers)
        return Status::invalid_state("paged-attention: layer out of range", __FILE__, __LINE__);
    if (pool_head_dim != req.head_dim)
        return Status::invalid_state("paged-attention: pool head_dim != group_size", __FILE__, __LINE__);
    if (q_heads % kv_heads != 0u)
        return Status::invalid_state("paged-attention: q_heads % kv_heads != 0", __FILE__, __LINE__);

    const uint64_t exp_ept = static_cast<uint64_t>(kv_heads) * req.head_dim;
    const uint64_t exp_epp = static_cast<uint64_t>(page_tokens) * exp_ept;
    const uint64_t exp_epl = static_cast<uint64_t>(num_pages) * exp_epp;
    if (static_cast<uint64_t>(ept) != exp_ept || static_cast<uint64_t>(epp) != exp_epp ||
        static_cast<uint64_t>(epl) != exp_epl)
        return Status::invalid_state("paged-attention: pool stride inconsistent", __FILE__, __LINE__);
    if (exp_ept > UINT32_MAX || exp_epp > UINT32_MAX || exp_epl > UINT32_MAX)
        return Status::invalid_state("paged-attention: pool exceeds uint32", __FILE__, __LINE__);

    const uint32_t rows = ctx.actual_rows;
    if (rows > 0u) {
        if (ctx.row_sequence_slots == nullptr || ctx.row_positions == nullptr)
            return Status::invalid_state("paged-attention: row metadata null", __FILE__, __LINE__);
    }
    const auto& bt = ctx.model_state.block_table;
    if (bt.block_tables == nullptr || bt.max_sequences == 0u || bt.block_table_stride == 0u)
        return Status::invalid_state("paged-attention: block table invalid", __FILE__, __LINE__);

    const uint64_t capacity = static_cast<uint64_t>(bt.block_table_stride) * page_tokens;
    if (static_cast<uint64_t>(ctx.spec.max_visible_tokens) > capacity)
        return Status::invalid_state("paged-attention: max_visible > capacity", __FILE__, __LINE__);

    auto& c = out_args.common;
    c.q = req.q;
    c.output = req.output;
    c.output_dtype = (req.output_dtype == ::shelf::runtime::ValueDType::F32)
        ? ::shelf::kernel::PagedAttentionOutputDType::F32
        : ::shelf::kernel::PagedAttentionOutputDType::BF16;
    c.q_row_stride = req.q_row_stride;
    c.output_row_stride = req.output_row_stride;
    c.row_sequence_slots = ctx.row_sequence_slots;
    c.row_positions = ctx.row_positions;
    c.tree_anc_offsets = ctx.spec.tree_anc_offsets;
    c.tree_anc_positions = ctx.spec.tree_anc_positions;
    c.tree_committed_end = ctx.spec.tree_committed_end;
    c.tree_committed_end_rows = ctx.spec.tree_committed_end_rows;
    if ((c.tree_anc_offsets == nullptr) != (c.tree_anc_positions == nullptr))
        return Status::invalid_state("paged-attention: tree visibility pair mismatch",
                                     __FILE__, __LINE__);
    if (c.tree_anc_offsets != nullptr &&
        static_cast<uint64_t>(c.tree_committed_end) > capacity)
        return Status::invalid_state("paged-attention: tree committed > capacity",
                                     __FILE__, __LINE__);
    c.block_tables = bt.block_tables;
    c.block_table_stride = bt.block_table_stride;
    c.max_sequences = bt.max_sequences;
    c.rows = rows;
    c.layer = req.layer;
    c.page_tokens = page_tokens;
    c.num_pages = num_pages;
    c.num_attention_layers = num_layers;
    c.q_heads = q_heads;
    c.kv_heads = kv_heads;
    c.head_dim = req.head_dim;
    c.elems_per_token = ept;
    c.elems_per_page = epp;
    c.elems_per_layer = epl;
    c.scale = req.scale;
    c.sliding_window = req.sliding_window;
    if (req.block_mask != nullptr && !ctx.block_mask_all_ones) {
        if (req.mask_feature_bytes == 0u || req.mask_row_stride < req.mask_feature_bytes)
            return Status::invalid_state("paged-attention: block mask contract invalid",
                                         __FILE__, __LINE__);
        if (req.mask_block_size == 0u || (req.mask_block_size & (req.mask_block_size - 1u)) != 0u)
            return Status::invalid_state(
                "paged-attention: block mask size is not a power of two", __FILE__,
                __LINE__);
        uint32_t shift = 0u;
        while ((1u << shift) < req.mask_block_size) ++shift;
        c.block_mask = req.block_mask;
        c.mask_stride = req.mask_row_stride;
        c.mask_blocks = req.mask_feature_bytes * 8u;
        c.mask_block_shift = shift;
        const bool mask_covers_visible =
            static_cast<uint64_t>(ctx.spec.max_visible_tokens) <=
            (static_cast<uint64_t>(c.mask_blocks) << shift);
        out_args.mask_covers_visible = mask_covers_visible;
        if (!mask_covers_visible) {
            const bool qsa_dense_ready =
                ctx.qsa_dense_blocks != nullptr && ctx.qsa_dense_counts != nullptr &&
                ctx.qsa_dense_mask_ptr == c.block_mask && ctx.qsa_dense_row_stride != 0u &&
                ctx.qsa_dense_rows >= rows;
            if (out_args.qsa_top_k == 0u || !qsa_dense_ready) {
                return Status::invalid_state(
                    "paged-attention: block mask does not cover max visible tokens",
                    __FILE__, __LINE__);
            }
        }
    }
    return out_args;
}

bool split_capability(const PagedAttentionResolvedArgs& args) {
    const uint32_t q_per_kv = args.common.q_heads / args.common.kv_heads;
    return args.kv_dtype == ::shelf::kernel::KVCacheDType::FP8_E4M3
        ? ::shelf::kernel::paged_attention_fp8_split_supports(q_per_kv, args.common.head_dim)
        : ::shelf::kernel::paged_attention_bf16_split_supports(q_per_kv, args.common.head_dim);
}

PagedAttentionPlan plan_paged_attention(
    const PagedAttentionResolvedArgs& args,
    const HostExecutionContext& ctx,
    bool use_prefill) {
    PagedAttentionPlan plan;
    if (args.common.rows == 0u)
        return plan;
    PagedAttentionSelectorInput si;
    si.kv_dtype = args.kv_dtype;
    si.output_dtype = args.output_dtype;
    si.rows = args.common.rows;
    si.q_heads = args.common.q_heads;
    si.kv_heads = args.common.kv_heads;
    si.head_dim = args.common.head_dim;
    si.page_tokens = args.common.page_tokens;
    si.max_visible_tokens = ctx.spec.max_visible_tokens;
    if (select_paged_attention_implementation(si) != PagedAttentionImplementation::Optimized)
        return plan;
    plan.optimized = true;
    plan.use_prefill = use_prefill && tiled_prefill_supported(args.common, args.kv_dtype);
    const uint32_t split_rows = ctx.attention_tuning_rows != 0u
        ? ctx.attention_tuning_rows
        : (ctx.splitk_tuning_rows != 0u ? ctx.splitk_tuning_rows
                                        : args.common.rows);
    // A batch whose visible blocks all fit the select budget keeps every block, so the
    // mask costs a selection without changing the result. Run the dense attention instead
    // and let the select skip its score/top-k work.
    const bool within_qsa_budget =
        args.qsa_top_k != 0u && ctx.spec.max_visible_tokens != 0u &&
        (ctx.spec.max_visible_tokens + ::shelf::kernel::kQsaSparseBlockTokens - 1u) /
                ::shelf::kernel::kQsaSparseBlockTokens <=
            args.qsa_top_k;
    plan.mask_all_visible = within_qsa_budget && args.common.block_mask != nullptr;
    // The tiled prefill kernel consumes the block mask directly (page bitmap + per-row
    // token visibility) and runs WMMA. It wins while the selected blocks are dense in the
    // visible range; with the model's fixed 512-block budget the density drops as the
    // context grows and the scattered 4-token blocks leave WMMA lanes idle (measured at
    // 65K: 21.7 s vs the sparse kernel's 12.9 s for the same prefill). Keep WMMA below the
    // measured density crossover and the sparse kernel above it. Keep the density crossover fixed at kQsaSparsePrefillMinTokens.
    const bool tiled_masked_prefill =
        plan.use_prefill && args.common.block_mask != nullptr &&
        args.mask_covers_visible &&
        args.common.rows >= kMaskedPrefillMinRows &&
        ctx.spec.max_visible_tokens < kQsaSparsePrefillMinTokens;
    // A masked prefill chunk below the tiled kernel's row floor cannot use the dense decode
    // path (it would ignore the mask), so the sparse kernel handles it.
    const bool masked_prefill_small =
        plan.use_prefill && args.common.block_mask != nullptr &&
        args.common.rows < kMaskedPrefillMinRows;
    if (qsa_sparse_supported(args, ctx) && !within_qsa_budget && !tiled_masked_prefill &&
        (masked_prefill_small || !plan.use_prefill ||
         ctx.spec.max_visible_tokens >= kQsaSparsePrefillMinTokens)) {
        plan.qsa_sparse = true;
        plan.splits = ::shelf::kernel::qsa_sparse_splits(
            split_rows, args.common.kv_heads, ctx.decode_attn_partial_bytes,
            args.common.q_heads / args.common.kv_heads);
        return plan;
    }
    if (plan.use_prefill &&
        args.kv_dtype == ::shelf::kernel::KVCacheDType::ROTG4) {
        const uint64_t capacity = static_cast<uint64_t>(
            args.common.block_table_stride) * args.common.page_tokens;
        const uint64_t visible = ctx.spec.max_visible_tokens != 0u
            ? ctx.spec.max_visible_tokens : capacity;
        plan.prefill_kv_blocks = static_cast<uint32_t>(
            (visible + ::shelf::kernel::kRotG4PrefillKvBlockTokens - 1u) /
            ::shelf::kernel::kRotG4PrefillKvBlockTokens);
    }
    if (args.common.block_mask != nullptr &&
        args.common.rows < kMaskedPrefillMinRows) {
        plan.use_prefill = false;
        plan.splits = 1u;
        return plan;
    }
    const auto& c = args.common;
    const uint32_t eff_visible =
        (args.common.sliding_window != 0u && ctx.spec.max_visible_tokens > args.common.sliding_window)
            ? args.common.sliding_window
            : ctx.spec.max_visible_tokens;
    const uint32_t verify_min_vis = c.head_dim == 128u ? 128u : kPagedAttentionSplitMinVisible;
    if (!plan.use_prefill && ctx.num_requests == 1u && ctx.num_verify_requests == 1u &&
        args.kv_dtype != ::shelf::kernel::KVCacheDType::SR_KV &&
        ::shelf::kernel::paged_verify_geometry(c) &&
        eff_visible >= verify_min_vis &&
        ctx.decode_attn_partials != nullptr) {
        uint32_t splits = ::shelf::kernel::kPagedVerifySplits;
        if (c.head_dim == 128u) {
            splits = (eff_visible >= 32768u && c.rows <= 8u) ? 128u
                   : (eff_visible >= 16384u ? 64u
                   : (eff_visible >= 4096u ? 32u : (eff_visible >= 1024u ? 16u : 8u)));
        }
        while (splits >= 4u) {
            if (::shelf::kernel::paged_verify_workspace_bytes(
                    c.rows, c.q_heads, splits, args.kv_dtype, c.head_dim) <=
                ctx.decode_attn_partial_bytes) {
                plan.verify_tile = true;
                plan.splits = splits;
                return plan;
            }
            if (c.head_dim != 128u) break;
            splits >>= 1u;
        }
    }
    if (!plan.use_prefill
        && (args.kv_dtype == ::shelf::kernel::KVCacheDType::ROTG4 ||
            args.kv_dtype == ::shelf::kernel::KVCacheDType::SR_KV)
        && ctx.decode_attn_partials != nullptr
        && args.common.q_heads % args.common.kv_heads == 0u) {
        const uint32_t q_per_kv = args.common.q_heads / args.common.kv_heads;
        uint32_t s = 16u;
        if (args.common.head_dim == 128u) {
            const bool multi_row = split_rows >= 4u;
            if (eff_visible >= 32768u) {
                s = multi_row ? 64u : 128u;
            } else if (eff_visible >= 8192u) {
                s = multi_row ? 32u : 64u;
            } else if (eff_visible >= 1536u) {
                s = multi_row ? 16u : 32u;
            } else if (eff_visible >= 256u) {
                s = multi_row ? 8u : 16u;
            } else {
                s = 8u;
            }
        } else {
            s = (eff_visible >= 16384u) ? 64u
              : (eff_visible >= 4096u ? 32u : 16u);
        }
        const uint32_t partial_head = args.common.head_dim == 128u
            ? 128u
            : ::shelf::kernel::kPagedAttentionHeadLimit;
        while (s > 1u) {
            const uint64_t need =
                static_cast<uint64_t>(split_rows) * args.common.kv_heads * s
                * q_per_kv * (2u + partial_head) * 4u;
            if (need <= ctx.decode_attn_partial_bytes) {
                plan.splits = s;
                return plan;
            }
            s >>= 1u;
        }
    }
    if (!plan.use_prefill
        && args.common.tree_anc_offsets == nullptr
        && ctx.decode_attn_partials != nullptr
        && args.common.q_heads % args.common.kv_heads == 0u
        && split_capability(args)) {
        const uint32_t q_per_kv = args.common.q_heads / args.common.kv_heads;
        const bool d128_q16 = args.common.head_dim == 128u && q_per_kv == 16u;
        if (d128_q16 && eff_visible >= 128u) {
            const bool multi_row = split_rows >= 4u;
            uint32_t s = 4u;
            if (eff_visible >= 32768u) {
                s = multi_row ? 64u : 128u;
            } else if (eff_visible >= 8192u) {
                s = multi_row ? 32u : 64u;
            } else if (eff_visible >= 1536u) {
                s = multi_row ? 16u : 32u;
            } else if (eff_visible >= 512u) {
                s = multi_row ? 8u : 16u;
            } else {
                s = 8u;
            }
            while (s >= 2u) {
                const uint64_t need =
                    static_cast<uint64_t>(split_rows) * args.common.kv_heads * s *
                    q_per_kv * (2u + 128u) * 4u;
                if (need <= ctx.decode_attn_partial_bytes) {
                    plan.splits = s;
                    return plan;
                }
                s >>= 1u;
            }
        } else if (eff_visible >= kPagedAttentionSplitMinVisible &&
                   args.common.head_dim == ::shelf::kernel::kPagedAttentionHeadLimit) {
            const uint32_t s = 16u;
            const uint64_t need =
                static_cast<uint64_t>(split_rows) * args.common.kv_heads * s
                * q_per_kv * (2u + ::shelf::kernel::kPagedAttentionHeadLimit) * 4u;
            if (need <= ctx.decode_attn_partial_bytes)
                plan.splits = s;
        }
    }
    return plan;
}

namespace {

uint32_t paged_attention_output_element_bytes(
    ::shelf::kernel::PagedAttentionOutputDType dtype) {
    return dtype == ::shelf::kernel::PagedAttentionOutputDType::F32 ? 4u : 2u;
}

::shelf::kernel::PagedAttentionCommonArgs offset_paged_attention_rows(
    const ::shelf::kernel::PagedAttentionCommonArgs& base, uint32_t row_begin,
    uint32_t rows) {
    ::shelf::kernel::PagedAttentionCommonArgs region = base;
    region.q = base.q + static_cast<uint64_t>(row_begin) * base.q_row_stride;
    if (base.output != nullptr) {
        region.output = static_cast<unsigned char*>(base.output) +
                        static_cast<uint64_t>(row_begin) *
                            base.output_row_stride *
                            paged_attention_output_element_bytes(base.output_dtype);
    }
    if (base.row_sequence_slots != nullptr)
        region.row_sequence_slots = base.row_sequence_slots + row_begin;
    if (base.row_positions != nullptr)
        region.row_positions = base.row_positions + row_begin;
    if (base.tree_anc_offsets != nullptr)
        region.tree_anc_offsets = base.tree_anc_offsets + row_begin;
    if (base.tree_committed_end_rows != nullptr)
        region.tree_committed_end_rows = base.tree_committed_end_rows + row_begin;
    if (base.block_mask != nullptr)
        region.block_mask = base.block_mask +
                            static_cast<uint64_t>(row_begin) * base.mask_stride;
    region.rows = rows;
    return region;
}

void fill_decode_pools(const PagedAttentionResolvedArgs& a,
                       PhysicalPagedAttentionKernel& k) {
    switch (a.kv_dtype) {
        case ::shelf::kernel::KVCacheDType::BF16:
            k.k_pool = reinterpret_cast<uint64_t>(a.k_bf16_pool);
            k.v_pool = reinterpret_cast<uint64_t>(a.v_bf16_pool);
            break;
        case ::shelf::kernel::KVCacheDType::FP8_E4M3:
            k.k_pool = reinterpret_cast<uint64_t>(a.k_fp8_pool);
            k.v_pool = reinterpret_cast<uint64_t>(a.v_fp8_pool);
            k.k_scale_pool = reinterpret_cast<uint64_t>(a.k_scale_pool);
            k.v_scale_pool = reinterpret_cast<uint64_t>(a.v_scale_pool);
            break;
        case ::shelf::kernel::KVCacheDType::ROTG4:
            break;
        default:
            break;
    }
    switch (a.kv_dtype) {
        case ::shelf::kernel::KVCacheDType::BF16:
            k.variant = a.common.head_dim == ::shelf::kernel::kPagedAttentionHeadLimit
                            ? PhysicalPagedAttentionVariant::Bf16FullHead
                            : PhysicalPagedAttentionVariant::Bf16PartialHead;
            break;
        case ::shelf::kernel::KVCacheDType::FP8_E4M3:
            k.variant = PhysicalPagedAttentionVariant::Fp8E4M3;
            break;
        case ::shelf::kernel::KVCacheDType::ROTG4:
            k.variant = a.common.head_dim == ::shelf::kernel::kPagedAttentionHeadLimit
                            ? PhysicalPagedAttentionVariant::Bf16FullHead
                            : PhysicalPagedAttentionVariant::Bf16PartialHead;
            break;
        case ::shelf::kernel::KVCacheDType::SR_KV:
            k.variant = PhysicalPagedAttentionVariant::SrKvPrefill;
            k.k_pool = reinterpret_cast<uint64_t>(a.k_sr_kv_pool);
            k.v_pool = reinterpret_cast<uint64_t>(a.v_sr_kv_pool);
            k.k_extra_pool = reinterpret_cast<uint64_t>(a.k_sr_kv_sink_pool);
            k.v_extra_pool = reinterpret_cast<uint64_t>(a.v_sr_kv_sink_pool);
            k.page_sink_ids = reinterpret_cast<uint64_t>(a.sr_kv_page_sink_ids);
            k.sr_kv_stats_pool = reinterpret_cast<uint64_t>(a.sr_kv_stats_pool);
            k.sr_kv_stats_state = reinterpret_cast<uint64_t>(a.sr_kv_stats_state);
            k.sink_slots = a.sr_kv_sink_slots;
            k.sink_slot_tokens = a.sr_kv_sink_slot_tokens;
            k.sr_kv_format = a.sr_kv_format;
            break;
        default:
            k.variant = PhysicalPagedAttentionVariant::Unsupported;
            break;
    }
}

void fill_prefill_pools(const PagedAttentionResolvedArgs& a,
                        PhysicalPagedAttentionKernel& k) {
    switch (a.kv_dtype) {
        case ::shelf::kernel::KVCacheDType::BF16:
            k.variant = PhysicalPagedAttentionVariant::Bf16Prefill;
            k.k_pool = reinterpret_cast<uint64_t>(a.k_bf16_pool);
            k.v_pool = reinterpret_cast<uint64_t>(a.v_bf16_pool);
            break;
        case ::shelf::kernel::KVCacheDType::FP8_E4M3:
            k.variant = PhysicalPagedAttentionVariant::Fp8E4M3Prefill;
            k.k_pool = reinterpret_cast<uint64_t>(a.k_fp8_pool);
            k.v_pool = reinterpret_cast<uint64_t>(a.v_fp8_pool);
            k.k_scale_pool = reinterpret_cast<uint64_t>(a.k_scale_pool);
            k.v_scale_pool = reinterpret_cast<uint64_t>(a.v_scale_pool);
            break;
        case ::shelf::kernel::KVCacheDType::ROTG4:
            k.variant = PhysicalPagedAttentionVariant::RotG4Prefill;
            k.common.layer = a.rotg4_source_layer;
            k.k_pool = reinterpret_cast<uint64_t>(a.k_rotg4_pool);
            k.v_pool = reinterpret_cast<uint64_t>(a.v_rotg4_pool);
            k.k_host_pool = reinterpret_cast<uint64_t>(a.k_rotg4_host_pool);
            k.v_host_pool = reinterpret_cast<uint64_t>(a.v_rotg4_host_pool);
            k.vram_num_pages = a.rotg4_vram_num_pages;
            k.host_num_pages = a.rotg4_host_num_pages;
            k.k_extra_pool = reinterpret_cast<uint64_t>(a.k_rotg4_sink_pool);
            k.v_extra_pool = reinterpret_cast<uint64_t>(a.v_rotg4_sink_pool);
            k.page_sink_ids = reinterpret_cast<uint64_t>(a.rotg4_page_sink_ids);
            k.sink_slots = a.rotg4_sink_slots;
            k.sink_slot_tokens = a.rotg4_sink_slot_tokens;
            k.rotg4_format = a.rotg4_format;
            break;
        case ::shelf::kernel::KVCacheDType::SR_KV:
            k.variant = PhysicalPagedAttentionVariant::SrKvPrefill;
            k.k_pool = reinterpret_cast<uint64_t>(a.k_sr_kv_pool);
            k.v_pool = reinterpret_cast<uint64_t>(a.v_sr_kv_pool);
            k.k_extra_pool = reinterpret_cast<uint64_t>(a.k_sr_kv_sink_pool);
            k.v_extra_pool = reinterpret_cast<uint64_t>(a.v_sr_kv_sink_pool);
            k.page_sink_ids = reinterpret_cast<uint64_t>(a.sr_kv_page_sink_ids);
            k.sr_kv_stats_pool = reinterpret_cast<uint64_t>(a.sr_kv_stats_pool);
            k.sr_kv_stats_state = reinterpret_cast<uint64_t>(a.sr_kv_stats_state);
            k.sink_slots = a.sr_kv_sink_slots;
            k.sink_slot_tokens = a.sr_kv_sink_slot_tokens;
            k.sr_kv_format = a.sr_kv_format;
            break;
        default:
            k.variant = PhysicalPagedAttentionVariant::Unsupported;
            break;
    }
}

PhysicalResolveStatus append_decode_region(
    const PagedAttentionResolvedArgs& a,
    const ::shelf::kernel::PagedAttentionCommonArgs& region,
    const HostExecutionContext& ctx, PhysicalPagedAttentionPlan& out, uint32_t splits) {
    if (a.kv_dtype != ::shelf::kernel::KVCacheDType::ROTG4 &&
        splits > 1u && region.tree_anc_offsets != nullptr)
        splits = 1u;

    if (a.kv_dtype == ::shelf::kernel::KVCacheDType::SR_KV) {
        const uint64_t per_split_bytes = static_cast<uint64_t>(region.rows) * region.q_heads *
            (2u + region.head_dim) * sizeof(float);
        if (ctx.decode_attn_partials == nullptr || per_split_bytes == 0u ||
            per_split_bytes > ctx.decode_attn_partial_bytes ||
            out.physical_count + 2u > kPhysicalPagedAttentionMaxKernels)
            return PhysicalResolveStatus::NotApplicable;
        splits = static_cast<uint32_t>(
            std::min<uint64_t>(splits, ctx.decode_attn_partial_bytes / per_split_bytes));
        const uint32_t q_per_kv = region.q_heads / region.kv_heads;
        PhysicalPagedAttentionKernel& split = out.kernels[out.physical_count++];
        split.variant = PhysicalPagedAttentionVariant::SrKvSplit;
        split.common = region;
        split.k_pool = reinterpret_cast<uint64_t>(a.k_sr_kv_pool);
        split.v_pool = reinterpret_cast<uint64_t>(a.v_sr_kv_pool);
        split.k_extra_pool = reinterpret_cast<uint64_t>(a.k_sr_kv_sink_pool);
        split.v_extra_pool = reinterpret_cast<uint64_t>(a.v_sr_kv_sink_pool);
        split.page_sink_ids = reinterpret_cast<uint64_t>(a.sr_kv_page_sink_ids);
        split.sr_kv_stats_pool = reinterpret_cast<uint64_t>(a.sr_kv_stats_pool);
        split.sr_kv_stats_state = reinterpret_cast<uint64_t>(a.sr_kv_stats_state);
        split.sink_slots = a.sr_kv_sink_slots;
        split.sink_slot_tokens = a.sr_kv_sink_slot_tokens;
        split.partials = reinterpret_cast<uint64_t>(ctx.decode_attn_partials);
        split.splits = splits;
        split.q_per_kv = q_per_kv;
        split.sr_kv_format = a.sr_kv_format;
        split.grid = region.rows * region.kv_heads * splits;
        split.workgroup = 128u;
        PhysicalPagedAttentionKernel& reduce = out.kernels[out.physical_count++];
        reduce.variant = PhysicalPagedAttentionVariant::SrKvReduce;
        reduce.common = region;
        reduce.page_sink_ids = reinterpret_cast<uint64_t>(a.sr_kv_page_sink_ids);
        reduce.sr_kv_stats_pool = reinterpret_cast<uint64_t>(a.sr_kv_stats_pool);
        reduce.sr_kv_stats_state = reinterpret_cast<uint64_t>(a.sr_kv_stats_state);
        reduce.sink_slots = a.sr_kv_sink_slots;
        reduce.sink_slot_tokens = a.sr_kv_sink_slot_tokens;
        reduce.partials = reinterpret_cast<uint64_t>(ctx.decode_attn_partials);
        reduce.splits = splits;
        reduce.q_per_kv = q_per_kv;
        reduce.sr_kv_format = a.sr_kv_format;
        reduce.grid = region.rows * region.q_heads;
        reduce.workgroup = region.head_dim;
        return PhysicalResolveStatus::Applicable;
    }

    if (a.kv_dtype == ::shelf::kernel::KVCacheDType::ROTG4) {
        const uint64_t per_split_bytes = static_cast<uint64_t>(region.rows) * region.q_heads *
            (2u + region.head_dim) * sizeof(float);
        if (ctx.decode_attn_partials == nullptr || per_split_bytes == 0u ||
            per_split_bytes > ctx.decode_attn_partial_bytes ||
            out.physical_count + 2u > kPhysicalPagedAttentionMaxKernels)
            return PhysicalResolveStatus::NotApplicable;
        splits = static_cast<uint32_t>(
            std::min<uint64_t>(splits, ctx.decode_attn_partial_bytes / per_split_bytes));
        const uint32_t q_per_kv = region.q_heads / region.kv_heads;
        PhysicalPagedAttentionKernel& split = out.kernels[out.physical_count++];
        split.variant = region.block_mask ? PhysicalPagedAttentionVariant::QsaSparseRotG4
                                          : PhysicalPagedAttentionVariant::RotG4Split;
        split.common = region;
        split.common.layer = a.rotg4_source_layer;
        split.k_pool = reinterpret_cast<uint64_t>(a.k_rotg4_pool);
        split.v_pool = reinterpret_cast<uint64_t>(a.v_rotg4_pool);
        split.k_host_pool = reinterpret_cast<uint64_t>(a.k_rotg4_host_pool);
        split.v_host_pool = reinterpret_cast<uint64_t>(a.v_rotg4_host_pool);
        split.vram_num_pages = a.rotg4_vram_num_pages;
        split.host_num_pages = a.rotg4_host_num_pages;
        split.k_extra_pool = reinterpret_cast<uint64_t>(a.k_rotg4_sink_pool);
        split.v_extra_pool = reinterpret_cast<uint64_t>(a.v_rotg4_sink_pool);
        split.page_sink_ids = reinterpret_cast<uint64_t>(a.rotg4_page_sink_ids);
        split.sink_slots = a.rotg4_sink_slots;
        split.sink_slot_tokens = a.rotg4_sink_slot_tokens;
        split.partials = reinterpret_cast<uint64_t>(ctx.decode_attn_partials);
        split.splits = splits;
        split.q_per_kv = q_per_kv;
        split.rotg4_format = a.rotg4_format;
        split.grid = region.rows * region.kv_heads * splits;
        split.workgroup = 128u;
        PhysicalPagedAttentionKernel& reduce = out.kernels[out.physical_count++];
        reduce.variant = PhysicalPagedAttentionVariant::RotG4Reduce;
        reduce.common = region;
        reduce.partials = reinterpret_cast<uint64_t>(ctx.decode_attn_partials);
        reduce.splits = splits;
        reduce.q_per_kv = q_per_kv;
        reduce.rotg4_format = a.rotg4_format;
        reduce.grid = region.rows * region.q_heads;
        reduce.workgroup = region.head_dim == 128u ? 128u : 256u;
        return PhysicalResolveStatus::Applicable;
    }

    if (splits <= 1u) {
        if (out.physical_count >= kPhysicalPagedAttentionMaxKernels)
            return PhysicalResolveStatus::NotApplicable;
        PhysicalPagedAttentionKernel& k = out.kernels[out.physical_count++];
        k.common = region;
        k.grid = region.rows * region.q_heads;
        k.workgroup = ::shelf::kernel::kPagedAttentionBlock;
        fill_decode_pools(a, k);
        if (k.variant == PhysicalPagedAttentionVariant::Unsupported)
            return PhysicalResolveStatus::NotApplicable;
        return PhysicalResolveStatus::Applicable;
    }

    if (out.physical_count + 2u > kPhysicalPagedAttentionMaxKernels)
        return PhysicalResolveStatus::NotApplicable;
    const uint32_t q_per_kv = a.common.q_heads / a.common.kv_heads;
    const bool full_head =
        a.common.head_dim == ::shelf::kernel::kPagedAttentionHeadLimit;
    const uint32_t qh_per_wg =
        ::shelf::kernel::paged_attention_split_reduce_qh_per_wg();

    PhysicalPagedAttentionKernel& split = out.kernels[out.physical_count++];
    split.common = region;
    split.partials = reinterpret_cast<uint64_t>(ctx.decode_attn_partials);
    split.splits = splits;
    split.q_per_kv = q_per_kv;
    split.grid = region.rows * region.kv_heads * splits;
    split.workgroup = ::shelf::kernel::kPagedAttentionSplitBlock;
    {
        split.variant = (q_per_kv == 4u && full_head)
                            ? (a.kv_dtype == ::shelf::kernel::KVCacheDType::FP8_E4M3
                                   ? PhysicalPagedAttentionVariant::Fp8SplitQ4Full
                                   : PhysicalPagedAttentionVariant::Bf16SplitQ4Full)
                            : (a.kv_dtype == ::shelf::kernel::KVCacheDType::FP8_E4M3
                                   ? PhysicalPagedAttentionVariant::Fp8SplitOther
                                   : PhysicalPagedAttentionVariant::Bf16SplitOther);
        if (a.kv_dtype == ::shelf::kernel::KVCacheDType::FP8_E4M3) {
            split.k_pool = reinterpret_cast<uint64_t>(a.k_fp8_pool);
            split.v_pool = reinterpret_cast<uint64_t>(a.v_fp8_pool);
            split.k_scale_pool = reinterpret_cast<uint64_t>(a.k_scale_pool);
            split.v_scale_pool = reinterpret_cast<uint64_t>(a.v_scale_pool);
        } else {
            split.k_pool = reinterpret_cast<uint64_t>(a.k_bf16_pool);
            split.v_pool = reinterpret_cast<uint64_t>(a.v_bf16_pool);
        }
    }

    PhysicalPagedAttentionKernel& reduce = out.kernels[out.physical_count++];
    reduce.common = region;
    reduce.partials = reinterpret_cast<uint64_t>(ctx.decode_attn_partials);
    reduce.splits = splits;
    reduce.q_per_kv = q_per_kv;
    reduce.qh_per_wg = qh_per_wg;
    reduce.workgroup = ::shelf::kernel::kPagedAttentionSplitBlock;
    if (q_per_kv != 4u || !full_head) {
        reduce.variant = PhysicalPagedAttentionVariant::Bf16ReduceOther;
        reduce.grid = (a.common.head_dim == 128u && q_per_kv == 16u)
                          ? (region.rows * region.q_heads)
                          : (region.rows * region.kv_heads);
    } else if (qh_per_wg < q_per_kv && q_per_kv % qh_per_wg == 0u) {
        if (qh_per_wg == 1u) {
            reduce.variant = PhysicalPagedAttentionVariant::Bf16ReduceQ4FullQh1;
        } else if (qh_per_wg == 2u) {
            reduce.variant = PhysicalPagedAttentionVariant::Bf16ReduceQ4FullQh2;
        } else {
            reduce.variant = PhysicalPagedAttentionVariant::Bf16ReduceOther;
        }
        reduce.grid = region.rows * region.kv_heads * (q_per_kv / qh_per_wg);
    } else {
        reduce.variant = PhysicalPagedAttentionVariant::Bf16ReduceQ4FullBase;
        reduce.grid = region.rows * region.kv_heads;
    }
    return PhysicalResolveStatus::Applicable;
}

PhysicalResolveStatus append_qsa_region(const PagedAttentionResolvedArgs& a,
                                        const ::shelf::kernel::PagedAttentionCommonArgs& region,
                                        const HostExecutionContext& ctx,
                                        PhysicalPagedAttentionPlan& out, uint32_t splits,
                                        uint32_t row_begin = 0u) {
    const uint32_t q_per_kv = region.q_heads / region.kv_heads;
    if (splits > 1u) {
        const uint32_t max_splits = ::shelf::kernel::qsa_sparse_splits(
            region.rows, region.kv_heads, ctx.decode_attn_partial_bytes, q_per_kv);
        if (max_splits < splits) splits = max_splits;
        if (splits > 1u &&
            ::shelf::kernel::qsa_sparse_partial_bytes(
                region.rows, region.kv_heads, splits, q_per_kv) > ctx.decode_attn_partial_bytes) {
            splits = 1u;
        }
    }
    const uint32_t needed = splits > 1u ? 2u : 1u;
    if (out.physical_count + needed > kPhysicalPagedAttentionMaxKernels)
        return PhysicalResolveStatus::NotApplicable;
    PhysicalPagedAttentionKernel& k = out.kernels[out.physical_count++];
    k.common = region;
    if (ctx.qsa_dense_blocks != nullptr && ctx.qsa_dense_counts != nullptr &&
        ctx.qsa_dense_mask_ptr != nullptr &&
        ctx.qsa_dense_mask_ptr == a.common.block_mask &&
        ctx.qsa_dense_row_stride != 0u &&
        static_cast<uint64_t>(row_begin) + region.rows <= ctx.qsa_dense_rows) {
        k.qsa_dense_blocks = reinterpret_cast<uint64_t>(
            ctx.qsa_dense_blocks +
            static_cast<uint64_t>(row_begin) * ctx.qsa_dense_row_stride);
        k.qsa_dense_counts = reinterpret_cast<uint64_t>(ctx.qsa_dense_counts + row_begin);
        k.qsa_dense_row_stride = ctx.qsa_dense_row_stride;
        if (!a.mask_covers_visible) {
            k.common.block_mask = nullptr;
            k.common.mask_stride = 0u;
            k.common.mask_blocks = 0u;
        }
        if (splits <= 1u) {
            k.qsa_union_scratch = reinterpret_cast<uint64_t>(ctx.decode_attn_partials);
            k.qsa_union_scratch_bytes = ctx.decode_attn_partial_bytes;
            k.qsa_q_rot_scratch = reinterpret_cast<uint64_t>(ctx.qsa_scores);
            k.qsa_q_rot_scratch_bytes = ctx.qsa_scores_bytes;
        }
    }
    if (a.kv_dtype == ::shelf::kernel::KVCacheDType::SR_KV) {
        return PhysicalResolveStatus::NotApplicable;
    }

    if (a.kv_dtype == ::shelf::kernel::KVCacheDType::ROTG4) {
        k.variant = PhysicalPagedAttentionVariant::QsaSparseRotG4Compact;
        k.common.layer = a.rotg4_source_layer;
        k.k_pool = reinterpret_cast<uint64_t>(a.k_rotg4_pool);
        k.v_pool = reinterpret_cast<uint64_t>(a.v_rotg4_pool);
        k.k_host_pool = reinterpret_cast<uint64_t>(a.k_rotg4_host_pool);
        k.v_host_pool = reinterpret_cast<uint64_t>(a.v_rotg4_host_pool);
        k.vram_num_pages = a.rotg4_vram_num_pages;
        k.host_num_pages = a.rotg4_host_num_pages;
        k.k_extra_pool = reinterpret_cast<uint64_t>(a.k_rotg4_sink_pool);
        k.v_extra_pool = reinterpret_cast<uint64_t>(a.v_rotg4_sink_pool);
        k.page_sink_ids = reinterpret_cast<uint64_t>(a.rotg4_page_sink_ids);
        k.sink_slots = a.rotg4_sink_slots;
        k.sink_slot_tokens = a.rotg4_sink_slot_tokens;
        k.rotg4_format = a.rotg4_format;
    } else if (a.kv_dtype == ::shelf::kernel::KVCacheDType::FP8_E4M3) {
        k.variant = PhysicalPagedAttentionVariant::QsaSparseFp8;
        k.k_pool = reinterpret_cast<uint64_t>(a.k_fp8_pool);
        k.v_pool = reinterpret_cast<uint64_t>(a.v_fp8_pool);
        k.k_scale_pool = reinterpret_cast<uint64_t>(a.k_scale_pool);
        k.v_scale_pool = reinterpret_cast<uint64_t>(a.v_scale_pool);
    } else {
        k.variant = PhysicalPagedAttentionVariant::QsaSparse;
        k.k_pool = reinterpret_cast<uint64_t>(a.k_bf16_pool);
        k.v_pool = reinterpret_cast<uint64_t>(a.v_bf16_pool);
    }
    k.splits = splits;
    k.q_per_kv = q_per_kv;
    k.grid = region.rows * region.kv_heads * splits;
    k.workgroup = (q_per_kv == ::shelf::kernel::kQsaSparseQPerKvOct ||
                   q_per_kv == ::shelf::kernel::kQsaSparseQPerKvWide)
                      ? 128u
                      : 64u;
    if (splits <= 1u)
        return PhysicalResolveStatus::Applicable;

    k.partials = reinterpret_cast<uint64_t>(ctx.decode_attn_partials);
    PhysicalPagedAttentionKernel& reduce = out.kernels[out.physical_count++];
    reduce.common = region;
    reduce.variant = PhysicalPagedAttentionVariant::QsaReduce;
    reduce.partials = reinterpret_cast<uint64_t>(ctx.decode_attn_partials);
    reduce.splits = splits;
    reduce.grid = region.rows * region.q_heads;
    reduce.workgroup = ::shelf::kernel::kQsaSparseHeadDim;
    return PhysicalResolveStatus::Applicable;
}

PhysicalResolveStatus append_prefill_region(
    const PagedAttentionResolvedArgs& a,
    const ::shelf::kernel::PagedAttentionCommonArgs& region,
    const HostExecutionContext& ctx,
    uint32_t max_visible_tokens,
    PhysicalPagedAttentionPlan& out) {
    if (out.physical_count >= kPhysicalPagedAttentionMaxKernels)
        return PhysicalResolveStatus::NotApplicable;
    PhysicalPagedAttentionKernel& k = out.kernels[out.physical_count++];
    k.common = region;
    fill_prefill_pools(a, k);
    if (k.variant == PhysicalPagedAttentionVariant::Unsupported)
        return PhysicalResolveStatus::NotApplicable;
    if (k.variant == PhysicalPagedAttentionVariant::Fp8E4M3Prefill &&
        a.common.block_mask == nullptr)
        k.max_visible_tokens = max_visible_tokens;
    if (k.variant == PhysicalPagedAttentionVariant::SrKvPrefill &&
        ctx.decode_attn_partials != nullptr &&
        a.common.block_mask == nullptr) {
        const uint64_t required =
            ::shelf::kernel::sr_kv_prefill_splitkv_scratch_bytes(
                region.rows, region.q_heads, region.kv_heads,
                region.head_dim, 128u);
        if (required <= ctx.decode_attn_partial_bytes) {
            k.partials = reinterpret_cast<uint64_t>(ctx.decode_attn_partials);
            k.blocks_per_head = ctx.decode_attn_partial_bytes;
            const uint64_t capacity = static_cast<uint64_t>(
                region.block_table_stride) * region.page_tokens;
            const uint64_t visible = max_visible_tokens != 0u
                ? max_visible_tokens
                : (ctx.spec.max_visible_tokens != 0u ? ctx.spec.max_visible_tokens : capacity);
            k.splits = static_cast<uint32_t>(std::min<uint64_t>(
                visible, UINT32_MAX));
            k.min_visible_tokens = ctx.spec.min_visible_tokens;
        }
    }
    if (k.variant == PhysicalPagedAttentionVariant::RotG4Prefill &&
        ctx.decode_attn_partials != nullptr) {
        const uint64_t required =
            ::shelf::kernel::rotg4_prefill_splitkv_scratch_bytes(
                region.rows, region.q_heads, region.kv_heads,
                region.head_dim);
        if (required <= ctx.decode_attn_partial_bytes) {
            k.partials = reinterpret_cast<uint64_t>(ctx.decode_attn_partials);
            k.blocks_per_head = ctx.decode_attn_partial_bytes;
            const uint64_t capacity = static_cast<uint64_t>(
                region.block_table_stride) * region.page_tokens;
            const uint64_t visible = max_visible_tokens != 0u
                ? max_visible_tokens
                : (ctx.spec.max_visible_tokens != 0u ? ctx.spec.max_visible_tokens : capacity);
            k.splits = static_cast<uint32_t>(std::min<uint64_t>(
                visible, UINT32_MAX));
            k.min_visible_tokens = ctx.spec.min_visible_tokens;
        }
    }
    return PhysicalResolveStatus::Applicable;
}

}  // namespace

enum class PagedAttentionResolveMode : uint8_t {
    HostImmediate = 0,
    StaticPlan = 1,
    StaticPrefill = 2,
};


namespace {

::shelf::kernel::PagedAttentionCommonArgs paged_region_mask(
    const ::shelf::kernel::PagedAttentionCommonArgs& region, bool drop) {
    auto out = region;
    if (drop) out.block_mask = nullptr;
    return out;
}

}  // namespace

Result<PhysicalResolveStatus> resolve_paged_attention_physical_from_args(
    const PagedAttentionResolvedArgs& a,
    const HostExecutionContext& ctx, PagedAttentionResolveMode mode,
    PhysicalPagedAttentionPlan& out) {
    out = PhysicalPagedAttentionPlan{};
    if (a.common.rows == 0u) return PhysicalResolveStatus::Skipped;

    const bool static_plan = mode != PagedAttentionResolveMode::HostImmediate;
    const bool prefill_intent =
        mode == PagedAttentionResolveMode::StaticPrefill;
    const bool per_row = ctx.num_prefill_requests == 0u && ctx.num_requests > 1u &&
        a.common.head_dim < ::shelf::kernel::kPagedAttentionHeadLimit &&
        a.common.block_mask == nullptr &&
        (a.kv_dtype == ::shelf::kernel::KVCacheDType::BF16 ||
         a.kv_dtype == ::shelf::kernel::KVCacheDType::FP8_E4M3);
    if (!static_plan && (ctx.staged_requests == nullptr || ctx.staged_request_count != ctx.num_requests)) {
        return Status::invalid_state("paged-attention: missing host request descriptors", __FILE__, __LINE__);
    }
    const bool mixed = !static_plan && !per_row && ctx.staged_request_count > 1u;

    if (!a.mask_covers_visible && a.common.tree_anc_offsets != nullptr) {
        const auto plan = plan_paged_attention(a, ctx, false);
        if (!plan.optimized) return PhysicalResolveStatus::NotApplicable;
        const uint32_t blocks = (ctx.spec.max_visible_tokens + 3u) / 4u;
        const uint32_t stride = ::shelf::runtime::qsa_mask_bytes_for_blocks(blocks);
        uint32_t tile_rows = static_cast<uint32_t>(std::min<uint64_t>(
            a.common.rows, ctx.qsa_scores_bytes / stride));
        if (a.kv_dtype == ::shelf::kernel::KVCacheDType::ROTG4 ||
            a.kv_dtype == ::shelf::kernel::KVCacheDType::SR_KV) {
            const uint64_t partial_row_bytes = static_cast<uint64_t>(a.common.q_heads) *
                plan.splits * (a.common.head_dim + 2u) * sizeof(float);
            tile_rows = static_cast<uint32_t>(std::min<uint64_t>(
                tile_rows, ctx.decode_attn_partial_bytes / partial_row_bytes));
        }
        if (tile_rows == 0u || ctx.qsa_scores == nullptr)
            return Status::invalid_state("paged-attention: tree mask scratch missing",
                                         __FILE__, __LINE__);
        out.kv_dtype = a.kv_dtype;
        out.optimized = true;
        out.splits = plan.splits;
        for (uint32_t begin = 0u; begin < a.common.rows; begin += tile_rows) {
            if (out.physical_count >= kPhysicalPagedAttentionMaxKernels)
                return PhysicalResolveStatus::NotApplicable;
            auto region = offset_paged_attention_rows(
                a.common, begin, std::min(tile_rows, a.common.rows - begin));
            region.block_mask = reinterpret_cast<const uint8_t*>(ctx.qsa_scores);
            region.mask_stride = stride;
            region.mask_blocks = blocks;
            auto& expand = out.kernels[out.physical_count++];
            expand.variant = PhysicalPagedAttentionVariant::QsaExpandTreeMask;
            expand.common = region;
            expand.qsa_dense_blocks = reinterpret_cast<uint64_t>(ctx.qsa_dense_blocks +
                static_cast<uint64_t>(begin) * ctx.qsa_dense_row_stride);
            expand.qsa_dense_counts = reinterpret_cast<uint64_t>(ctx.qsa_dense_counts + begin);
            expand.qsa_dense_row_stride = ctx.qsa_dense_row_stride;
            if (append_decode_region(a, region, ctx, out, plan.splits) !=
                PhysicalResolveStatus::Applicable) return PhysicalResolveStatus::NotApplicable;
        }
        return PhysicalResolveStatus::Applicable;
    }

    if (!mixed) {
        const bool use_prefill =
            static_plan
                ? prefill_intent
                : should_use_paged_attention_prefill(a.common.rows, ctx);
        const PagedAttentionPlan plan = plan_paged_attention(a, ctx, use_prefill);
        if (!plan.optimized) return PhysicalResolveStatus::NotApplicable;
        out.optimized = true;
        out.use_prefill = plan.use_prefill;
        out.kv_dtype = a.kv_dtype;
        out.splits = plan.splits;
        const bool drop_mask = plan.mask_all_visible;
        if (plan.verify_tile) {
            if (a.common.block_mask != nullptr && !a.mask_covers_visible) {
                return Status::invalid_state(
                    "paged-attention: block mask does not cover max visible tokens",
                    __FILE__, __LINE__);
            }
            auto& split = out.kernels[out.physical_count++];
            split.common = a.common;
            fill_prefill_pools(a, split);
            split.variant = PhysicalPagedAttentionVariant::VerifySplit;
            split.partials = reinterpret_cast<uint64_t>(ctx.decode_attn_partials);
            split.splits = plan.splits;
            if (a.common.head_dim == 128u) {
                const uint32_t y_groups = a.common.rows <= 8u
                    ? a.common.kv_heads
                    : (a.common.q_heads / 8u);
                split.grid = y_groups * plan.splits;
                split.workgroup = (a.common.rows > 4u) ? 256u : 128u;
            } else {
                split.grid = a.common.kv_heads * plan.splits;
                split.workgroup = a.common.rows > 8u ? 192u : 96u;
            }
            auto& reduce = out.kernels[out.physical_count++];
            reduce.variant = PhysicalPagedAttentionVariant::VerifyReduce;
            reduce.common = a.common;
            reduce.partials = split.partials;
            reduce.splits = split.splits;
            reduce.grid = a.common.rows * a.common.q_heads;
            reduce.workgroup = a.common.head_dim == 128u ? 128u : 256u;
            return PhysicalResolveStatus::Applicable;
        }
        if (plan.qsa_sparse) {
            const uint32_t before = out.physical_count;
            if (append_qsa_region(a, a.common, ctx, out, plan.splits) !=
                PhysicalResolveStatus::Applicable)
                return PhysicalResolveStatus::NotApplicable;
            if (!a.mask_covers_visible &&
                out.kernels[before].qsa_dense_blocks == 0u) {
                return Status::invalid_state(
                    "paged-attention: block mask does not cover max visible tokens",
                    __FILE__, __LINE__);
            }
            return PhysicalResolveStatus::Applicable;
        }
        if (!drop_mask && a.common.block_mask != nullptr && !a.mask_covers_visible) {
            return Status::invalid_state(
                "paged-attention: block mask does not cover max visible tokens",
                __FILE__, __LINE__);
        }
        if (plan.use_prefill) {
            if (append_prefill_region(a, paged_region_mask(a.common, drop_mask), ctx,
                                      ctx.spec.max_visible_tokens, out) != PhysicalResolveStatus::Applicable)
                return PhysicalResolveStatus::NotApplicable;
            return PhysicalResolveStatus::Applicable;
        }
        if (append_decode_region(a, paged_region_mask(a.common, drop_mask), ctx, out,
                                 plan.splits) != PhysicalResolveStatus::Applicable)
            return PhysicalResolveStatus::NotApplicable;
        return PhysicalResolveStatus::Applicable;
    }

    const PagedAttentionPlan plan = plan_paged_attention(a, ctx, false);
    if (!plan.optimized) return PhysicalResolveStatus::NotApplicable;
    out.optimized = true;
    out.kv_dtype = a.kv_dtype;
    const bool drop_mask = plan.mask_all_visible;

    const uint32_t batch_prefill_min_rows =
        a.common.block_mask != nullptr ? kMaskedPrefillMinRows
                                       : kPagedAttentionPrefillMinRows;
    const bool allow_tiled_prefill =
        !plan.qsa_sparse && tiled_prefill_supported(a.common, a.kv_dtype);
    bool batch_small_verify = ctx.num_prefill_requests == 0u &&
                              a.common.rows <= 64u;
    if (batch_small_verify && plan.qsa_sparse) {
        uint32_t next = 0u;
        for (uint32_t i = 0u; i < ctx.staged_request_count; ++i) {
            const auto& d = ctx.staged_requests[i];
            if (d.row_begin != next || d.row_count > a.common.rows - next)
                return Status::invalid_state("paged-attention: invalid QSA row range", __FILE__, __LINE__);
            next += d.row_count;
        }
        if (next != a.common.rows)
            return Status::invalid_state("paged-attention: incomplete QSA rows", __FILE__, __LINE__);
    }
    if (batch_small_verify && allow_tiled_prefill) {
        for (uint32_t i = 0u; i < ctx.staged_request_count; ++i) {
            const auto& d = ctx.staged_requests[i];
            if (d.execution_class == ::shelf::runtime::ExecutionClass::SPEC_VERIFY &&
                d.row_count >= batch_prefill_min_rows) {
                batch_small_verify = false;
                break;
            }
        }
    }
    auto is_region_request = [&](const ::shelf::runtime::DeviceRequestDescriptor& d) {
        if (d.execution_class == ::shelf::runtime::ExecutionClass::PREFILL) return true;
        if (d.execution_class == ::shelf::runtime::ExecutionClass::SPEC_VERIFY) {
            return !batch_small_verify;
        }
        return false;
    };

    uint32_t decode_rows = a.common.rows;
    for (uint32_t i = 0u; i < ctx.staged_request_count; ++i) {
        const auto& d = ctx.staged_requests[i];
        if (!is_region_request(d)) continue;
        if (d.row_begin < decode_rows) decode_rows = d.row_begin;
    }
    auto stamp_row_begin = [&](uint32_t before, uint32_t row_begin) {
        for (uint32_t i = before; i < out.physical_count; ++i) {
            out.kernels[i].row_begin = row_begin;
        }
    };
    if (decode_rows > 0u) {
        const auto region = offset_paged_attention_rows(a.common, 0u, decode_rows);
        const uint32_t before = out.physical_count;
        if (plan.qsa_sparse) {
            if (append_qsa_region(a, region, ctx, out, plan.splits) !=
                PhysicalResolveStatus::Applicable)
                return PhysicalResolveStatus::NotApplicable;
            if (!a.mask_covers_visible && out.kernels[before].qsa_dense_blocks == 0u) {
                return Status::invalid_state(
                    "paged-attention: block mask does not cover max visible tokens",
                    __FILE__, __LINE__);
            }
        } else {
            if (!drop_mask && a.common.block_mask != nullptr && !a.mask_covers_visible) {
                return Status::invalid_state(
                    "paged-attention: block mask does not cover max visible tokens",
                    __FILE__, __LINE__);
            }
            if (append_decode_region(a, paged_region_mask(region, drop_mask), ctx, out,
                                     plan.splits) !=
                PhysicalResolveStatus::Applicable) {
                return PhysicalResolveStatus::NotApplicable;
            }
        }
        stamp_row_begin(before, 0u);
    }

    uint32_t prefill_regions = 0u;
    for (uint32_t i = 0u; i < ctx.staged_request_count; ++i) {
        const auto& d = ctx.staged_requests[i];
        if (!is_region_request(d)) continue;
        if (d.row_count == 0u) continue;
        if (d.row_begin > a.common.rows || d.row_count > a.common.rows - d.row_begin)
            return Status::invalid_state("paged-attention: request rows out of range", __FILE__, __LINE__);
        if (prefill_regions >= kPhysicalPagedAttentionMaxPrefillRegions)
            return PhysicalResolveStatus::NotApplicable;
        ++prefill_regions;
        const auto region =
            offset_paged_attention_rows(a.common, d.row_begin, d.row_count);
        const uint32_t before = out.physical_count;
        const uint32_t prefill_min_rows =
            a.common.block_mask != nullptr ? kMaskedPrefillMinRows
                                           : kPagedAttentionPrefillMinRows;
        if (plan.qsa_sparse) {
            if (append_qsa_region(a, region, ctx, out, plan.splits, d.row_begin) !=
                PhysicalResolveStatus::Applicable)
                return PhysicalResolveStatus::NotApplicable;
            if (!a.mask_covers_visible && out.kernels[before].qsa_dense_blocks == 0u) {
                return Status::invalid_state(
                    "paged-attention: block mask does not cover max visible tokens",
                    __FILE__, __LINE__);
            }
            out.use_prefill = true;
        } else {
            if (!drop_mask && a.common.block_mask != nullptr && !a.mask_covers_visible) {
                return Status::invalid_state(
                    "paged-attention: block mask does not cover max visible tokens",
                    __FILE__, __LINE__);
            }
            if (tiled_prefill_supported(region, a.kv_dtype) && d.row_count >= prefill_min_rows) {
                const uint32_t max_visible =
                    d.execution_class == ::shelf::runtime::ExecutionClass::PREFILL
                        ? d.sequence_length : 0u;
                if (a.kv_dtype == ::shelf::kernel::KVCacheDType::ROTG4 &&
                    d.execution_class == ::shelf::runtime::ExecutionClass::PREFILL) {
                    const uint64_t end = static_cast<uint64_t>(d.prefix_length) + d.row_count;
                    if (end > ctx.spec.max_visible_tokens || max_visible > ctx.spec.max_visible_tokens ||
                        (max_visible != 0u && max_visible < end))
                        return Status::invalid_state("paged-attention: invalid prefill length", __FILE__, __LINE__);
                }
                if (append_prefill_region(a, paged_region_mask(region, drop_mask), ctx,
                                          max_visible, out) != PhysicalResolveStatus::Applicable)
                    return PhysicalResolveStatus::NotApplicable;
                out.use_prefill = true;
            } else if (append_decode_region(a, paged_region_mask(region, drop_mask), ctx, out,
                                            plan.splits) !=
                       PhysicalResolveStatus::Applicable) {
                return PhysicalResolveStatus::NotApplicable;
            }
        }
        stamp_row_begin(before, d.row_begin);
    }
    if (out.physical_count == 0u) return PhysicalResolveStatus::NotApplicable;
    return PhysicalResolveStatus::Applicable;
}

hipError_t launch_paged_attention_physical(const PhysicalPagedAttentionPlan& plan,
                                           hipStream_t stream) {
    if (plan.physical_count == 0u) return hipErrorNotSupported;
    hipError_t herr = hipSuccess;
    for (uint32_t i = 0u; i < plan.physical_count; ++i) {
        const PhysicalPagedAttentionKernel& k = plan.kernels[i];
        switch (k.variant) {
            case PhysicalPagedAttentionVariant::QsaExpandTreeMask:
                herr = ::shelf::kernel::launch_qsa_expand_mask(
                    reinterpret_cast<uint32_t*>(const_cast<uint8_t*>(k.common.block_mask)),
                    k.common.mask_stride / 4u, k.common.rows,
                    reinterpret_cast<const int32_t*>(k.qsa_dense_blocks),
                    reinterpret_cast<const uint32_t*>(k.qsa_dense_counts), k.qsa_dense_row_stride, stream);
                break;
            case PhysicalPagedAttentionVariant::VerifySplit:
                herr = ::shelf::kernel::launch_paged_verify_split(
                    k.common, plan.kv_dtype,
                    {reinterpret_cast<const void*>(k.k_pool),
                     reinterpret_cast<const void*>(k.v_pool),
                     reinterpret_cast<const float*>(k.k_scale_pool),
                     reinterpret_cast<const float*>(k.v_scale_pool),
                     reinterpret_cast<const uint16_t*>(k.k_extra_pool),
                     reinterpret_cast<const uint16_t*>(k.v_extra_pool),
                     reinterpret_cast<const uint32_t*>(k.page_sink_ids),
                     k.sink_slots, k.sink_slot_tokens, k.rotg4_format,
                     reinterpret_cast<const uint8_t*>(k.k_host_pool),
                     reinterpret_cast<const uint8_t*>(k.v_host_pool),
                     k.vram_num_pages, k.host_num_pages},
                    reinterpret_cast<float*>(k.partials), k.splits, stream);
                break;
            case PhysicalPagedAttentionVariant::VerifyReduce:
                herr = ::shelf::kernel::launch_paged_verify_reduce(
                    k.common, plan.kv_dtype, reinterpret_cast<const float*>(k.partials),
                    k.splits, stream);
                break;
            case PhysicalPagedAttentionVariant::SrKvSplit:
                herr = ::shelf::kernel::launch_attention_paged_sr_kv_split(
                    k.common,
                    ::shelf::kernel::SrKvAttentionDeviceView{
                        reinterpret_cast<const uint8_t*>(k.k_pool),
                        reinterpret_cast<const uint8_t*>(k.v_pool),
                        reinterpret_cast<const uint16_t*>(k.k_extra_pool),
                        reinterpret_cast<const uint16_t*>(k.v_extra_pool),
                        reinterpret_cast<const uint32_t*>(k.page_sink_ids),
                        reinterpret_cast<const float*>(k.sr_kv_stats_pool),
                        reinterpret_cast<const uint32_t*>(k.sr_kv_stats_state),
                        k.sink_slots, k.sink_slot_tokens, k.sr_kv_format},
                    reinterpret_cast<float*>(k.partials), k.splits, stream);
                break;
            case PhysicalPagedAttentionVariant::SrKvReduce:
                herr = ::shelf::kernel::launch_attention_paged_sr_kv_reduce(
                    k.common,
                    ::shelf::kernel::SrKvAttentionDeviceView{
                        nullptr, nullptr, nullptr, nullptr,
                        reinterpret_cast<const uint32_t*>(k.page_sink_ids),
                        reinterpret_cast<const float*>(k.sr_kv_stats_pool),
                        reinterpret_cast<const uint32_t*>(k.sr_kv_stats_state),
                        k.sink_slots, k.sink_slot_tokens, k.sr_kv_format},
                    reinterpret_cast<const float*>(k.partials), k.splits, stream);
                break;
            case PhysicalPagedAttentionVariant::SrKvPrefill: {
                const ::shelf::kernel::SrKvAttentionDeviceView sr_view{
                    reinterpret_cast<const uint8_t*>(k.k_pool),
                    reinterpret_cast<const uint8_t*>(k.v_pool),
                    reinterpret_cast<const uint16_t*>(k.k_extra_pool),
                    reinterpret_cast<const uint16_t*>(k.v_extra_pool),
                    reinterpret_cast<const uint32_t*>(k.page_sink_ids),
                    reinterpret_cast<const float*>(k.sr_kv_stats_pool),
                    reinterpret_cast<const uint32_t*>(k.sr_kv_stats_state),
                    k.sink_slots, k.sink_slot_tokens, k.sr_kv_format};
                if (k.partials != 0u) {
                    herr = ::shelf::kernel::launch_attention_paged_sr_kv_prefill_splitkv(
                        k.common, sr_view,
                        reinterpret_cast<void*>(k.partials),
                        k.blocks_per_head, k.splits, k.min_visible_tokens, stream);
                } else {
                    herr = ::shelf::kernel::launch_attention_paged_sr_kv_prefill(
                        k.common, sr_view, stream);
                }
                break;
            }
            case PhysicalPagedAttentionVariant::RotG4Split:
                herr = ::shelf::kernel::launch_attention_paged_rotg4_split(
                    k.common, reinterpret_cast<const uint8_t*>(k.k_pool),
                    reinterpret_cast<const uint8_t*>(k.v_pool),
                    reinterpret_cast<const uint16_t*>(k.k_extra_pool),
                    reinterpret_cast<const uint16_t*>(k.v_extra_pool),
                    reinterpret_cast<const uint32_t*>(k.page_sink_ids),
                    k.sink_slots, k.sink_slot_tokens,
                    k.rotg4_format, reinterpret_cast<float*>(k.partials),
                    k.splits, stream,
                    reinterpret_cast<const uint8_t*>(k.k_host_pool),
                    reinterpret_cast<const uint8_t*>(k.v_host_pool),
                    k.vram_num_pages, k.host_num_pages);
                break;
            case PhysicalPagedAttentionVariant::RotG4Reduce:
                herr = ::shelf::kernel::launch_attention_paged_rotg4_reduce(
                    k.common, reinterpret_cast<const float*>(k.partials),
                    k.splits, stream);
                break;
            case PhysicalPagedAttentionVariant::Bf16FullHead:
            case PhysicalPagedAttentionVariant::Bf16PartialHead:
                herr = ::shelf::kernel::launch_attention_paged_bf16(
                    k.common, reinterpret_cast<const ::shelf::bf16_t*>(k.k_pool),
                    reinterpret_cast<const ::shelf::bf16_t*>(k.v_pool), stream);
                break;
            case PhysicalPagedAttentionVariant::Bf16SplitQ4Full:
            case PhysicalPagedAttentionVariant::Bf16SplitOther:
                herr = ::shelf::kernel::launch_attention_paged_bf16_split(
                    k.common, reinterpret_cast<const ::shelf::bf16_t*>(k.k_pool),
                    reinterpret_cast<const ::shelf::bf16_t*>(k.v_pool),
                    reinterpret_cast<float*>(k.partials), k.splits, stream);
                break;
            case PhysicalPagedAttentionVariant::Bf16ReduceQ4FullQh1:
            case PhysicalPagedAttentionVariant::Bf16ReduceQ4FullQh2:
            case PhysicalPagedAttentionVariant::Bf16ReduceQ4FullBase:
            case PhysicalPagedAttentionVariant::Bf16ReduceOther:
                herr = ::shelf::kernel::launch_attention_paged_bf16_split_reduce(
                    k.common, reinterpret_cast<const float*>(k.partials), k.splits,
                    stream);
                break;
            case PhysicalPagedAttentionVariant::Fp8E4M3:
                herr = ::shelf::kernel::launch_attention_paged_fp8_e4m3(
                    k.common, reinterpret_cast<const ::shelf::kernel::fp8e4m3_storage_t*>(k.k_pool),
                    reinterpret_cast<const ::shelf::kernel::fp8e4m3_storage_t*>(k.v_pool),
                    reinterpret_cast<const float*>(k.k_scale_pool),
                    reinterpret_cast<const float*>(k.v_scale_pool), stream);
                break;
            case PhysicalPagedAttentionVariant::Fp8SplitQ4Full:
            case PhysicalPagedAttentionVariant::Fp8SplitOther:
                herr = ::shelf::kernel::launch_attention_paged_fp8_split(
                    k.common, reinterpret_cast<const ::shelf::kernel::fp8e4m3_storage_t*>(k.k_pool),
                    reinterpret_cast<const ::shelf::kernel::fp8e4m3_storage_t*>(k.v_pool),
                    reinterpret_cast<const float*>(k.k_scale_pool),
                    reinterpret_cast<const float*>(k.v_scale_pool),
                    reinterpret_cast<float*>(k.partials), k.splits, stream);
                break;
            case PhysicalPagedAttentionVariant::Bf16Prefill:
                herr = ::shelf::kernel::launch_attention_paged_prefill_bf16(
                    k.common, reinterpret_cast<const ::shelf::bf16_t*>(k.k_pool),
                    reinterpret_cast<const ::shelf::bf16_t*>(k.v_pool), stream);
                break;
            case PhysicalPagedAttentionVariant::Fp8E4M3Prefill:
                herr = ::shelf::kernel::launch_attention_paged_prefill_fp8_e4m3(
                    k.common,
                    reinterpret_cast<const ::shelf::kernel::fp8e4m3_storage_t*>(k.k_pool),
                    reinterpret_cast<const ::shelf::kernel::fp8e4m3_storage_t*>(k.v_pool),
                    reinterpret_cast<const float*>(k.k_scale_pool),
                    reinterpret_cast<const float*>(k.v_scale_pool), stream,
                    k.max_visible_tokens);
                break;
            case PhysicalPagedAttentionVariant::RotG4Prefill:
                if (k.partials != 0u) {
                    herr = ::shelf::kernel::
                        launch_attention_paged_prefill_rotg4_splitkv(
                            k.common,
                            reinterpret_cast<const uint8_t*>(k.k_pool),
                            reinterpret_cast<const uint8_t*>(k.v_pool),
                            reinterpret_cast<const uint16_t*>(k.k_extra_pool),
                            reinterpret_cast<const uint16_t*>(k.v_extra_pool),
                            reinterpret_cast<const uint32_t*>(k.page_sink_ids),
                            k.sink_slots, k.sink_slot_tokens,
                            k.rotg4_format,
                            reinterpret_cast<void*>(k.partials),
                            k.blocks_per_head, k.splits, stream,
                            reinterpret_cast<const uint8_t*>(k.k_host_pool),
                            reinterpret_cast<const uint8_t*>(k.v_host_pool),
                            k.vram_num_pages, k.host_num_pages, k.min_visible_tokens);
                } else {
                    herr = ::shelf::kernel::launch_attention_paged_prefill_rotg4(
                        k.common, reinterpret_cast<const uint8_t*>(k.k_pool),
                        reinterpret_cast<const uint8_t*>(k.v_pool),
                        reinterpret_cast<const uint16_t*>(k.k_extra_pool),
                        reinterpret_cast<const uint16_t*>(k.v_extra_pool),
                        reinterpret_cast<const uint32_t*>(k.page_sink_ids),
                        k.sink_slots, k.sink_slot_tokens,
                        k.rotg4_format, stream,
                        reinterpret_cast<const uint8_t*>(k.k_host_pool),
                        reinterpret_cast<const uint8_t*>(k.v_host_pool),
                        k.vram_num_pages, k.host_num_pages);
                }
                break;
            case PhysicalPagedAttentionVariant::QsaSparse:
                herr = ::shelf::kernel::launch_qsa_sparse_attention(
                    k.common, reinterpret_cast<const ::shelf::bf16_t*>(k.k_pool),
                    reinterpret_cast<const ::shelf::bf16_t*>(k.v_pool),
                    reinterpret_cast<float*>(k.partials), k.splits, stream,
                    k.common.q_heads / k.common.kv_heads,
                    ::shelf::kernel::QsaSparseDenseBlocks{
                        reinterpret_cast<const int32_t*>(k.qsa_dense_blocks),
                        reinterpret_cast<const uint32_t*>(k.qsa_dense_counts),
                        k.qsa_dense_row_stride,
                        reinterpret_cast<void*>(k.qsa_union_scratch),
                        k.qsa_union_scratch_bytes,
                        reinterpret_cast<void*>(k.qsa_q_rot_scratch),
                        k.qsa_q_rot_scratch_bytes});
                break;
            case PhysicalPagedAttentionVariant::QsaSparseFp8:
                herr = ::shelf::kernel::launch_qsa_sparse_attention_fp8(
                    k.common, reinterpret_cast<const uint8_t*>(k.k_pool),
                    reinterpret_cast<const uint8_t*>(k.v_pool),
                    reinterpret_cast<const float*>(k.k_scale_pool),
                    reinterpret_cast<const float*>(k.v_scale_pool),
                    reinterpret_cast<float*>(k.partials), k.splits, stream,
                    k.common.q_heads / k.common.kv_heads,
                    ::shelf::kernel::QsaSparseDenseBlocks{
                        reinterpret_cast<const int32_t*>(k.qsa_dense_blocks),
                        reinterpret_cast<const uint32_t*>(k.qsa_dense_counts),
                        k.qsa_dense_row_stride,
                        reinterpret_cast<void*>(k.qsa_union_scratch),
                        k.qsa_union_scratch_bytes,
                        reinterpret_cast<void*>(k.qsa_q_rot_scratch),
                        k.qsa_q_rot_scratch_bytes});
                break;
            case PhysicalPagedAttentionVariant::QsaSparseRotG4:
                herr = ::shelf::kernel::launch_attention_paged_rotg4_qsa_split(
                    k.common, reinterpret_cast<const uint8_t*>(k.k_pool),
                    reinterpret_cast<const uint8_t*>(k.v_pool),
                    reinterpret_cast<const uint16_t*>(k.k_extra_pool),
                    reinterpret_cast<const uint16_t*>(k.v_extra_pool),
                    reinterpret_cast<const uint32_t*>(k.page_sink_ids),
                    k.sink_slots, k.sink_slot_tokens,
                    k.rotg4_format, reinterpret_cast<float*>(k.partials),
                    k.splits, stream,
                    reinterpret_cast<const uint8_t*>(k.k_host_pool),
                    reinterpret_cast<const uint8_t*>(k.v_host_pool),
                    k.vram_num_pages, k.host_num_pages);
                break;
            case PhysicalPagedAttentionVariant::QsaSparseRotG4Compact:
                herr = ::shelf::kernel::launch_qsa_sparse_attention_rotg4(
                    k.common, reinterpret_cast<const uint8_t*>(k.k_pool),
                    reinterpret_cast<const uint8_t*>(k.v_pool),
                    reinterpret_cast<const uint16_t*>(k.k_extra_pool),
                    reinterpret_cast<const uint16_t*>(k.v_extra_pool),
                    reinterpret_cast<const uint32_t*>(k.page_sink_ids),
                    k.sink_slots, k.sink_slot_tokens,
                    k.rotg4_format, reinterpret_cast<float*>(k.partials),
                    k.splits, stream, k.common.q_heads / k.common.kv_heads,
                    ::shelf::kernel::QsaSparseDenseBlocks{
                        reinterpret_cast<const int32_t*>(k.qsa_dense_blocks),
                        reinterpret_cast<const uint32_t*>(k.qsa_dense_counts),
                        k.qsa_dense_row_stride,
                        reinterpret_cast<void*>(k.qsa_union_scratch),
                        k.qsa_union_scratch_bytes,
                        reinterpret_cast<void*>(k.qsa_q_rot_scratch),
                        k.qsa_q_rot_scratch_bytes,
                        reinterpret_cast<const uint8_t*>(k.k_host_pool),
                        reinterpret_cast<const uint8_t*>(k.v_host_pool),
                        k.vram_num_pages,
                        k.host_num_pages});
                break;
            case PhysicalPagedAttentionVariant::QsaReduce:
                herr = ::shelf::kernel::launch_qsa_sparse_reduce(
                    k.common, reinterpret_cast<const float*>(k.partials), k.splits,
                    stream, k.common.q_heads / k.common.kv_heads);
                break;
            default:
                return hipErrorNotSupported;
        }
        if (herr != hipSuccess) return herr;
    }
    return herr;
}

uint32_t make_paged_attention_plan_key(const PagedAttentionPlan& plan) {
    uint32_t key = plan.optimized ? 1u : 0u;
    key |= plan.use_prefill ? 2u : 0u;
    key |= plan.qsa_sparse ? 4u : 0u;
    key |= plan.verify_tile ? (1u << 3) : 0u;
    key |= plan.mask_all_visible ? (1u << 4) : 0u;
    key |= (plan.splits & 0xFFu) << 5;
    key |= plan.prefill_kv_blocks << 13;
    return key;
}

Result<uint32_t> direct_paged_attention_plan_signature(
    const DirectPagedAttentionRequest& req,
    const HostExecutionContext& ctx,
    bool use_prefill) {
    DirectPagedAttentionRequest probe = req;
    void* const sentinel =
        ctx.workspace != nullptr ? static_cast<void*>(ctx.workspace) : reinterpret_cast<void*>(uintptr_t{256u});
    if (probe.q == nullptr) probe.q = static_cast<const bf16_t*>(sentinel);
    if (probe.output == nullptr) probe.output = sentinel;
    if (probe.q_row_stride == 0u) probe.q_row_stride = probe.q_features;
    if (probe.output_row_stride == 0u) probe.output_row_stride = probe.q_features;
    auto res = resolve_paged_attention_args_direct(probe, ctx);
    if (!res.ok()) return res.status();
    const PagedAttentionPlan plan = plan_paged_attention(res.value(), ctx, use_prefill);
    return make_paged_attention_plan_key(plan);
}

template <bool kFp8, bool kOutBf16>
__global__ __launch_bounds__(32)
void direct_paged_attention_fallback_kernel(
    ::shelf::kernel::PagedAttentionCommonArgs c,
    const __hip_bfloat16* k_bf16,
    const __hip_bfloat16* v_bf16,
    const uint8_t* k_fp8,
    const uint8_t* v_fp8,
    const float* k_scale,
    const float* v_scale) {
    const uint32_t idx = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = idx / c.q_heads;
    const uint32_t h = idx % c.q_heads;
    if (row >= c.rows) return;
    const uint32_t slot = c.row_sequence_slots[row];
    if (slot >= c.max_sequences) return;
    const uint32_t group = c.q_heads / c.kv_heads;
    const uint32_t kv_head = h / group;
    const uint32_t visible = c.row_positions[row] + 1u;
    const uint32_t kv_min =
        (c.sliding_window != 0u && visible > c.sliding_window) ? (visible - c.sliding_window) : 0u;
    const uint32_t* block_table =
        c.block_tables + static_cast<size_t>(slot) * c.block_table_stride;
    const __hip_bfloat16* q =
        reinterpret_cast<const __hip_bfloat16*>(c.q) +
        static_cast<size_t>(row) * c.q_row_stride +
        static_cast<size_t>(h) * c.head_dim;
    float qv[8];
    float acc[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t i = lane + j * 32u;
        qv[j] = (i < c.head_dim) ? __bfloat162float(q[i]) : 0.f;
        acc[j] = 0.f;
    }
    float max_score = -3.402823466e+38f;
    for (uint32_t p = kv_min; p < visible; ++p) {
        const uint32_t lb = p / c.page_tokens;
        const uint32_t off = p % c.page_tokens;
        if (lb >= c.block_table_stride) return;
        const uint32_t page_id = block_table[lb];
        if (page_id >= c.num_pages) return;
        const size_t kb = static_cast<size_t>(c.layer) * c.elems_per_layer +
                          static_cast<size_t>(page_id) * c.elems_per_page +
                          static_cast<size_t>(off) * c.elems_per_token +
                          static_cast<size_t>(kv_head) * c.head_dim;
        float sc = 0.f;
        if constexpr (!kFp8) {
            const __hip_bfloat16* kp = k_bf16 + kb;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t i = lane + j * 32u;
                if (i < c.head_dim) sc += qv[j] * __bfloat162float(kp[i]);
            }
        } else {
            const uint8_t* kp = k_fp8 + kb;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t i = lane + j * 32u;
                if (i < c.head_dim)
                    sc += qv[j] * ::shelf::quantization::codec::device::e4m3_decode_f32(kp[i]);
            }
        }
#pragma unroll
        for (uint32_t off_s = 16u; off_s > 0u; off_s >>= 1u) sc += __shfl_xor(sc, off_s, 32);
        if constexpr (!kFp8) {
            sc *= c.scale;
        } else {
            const size_t si = ((static_cast<size_t>(c.layer) * c.num_pages + page_id) *
                                   c.page_tokens +
                               off) *
                                  c.kv_heads +
                              kv_head;
            sc *= k_scale[si] * c.scale;
        }
        if (sc > max_score) max_score = sc;
    }
    float sum_exp = 0.f;
    for (uint32_t p = kv_min; p < visible; ++p) {
        const uint32_t lb = p / c.page_tokens;
        const uint32_t off = p % c.page_tokens;
        const uint32_t page_id = block_table[lb];
        const size_t kb = static_cast<size_t>(c.layer) * c.elems_per_layer +
                          static_cast<size_t>(page_id) * c.elems_per_page +
                          static_cast<size_t>(off) * c.elems_per_token +
                          static_cast<size_t>(kv_head) * c.head_dim;
        float sc = 0.f;
        if constexpr (!kFp8) {
            const __hip_bfloat16* kp = k_bf16 + kb;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t i = lane + j * 32u;
                if (i < c.head_dim) sc += qv[j] * __bfloat162float(kp[i]);
            }
        } else {
            const uint8_t* kp = k_fp8 + kb;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t i = lane + j * 32u;
                if (i < c.head_dim)
                    sc += qv[j] * ::shelf::quantization::codec::device::e4m3_decode_f32(kp[i]);
            }
        }
#pragma unroll
        for (uint32_t off_s = 16u; off_s > 0u; off_s >>= 1u) sc += __shfl_xor(sc, off_s, 32);
        if constexpr (!kFp8) {
            sc *= c.scale;
            const float pv = __expf(sc - max_score);
            sum_exp += pv;
            const __hip_bfloat16* vp = v_bf16 + kb;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t i = lane + j * 32u;
                if (i < c.head_dim) acc[j] += pv * __bfloat162float(vp[i]);
            }
        } else {
            const size_t si = ((static_cast<size_t>(c.layer) * c.num_pages + page_id) *
                                   c.page_tokens +
                               off) *
                                  c.kv_heads +
                              kv_head;
            sc *= k_scale[si] * c.scale;
            const float pv = __expf(sc - max_score);
            sum_exp += pv;
            const float w = pv * v_scale[si];
            const uint8_t* vp = v_fp8 + kb;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t i = lane + j * 32u;
                if (i < c.head_dim)
                    acc[j] += w * ::shelf::quantization::codec::device::e4m3_decode_f32(vp[i]);
            }
        }
    }
    const size_t out_base =
        static_cast<size_t>(row) * c.output_row_stride + static_cast<size_t>(h) * c.head_dim;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t i = lane + j * 32u;
        if (i < c.head_dim) {
            const float v = acc[j] / sum_exp;
            if constexpr (kOutBf16) {
                reinterpret_cast<__hip_bfloat16*>(c.output)[out_base + i] = __float2bfloat16(v);
            } else {
                reinterpret_cast<float*>(c.output)[out_base + i] = v;
            }
        }
    }
}

Status launch_direct_paged_attention_fallback(
    const PagedAttentionResolvedArgs& a,
    hipStream_t stream) {
    const auto& c = a.common;
    if (c.rows == 0u) return Status::make_ok();
    if (c.head_dim == 0u || c.head_dim > 256u || c.q_heads == 0u || c.kv_heads == 0u ||
        (c.q_heads % c.kv_heads) != 0u || c.page_tokens == 0u) {
        return Status::unsupported("direct paged-attention fallback: unsupported geometry",
                                   __FILE__, __LINE__);
    }
    const bool fp8 = a.kv_dtype == ::shelf::kernel::KVCacheDType::FP8_E4M3;
    if (!fp8 && a.kv_dtype != ::shelf::kernel::KVCacheDType::BF16) {
        return Status::unsupported("direct paged-attention fallback: unsupported kv dtype",
                                   __FILE__, __LINE__);
    }
    const bool out_bf16 = a.output_dtype == ::shelf::runtime::ValueDType::BF16;
    if (!out_bf16 && a.output_dtype != ::shelf::runtime::ValueDType::F32) {
        return Status::unsupported("direct paged-attention fallback: unsupported output dtype",
                                   __FILE__, __LINE__);
    }
    const dim3 grid(c.rows * c.q_heads);
    const dim3 block(32u);
    const auto* k_bf16 = reinterpret_cast<const __hip_bfloat16*>(a.k_bf16_pool);
    const auto* v_bf16 = reinterpret_cast<const __hip_bfloat16*>(a.v_bf16_pool);
    const auto* k_fp8 = reinterpret_cast<const uint8_t*>(a.k_fp8_pool);
    const auto* v_fp8 = reinterpret_cast<const uint8_t*>(a.v_fp8_pool);
    if (!fp8 && !out_bf16) {
        direct_paged_attention_fallback_kernel<false, false><<<grid, block, 0, stream>>>(
            c, k_bf16, v_bf16, nullptr, nullptr, nullptr, nullptr);
    } else if (!fp8 && out_bf16) {
        direct_paged_attention_fallback_kernel<false, true><<<grid, block, 0, stream>>>(
            c, k_bf16, v_bf16, nullptr, nullptr, nullptr, nullptr);
    } else if (fp8 && !out_bf16) {
        direct_paged_attention_fallback_kernel<true, false><<<grid, block, 0, stream>>>(
            c, nullptr, nullptr, k_fp8, v_fp8, a.k_scale_pool, a.v_scale_pool);
    } else {
        direct_paged_attention_fallback_kernel<true, true><<<grid, block, 0, stream>>>(
            c, nullptr, nullptr, k_fp8, v_fp8, a.k_scale_pool, a.v_scale_pool);
    }
    const hipError_t herr = hipGetLastError();
    if (herr != hipSuccess) {
        return Status::hip_error("direct paged-attention fallback launch",
                                 hipGetErrorString(herr), __FILE__, __LINE__);
    }
    record_physical_launch(1);
    return Status::make_ok();
}

Status direct_paged_attention(
    const DirectPagedAttentionRequest& req,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (ctx.actual_rows == 0u) return Status::make_ok();
    auto res = resolve_paged_attention_args_direct(req, ctx);
    if (!res.ok()) return res.status();
    PhysicalPagedAttentionPlan plan{};
    const Result<PhysicalResolveStatus> resolved =
        resolve_paged_attention_physical_from_args(
            res.value(), ctx, PagedAttentionResolveMode::HostImmediate, plan);
    if (!resolved.ok()) return resolved.status();
    if (resolved.value() == PhysicalResolveStatus::Skipped) return Status::make_ok();
    if (resolved.value() != PhysicalResolveStatus::Applicable) {
        return launch_direct_paged_attention_fallback(res.value(), stream);
    }
    const hipError_t herr = launch_paged_attention_physical(plan, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("direct paged-attention launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(plan.physical_count != 0u ? plan.physical_count : 1u);
    record_optimized_op();
    return Status::make_ok();
}

}  // namespace shelf::execution
