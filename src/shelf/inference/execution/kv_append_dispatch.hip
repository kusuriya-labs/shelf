#include <shelf/inference/execution/kv_append_dispatch.h>
#include <shelf/kernels/fused/kv_append_rotg4.h>
#include <shelf/kernels/fused/kv_append_sr_kv.h>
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
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace shelf::execution {
namespace {

using ::shelf::state::PagedKVPoolBF16View;
using ::shelf::state::PagedKVPoolFP8View;
using ::shelf::state::PagedKVPoolRotG4View;
using ::shelf::state::PagedKVPoolSrKVView;
using ::shelf::runtime::KernelId;

}  // namespace

Result<KvAppendResolvedArgs> resolve_kv_append_args_direct(
    uint32_t layer,
    const bf16_t* k_input,
    uint32_t k_row_stride,
    const bf16_t* v_input,
    uint32_t v_row_stride,
    uint32_t features,
    uint32_t expected_head_dim,
    const HostExecutionContext& ctx) {
    if (features == 0u || k_input == nullptr || v_input == nullptr)
        return Status::invalid_state("kv-append: invalid input buffer", __FILE__, __LINE__);
    if (k_row_stride < features || v_row_stride < features)
        return Status::invalid_state("kv-append: row_stride < feature_count", __FILE__, __LINE__);

    const uint32_t rows = ctx.actual_rows;
    if (rows > 0u) {
        if (ctx.row_sequence_slots == nullptr || ctx.row_positions == nullptr)
            return Status::invalid_state("kv-append: row metadata null", __FILE__, __LINE__);
    }

    const auto& bt = ctx.model_state.block_table;
    if (bt.block_tables == nullptr || bt.max_sequences == 0u || bt.block_table_stride == 0u)
        return Status::invalid_state("kv-append: block table invalid", __FILE__, __LINE__);

    const uint32_t dtype_raw = ctx.model_state.kv_dtype;
    if (dtype_raw > static_cast<uint32_t>(::shelf::kernel::KVCacheDType::SR_KV))
        return Status::invalid_state("kv-append: unknown KV dtype", __FILE__, __LINE__);
    const ::shelf::kernel::KVCacheDType kv_dtype =
        static_cast<::shelf::kernel::KVCacheDType>(dtype_raw);
    const bool fp8 = kv_dtype == ::shelf::kernel::KVCacheDType::FP8_E4M3;
    const bool rotg4 = kv_dtype == ::shelf::kernel::KVCacheDType::ROTG4;
    const bool sr_kv = kv_dtype == ::shelf::kernel::KVCacheDType::SR_KV;

    KvAppendResolvedArgs out;
    out.kv_dtype = kv_dtype;

    uint32_t page_tokens = 0, num_pages = 0, num_layers = 0, kv_heads = 0, head_dim = 0;
    uint32_t ept = 0, epp = 0, epl = 0;
    if (sr_kv) {
        const PagedKVPoolSrKVView& kv = ctx.model_state.kv_sr_kv;
        if (kv.k_pool == nullptr || kv.v_pool == nullptr)
            return Status::invalid_state("kv-append: SR-KV pool null", __FILE__, __LINE__);
        page_tokens = kv.page_tokens; num_pages = kv.num_pages;
        num_layers = kv.num_attention_layers; kv_heads = kv.kv_heads; head_dim = kv.head_dim;
        ept = kv.kv_heads * kv.head_dim;
        epp = kv.page_tokens * ept;
        epl = kv.num_pages * epp;
        out.k_sr_kv_pool = kv.k_pool; out.v_sr_kv_pool = kv.v_pool;
        out.k_sr_kv_sink_pool = kv.k_sink_pool; out.v_sr_kv_sink_pool = kv.v_sink_pool;
        out.sr_kv_page_sink_ids = kv.page_sink_ids;
        out.sr_kv_stats_pool = kv.stats_pool;
        out.sr_kv_stats_state = kv.stats_state;
        out.sr_kv_sink_slots = kv.sink_slots;
        out.sr_kv_sink_slot_tokens = kv.sink_slot_tokens;
        out.sr_kv_rotary_dim =
            (ctx.rope_table_stride > 0u && ctx.rope_table_stride * 2u <= head_dim)
                ? (ctx.rope_table_stride * 2u)
                : head_dim;
        out.sr_kv_format = kv.format;
    } else if (rotg4) {
        const PagedKVPoolRotG4View& kv = ctx.model_state.kv_rotg4;
        if (kv.k_pool == nullptr || kv.v_pool == nullptr)
            return Status::invalid_state("kv-append: RotG4 pool null", __FILE__, __LINE__);
        page_tokens = kv.page_tokens; num_pages = kv.num_pages;
        num_layers = kv.num_attention_layers; kv_heads = kv.kv_heads; head_dim = kv.head_dim;
        ept = kv.kv_heads * kv.head_dim;
        epp = kv.page_tokens * ept;
        epl = kv.num_pages * epp;
        out.k_rotg4_pool = kv.k_pool; out.v_rotg4_pool = kv.v_pool;
        out.k_rotg4_host_pool = kv.k_host_pool; out.v_rotg4_host_pool = kv.v_host_pool;
        out.rotg4_vram_num_pages = kv.vram_num_pages != 0u ? kv.vram_num_pages : kv.num_pages;
        out.rotg4_host_num_pages = kv.host_num_pages;
        out.far_lru = kv.far_lru;
        out.k_rotg4_sink_pool = kv.k_sink_pool; out.v_rotg4_sink_pool = kv.v_sink_pool;
        out.rotg4_page_sink_ids = kv.page_sink_ids;
        out.rotg4_sink_slots = kv.sink_slots;
        out.rotg4_sink_slot_tokens = kv.sink_slot_tokens;
        out.rotg4_format = kv.format;
    } else if (fp8) {
        const PagedKVPoolFP8View& kv = ctx.model_state.kv_fp8;
        if (kv.k_pool == nullptr || kv.v_pool == nullptr ||
            kv.k_scale_pool == nullptr || kv.v_scale_pool == nullptr)
            return Status::invalid_state("kv-append: fp8 pool null", __FILE__, __LINE__);
        page_tokens = kv.page_tokens; num_pages = kv.num_pages;
        num_layers = kv.num_attention_layers; kv_heads = kv.kv_heads; head_dim = kv.head_dim;
        ept = kv.elems_per_token; epp = kv.elems_per_page; epl = kv.elems_per_layer;
        out.k_fp8_pool = kv.k_pool; out.v_fp8_pool = kv.v_pool;
        out.k_scale_pool = kv.k_scale_pool; out.v_scale_pool = kv.v_scale_pool;
    } else {
        const PagedKVPoolBF16View& kv = ctx.model_state.kv_bf16;
        if (kv.k_pool == nullptr || kv.v_pool == nullptr)
            return Status::invalid_state("kv-append: bf16 pool null", __FILE__, __LINE__);
        page_tokens = kv.page_tokens; num_pages = kv.num_pages;
        num_layers = kv.num_attention_layers; kv_heads = kv.kv_heads; head_dim = kv.head_dim;
        ept = kv.elems_per_token; epp = kv.elems_per_page; epl = kv.elems_per_layer;
        out.k_bf16_pool = kv.k_pool; out.v_bf16_pool = kv.v_pool;
    }

    if (page_tokens == 0u || num_pages == 0u || num_layers == 0u || kv_heads == 0u || head_dim == 0u)
        return Status::invalid_state("kv-append: pool geometry invalid", __FILE__, __LINE__);
    if (layer >= num_layers)
        return Status::invalid_state("kv-append: layer out of range", __FILE__, __LINE__);
    if (expected_head_dim != head_dim)
        return Status::invalid_state("kv-append: group_size != head_dim", __FILE__, __LINE__);

    const uint64_t exp_ept = static_cast<uint64_t>(kv_heads) * head_dim;
    const uint64_t exp_epp = static_cast<uint64_t>(page_tokens) * exp_ept;
    const uint64_t exp_epl = static_cast<uint64_t>(num_pages) * exp_epp;
    if (exp_ept != static_cast<uint64_t>(features))
        return Status::invalid_state("kv-append: features != kv_heads*head_dim", __FILE__, __LINE__);
    if (static_cast<uint64_t>(ept) != exp_ept || static_cast<uint64_t>(epp) != exp_epp ||
        static_cast<uint64_t>(epl) != exp_epl)
        return Status::invalid_state("kv-append: pool stride inconsistent", __FILE__, __LINE__);
    if (exp_ept > UINT32_MAX || exp_epp > UINT32_MAX || exp_epl > UINT32_MAX)
        return Status::invalid_state("kv-append: pool exceeds uint32", __FILE__, __LINE__);

    auto& c = out.common;
    c.k_input = k_input;
    c.v_input = v_input;
    c.k_row_stride = k_row_stride;
    c.v_row_stride = v_row_stride;
    c.row_sequence_slots = ctx.row_sequence_slots;
    c.row_positions = ctx.row_positions;
    c.block_tables = bt.block_tables;
    c.block_table_stride = bt.block_table_stride;
    c.max_sequences = bt.max_sequences;
    c.rows = rows;
    c.layer = layer;
    c.page_tokens = page_tokens;
    c.num_pages = num_pages;
    c.num_attention_layers = num_layers;
    c.kv_heads = kv_heads;
    c.head_dim = head_dim;
    c.elems_per_token = ept;
    c.elems_per_page = epp;
    c.elems_per_layer = epl;
    return out;
}

namespace {

PhysicalResolveStatus resolve_kv_append_physical_from_args(
    const KvAppendResolvedArgs& a, PhysicalKvAppendLaunch& out,
    bool allow_generic_fallback = false) {
    out = PhysicalKvAppendLaunch{};
    if (a.common.rows == 0u) return PhysicalResolveStatus::Skipped;
    KvAppendSelectorInput si;
    si.kv_dtype = a.kv_dtype;
    si.rows = a.common.rows;
    si.kv_heads = a.common.kv_heads;
    si.head_dim = a.common.head_dim;
    si.page_tokens = a.common.page_tokens;
    if (!allow_generic_fallback &&
        select_kv_append_implementation(si) != KvAppendImplementation::Optimized)
        return PhysicalResolveStatus::NotApplicable;

    out.common = a.common;
    switch (a.kv_dtype) {
        case ::shelf::kernel::KVCacheDType::BF16:
            out.variant = PhysicalKvAppendVariant::Bf16;
            out.k_pool = reinterpret_cast<uint64_t>(a.k_bf16_pool);
            out.v_pool = reinterpret_cast<uint64_t>(a.v_bf16_pool);
            break;
        case ::shelf::kernel::KVCacheDType::FP8_E4M3:
            out.variant = PhysicalKvAppendVariant::Fp8E4M3;
            out.k_pool = reinterpret_cast<uint64_t>(a.k_fp8_pool);
            out.v_pool = reinterpret_cast<uint64_t>(a.v_fp8_pool);
            out.k_scale_pool = reinterpret_cast<uint64_t>(a.k_scale_pool);
            out.v_scale_pool = reinterpret_cast<uint64_t>(a.v_scale_pool);
            break;
        case ::shelf::kernel::KVCacheDType::ROTG4:
            out.variant = PhysicalKvAppendVariant::RotG4;
            out.k_pool = reinterpret_cast<uint64_t>(a.k_rotg4_pool);
            out.v_pool = reinterpret_cast<uint64_t>(a.v_rotg4_pool);
            out.k_host_pool = reinterpret_cast<uint64_t>(a.k_rotg4_host_pool);
            out.v_host_pool = reinterpret_cast<uint64_t>(a.v_rotg4_host_pool);
            out.vram_num_pages = a.rotg4_vram_num_pages;
            out.host_num_pages = a.rotg4_host_num_pages;
            out.far_lru = a.far_lru;
            out.k_extra_pool = reinterpret_cast<uint64_t>(a.k_rotg4_sink_pool);
            out.v_extra_pool = reinterpret_cast<uint64_t>(a.v_rotg4_sink_pool);
            out.page_sink_ids = reinterpret_cast<uint64_t>(a.rotg4_page_sink_ids);
            out.sink_slots = a.rotg4_sink_slots;
            out.sink_slot_tokens = a.rotg4_sink_slot_tokens;
            out.rotg4_format = a.rotg4_format;
            break;
        case ::shelf::kernel::KVCacheDType::SR_KV:
            out.variant = PhysicalKvAppendVariant::SrKv;
            out.k_pool = reinterpret_cast<uint64_t>(a.k_sr_kv_pool);
            out.v_pool = reinterpret_cast<uint64_t>(a.v_sr_kv_pool);
            out.k_extra_pool = reinterpret_cast<uint64_t>(a.k_sr_kv_sink_pool);
            out.v_extra_pool = reinterpret_cast<uint64_t>(a.v_sr_kv_sink_pool);
            out.page_sink_ids = reinterpret_cast<uint64_t>(a.sr_kv_page_sink_ids);
            out.sr_kv_stats_pool = reinterpret_cast<uint64_t>(a.sr_kv_stats_pool);
            out.sr_kv_stats_state = reinterpret_cast<uint64_t>(a.sr_kv_stats_state);
            out.sr_kv_rotary_dim = a.sr_kv_rotary_dim;
            out.sink_slots = a.sr_kv_sink_slots;
            out.sink_slot_tokens = a.sr_kv_sink_slot_tokens;
            out.sr_kv_format = a.sr_kv_format;
            break;
        default:
            return PhysicalResolveStatus::NotApplicable;
    }
    out.grid = static_cast<uint32_t>(
        static_cast<uint64_t>(a.common.rows) * a.common.kv_heads);
    const uint32_t chunks = (a.common.head_dim + 3u) / 4u;
    out.workgroup = chunks <= 32u ? 32u
                   : chunks <= 64u ? 64u
                   : chunks <= 128u ? 128u
                                    : 256u;
    return PhysicalResolveStatus::Applicable;
}

}  // namespace

Status direct_kv_append(
    uint32_t layer,
    const bf16_t* k_input,
    uint32_t k_row_stride,
    const bf16_t* v_input,
    uint32_t v_row_stride,
    uint32_t features,
    uint32_t head_dim,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (ctx.actual_rows == 0u) return Status::make_ok();
    const auto resolved = resolve_kv_append_args_direct(
        layer, k_input, k_row_stride, v_input, v_row_stride, features, head_dim, ctx);
    if (!resolved.ok()) return resolved.status();
    PhysicalKvAppendLaunch launch{};
    const PhysicalResolveStatus st =
        resolve_kv_append_physical_from_args(resolved.value(), launch, true);
    if (st == PhysicalResolveStatus::Skipped) return Status::make_ok();
    if (st != PhysicalResolveStatus::Applicable) {
        return Status::unsupported("direct kv-append: unsupported configuration",
                                   __FILE__, __LINE__);
    }
    const hipError_t herr = launch_kv_append_physical(launch, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("direct kv-append launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1);
    record_optimized_op();
    return Status::make_ok();
}

hipError_t launch_kv_append_physical(const PhysicalKvAppendLaunch& d,
                                     hipStream_t stream) {
    switch (d.variant) {
        case PhysicalKvAppendVariant::Bf16:
            return ::shelf::kernel::launch_kv_append_bf16(
                d.common, reinterpret_cast<::shelf::bf16_t*>(d.k_pool),
                reinterpret_cast<::shelf::bf16_t*>(d.v_pool), stream);
        case PhysicalKvAppendVariant::Fp8E4M3:
            return ::shelf::kernel::launch_kv_append_fp8_e4m3(
                d.common,
                reinterpret_cast<::shelf::kernel::fp8e4m3_storage_t*>(d.k_pool),
                reinterpret_cast<::shelf::kernel::fp8e4m3_storage_t*>(d.v_pool),
                reinterpret_cast<float*>(d.k_scale_pool),
                reinterpret_cast<float*>(d.v_scale_pool), stream);
        case PhysicalKvAppendVariant::RotG4:
            return ::shelf::kernel::launch_kv_append_rotg4(
                d.common, reinterpret_cast<uint8_t*>(d.k_pool),
                reinterpret_cast<uint8_t*>(d.v_pool),
                reinterpret_cast<uint16_t*>(d.k_extra_pool),
                reinterpret_cast<uint16_t*>(d.v_extra_pool),
                reinterpret_cast<const uint32_t*>(d.page_sink_ids),
                d.sink_slots, d.sink_slot_tokens, d.rotg4_format, stream,
                ::shelf::kernel::RotG4HostPoolView{
                    reinterpret_cast<uint8_t*>(d.k_host_pool),
                    reinterpret_cast<uint8_t*>(d.v_host_pool),
                    d.vram_num_pages,
                    d.host_num_pages, d.far_lru});
        case PhysicalKvAppendVariant::SrKv:
            return ::shelf::kernel::launch_kv_append_sr_kv(
                d.common,
                ::shelf::kernel::SrKvAppendDeviceView{
                    reinterpret_cast<uint8_t*>(d.k_pool),
                    reinterpret_cast<uint8_t*>(d.v_pool),
                    reinterpret_cast<uint16_t*>(d.k_extra_pool),
                    reinterpret_cast<uint16_t*>(d.v_extra_pool),
                    reinterpret_cast<const uint32_t*>(d.page_sink_ids),
                    reinterpret_cast<float*>(d.sr_kv_stats_pool),
                    reinterpret_cast<uint32_t*>(d.sr_kv_stats_state),
                    d.sink_slots, d.sink_slot_tokens, d.sr_kv_rotary_dim, d.sr_kv_format},
                stream);
        default:
            return hipErrorNotSupported;
    }
}

}  // namespace shelf::execution
