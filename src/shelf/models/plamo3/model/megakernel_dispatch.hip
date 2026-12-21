#include <shelf/models/plamo3/model/megakernel_dispatch.h>
#include <shelf/models/plamo3/kernels/megakernel.h>

#include <cstdlib>
#include <cstring>

namespace shelf::plamo3 {
namespace {

bool enabled(const char* name) {
    const char* value = std::getenv(name);
    return value == nullptr || std::strcmp(value, "0") != 0;
}

}

bool plamo3_megakernel_eligible(const execution::HostExecutionContext& ctx) {
    const char* kernel_mode = std::getenv("SHELF_QWEN35_KERNEL_MODE");
    const bool plain_decode =
        ctx.prefix_capture_count == 0u && ctx.prefix_capture_targets == nullptr &&
        ctx.mcu_mtp_tail == nullptr && ctx.cpu_moe == nullptr &&
        ctx.mm_embed_count == 0u && ctx.mm_embed_rows == nullptr && ctx.mm_embeds == nullptr &&
        ctx.mrope_pos_3d == nullptr && ctx.tp_size <= 1u &&
        ctx.spec.qsa_replay.rows == 0u && ctx.spec.qsa_replay.row_map == nullptr &&
        ctx.spec.qsa_replay.positions == nullptr &&
        ctx.spec.gdn_spec_history.conv_history == nullptr &&
        ctx.spec.gdn_spec_history.recurrent_history == nullptr &&
        ctx.spec.gdn_spec_history.recurrent_capture_mask == nullptr &&
        ctx.spec.gdn_spec_history.capture_rows == 0u &&
        ctx.spec.gdn_compact.delta == nullptr && ctx.spec.gdn_compact.k == nullptr &&
        ctx.spec.gdn_compact.a == nullptr && ctx.spec.gdn_compact.defer_state_store == 0u &&
        ctx.spec.gdn_compact.force_tree_chunk == 0u &&
        ctx.spec.qsa_spec_history.partial == nullptr && ctx.spec.qsa_spec_history.counts == nullptr &&
        ctx.spec.qsa_spec_history.key_journal == nullptr && ctx.spec.qsa_spec_history.rows == 0u &&
        ctx.spec.ple_conv_history.store == nullptr && ctx.spec.ple_conv_history.rows == 0u;
    return plain_decode && enabled("SHELF_PLAMO3_MEGAKERNEL") &&
        (kernel_mode == nullptr || kernel_mode[0] == '\0' || std::strcmp(kernel_mode, "auto") == 0) &&
        ctx.role == runtime::ExecutionRole::Decode && ctx.actual_rows == 1u && ctx.num_requests == 1u &&
        ctx.num_decode_requests == 1u && ctx.num_verify_requests == 0u && ctx.num_prefill_requests == 0u &&
        ctx.splitk_tuning_rows == 0u && ctx.attention_tuning_rows == 0u &&
        ctx.spec.max_visible_tokens > 0u && ctx.spec.max_visible_tokens <= kernel::kPlamo3MaxVisible &&
        !ctx.spec.tree_anc_offsets && !ctx.spec.tree_anc_positions && !ctx.spec.tree_committed_end &&
        !ctx.spec.tree_committed_end_rows && !ctx.spec.tree_row_parent && !ctx.rope_positions &&
        !ctx.tp_active && !ctx.value_trace && ctx.layer_override_count == 0u &&
        ctx.model_state.kv_dtype == static_cast<uint32_t>(kernel::KVCacheDType::BF16);
}

}
