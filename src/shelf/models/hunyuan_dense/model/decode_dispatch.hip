#include <shelf/models/hunyuan_dense/model/decode_dispatch.h>

namespace shelf::hunyuan_dense {

bool hunyuan_decode_graph_eligible(const execution::HostExecutionContext& ctx) {
    return ctx.role == runtime::ExecutionRole::Decode &&
           ctx.actual_rows >= 1u && ctx.actual_rows <= 2048u &&
           ctx.num_requests == ctx.actual_rows &&
           ctx.num_decode_requests == ctx.actual_rows &&
           ctx.num_prefill_requests == 0u && ctx.num_verify_requests == 0u &&
           !ctx.tp_active && !ctx.value_trace && ctx.layer_override_count == 0u &&
           !ctx.rope_positions && !ctx.spec.tree_anc_offsets &&
           !ctx.spec.tree_anc_positions && !ctx.spec.tree_committed_end &&
           !ctx.spec.tree_committed_end_rows && !ctx.spec.tree_row_parent;
}

}
