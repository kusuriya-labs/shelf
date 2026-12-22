#pragma once

#include <shelf/inference/execution/execution_context.h>

#include <cstdint>

namespace shelf::runtime {
struct DFlash2AdaptiveCostProfile;
}

namespace shelf::hunyuan_dense {

bool hunyuan_decode_graph_eligible(const execution::HostExecutionContext& ctx);
uint32_t hunyuan_verify_batch_row_budget(uint32_t kv_dtype) noexcept;
const runtime::DFlash2AdaptiveCostProfile* hunyuan_dflash2_adaptive_profile() noexcept;

}
