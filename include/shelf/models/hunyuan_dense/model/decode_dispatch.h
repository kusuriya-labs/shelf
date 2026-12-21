#pragma once

#include <shelf/inference/execution/execution_context.h>

namespace shelf::hunyuan_dense {

bool hunyuan_decode_graph_eligible(const execution::HostExecutionContext& ctx);

}
