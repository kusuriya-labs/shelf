#pragma once

#include <shelf/inference/execution/program_executor.h>

namespace shelf::hunyuan_dense {

bool hunyuan_decode_graph_eligible(const execution::HostExecutionContext& ctx);

}
