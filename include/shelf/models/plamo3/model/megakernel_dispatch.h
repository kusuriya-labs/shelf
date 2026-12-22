#pragma once

#include <shelf/inference/execution/execution_context.h>

namespace shelf::plamo3 {

bool plamo3_megakernel_eligible(const execution::HostExecutionContext& ctx);

}
