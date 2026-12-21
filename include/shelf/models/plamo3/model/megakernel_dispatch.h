#pragma once

#include <shelf/inference/execution/program_executor.h>

namespace shelf::plamo3 {

bool plamo3_megakernel_eligible(const execution::HostExecutionContext& ctx);

}
