#pragma once

#include <shelf/inference/execution/program_executor.h>

namespace shelf::plamo3 {

bool plamo3_megakernel_eligible(const execution::HostExecutionContext& ctx);
Result<bool> try_plamo3_megakernel(const runtime::Program& program,
                                   execution::HostExecutionContext& ctx,
                                   hipStream_t stream);

}
