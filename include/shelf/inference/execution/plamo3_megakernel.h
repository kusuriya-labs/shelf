#pragma once

#include <shelf/inference/execution/program_executor.h>

namespace shelf::execution {

bool plamo3_megakernel_eligible(const HostExecutionContext&);
Result<bool> try_plamo3_megakernel(const runtime::Program&, HostExecutionContext&, hipStream_t);

}
