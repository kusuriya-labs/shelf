#pragma once

#include <shelf/models/qwen35/weights/tp_rank_model.h>
#include <shelf/runtime/tp/tensor_parallel.h>

namespace shelf::qwen35::runtime {

using ::shelf::runtime::DrafterFootprintFn;
using ::shelf::runtime::MtpBatchReserveConfig;
using ::shelf::runtime::MtpBatchReserveFn;
using ::shelf::runtime::PrivateWeightLoader;
using ::shelf::runtime::TpCoordinator;
using ::shelf::runtime::TpCoordinatorConfig;
using ::shelf::runtime::TpRankMemoryPlan;
using ::shelf::runtime::TpRankRuntime;
using ::shelf::runtime::TpRankRuntimeConfig;

}  // namespace shelf::qwen35::runtime
