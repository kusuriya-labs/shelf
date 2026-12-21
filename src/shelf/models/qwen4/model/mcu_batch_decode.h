#pragma once

#include <shelf/core/status.h>
#include <shelf/inference/execution/program_executor.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/megakernel.h>
#include <shelf/runtime/program/program.h>
#include <shelf/runtime/tp/tp_execution.h>
#include <hip/hip_runtime.h>

#include <cstddef>

namespace shelf::qwen4 {

Status warmup_qwen4_35b_mcu_batch_decode(int device, void*& runtime);

Result<bool> try_launch_qwen4_35b_mcu_batch_decode(
    const ::shelf::runtime::Program& program,
    size_t tail_begin,
    const ::shelf::kernel::Qwen4_35bMegakernelArgs& base_args,
    ::shelf::execution::HostExecutionContext& ctx,
    hipStream_t stream,
    void*& runtime,
    bool& tail_executed,
    ::shelf::runtime::TpBarrierHook* group = nullptr,
    const ::shelf::runtime::WeightSlot* direct_lm_w = nullptr);

Status pause_qwen4_35b_mcu_batch_decode(void* runtime) noexcept;

Status shutdown_qwen4_35b_mcu_batch_decode(void*& runtime) noexcept;

}
