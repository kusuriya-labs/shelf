#pragma once

#include <shelf/core/status.h>
#include <shelf/inference/execution/program_executor.h>
#include <shelf/kernels/fused/qwen4_35b/megakernel.h>
#include <shelf/runtime/program/program.h>
#include <hip/hip_runtime.h>

#include <cstddef>

namespace shelf::qwen4 {

bool mcu_mtp_verify_enabled() noexcept;

Status warmup_qwen4_35b_mcu_mtp_verify(int device, void*& runtime);

Result<bool> try_launch_qwen4_35b_mcu_mtp_verify(
    const ::shelf::runtime::Program& program,
    size_t tail_begin,
    const ::shelf::kernel::Qwen4_35bMegakernelArgs& base_verify_args,
    ::shelf::execution::HostExecutionContext& ctx,
    hipStream_t stream);

Status shutdown_qwen4_35b_mcu_mtp_verify(void* runtime) noexcept;

}
