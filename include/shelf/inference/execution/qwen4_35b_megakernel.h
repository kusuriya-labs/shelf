#pragma once

#include <shelf/inference/execution/program_executor.h>

#include <string_view>

namespace shelf::execution {

struct Qwen4_35bMegakernelCache;

Status destroy_qwen4_35b_megakernel_cache(Qwen4_35bMegakernelCache* cache) noexcept;

uint64_t qwen4_35b_megakernel_program_fingerprint(
    const runtime::Program& program,
    const HostExecutionContext& ctx) noexcept;

bool qwen4_35b_megakernel_graph_compatible(
    std::string_view declared_model_type,
    const runtime::Program& program,
    const HostExecutionContext& ctx,
    uint64_t program_fingerprint);

Status copy_qwen4_35b_megakernel_last_block_mask(
    const Qwen4_35bMegakernelCache* cache,
    void* dst,
    size_t bytes,
    hipStream_t stream) noexcept;

bool qwen4_35b_megakernel_eligible(std::string_view declared_model_type,
                                   const HostExecutionContext& ctx);
Result<bool> try_qwen4_35b_megakernel(std::string_view declared_model_type,
                                      const runtime::Program& program,
                                      HostExecutionContext& ctx,
                                      hipStream_t stream);

}  // namespace shelf::execution
