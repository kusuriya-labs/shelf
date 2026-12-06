#pragma once

#include <shelf/inference/execution/program_executor.h>

namespace shelf::execution {

struct Qwen4_35bMegakernelCache;

Status destroy_qwen4_35b_megakernel_cache(Qwen4_35bMegakernelCache* cache) noexcept;
Status destroy_qwen4_35b_megakernel_cache_opaque(void* cache) noexcept;

uint64_t qwen4_35b_megakernel_program_fingerprint(
    const runtime::Program& program,
    const HostExecutionContext& ctx) noexcept;

bool qwen4_35b_megakernel_graph_compatible(
    const runtime::Program& program, const HostExecutionContext& ctx,
    uint64_t program_fingerprint);

Status copy_qwen4_35b_megakernel_last_block_mask(
    const Qwen4_35bMegakernelCache* cache,
    void* dst,
    size_t bytes,
    hipStream_t stream) noexcept;

// The caller decides whether this program is a Qwen4 35B decode (from its own resolved
// config); the kernel side re-checks the shape, encoding and batch conditions only.
bool qwen4_35b_megakernel_eligible(const HostExecutionContext& ctx);
Result<bool> try_qwen4_35b_megakernel(const runtime::Program& program,
                                      HostExecutionContext& ctx, hipStream_t stream,
                                      size_t* out_tail_begin = nullptr,
                                      runtime::TpBarrierHook* group = nullptr);

}  // namespace shelf::execution
