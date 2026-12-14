#pragma once

#include <shelf/inference/execution/program_executor.h>

namespace shelf::qwen4 {

struct Qwen4_35bMegakernelCache;
bool mcu_batch_decode_eligible(const execution::HostExecutionContext& ctx) noexcept;
Status release_qwen4_35b_mcu_batch(void* cache) noexcept;
uint64_t qwen4_35b_mcu_batch_steps(const Qwen4_35bMegakernelCache* cache) noexcept;

Status destroy_qwen4_35b_megakernel_cache(Qwen4_35bMegakernelCache* cache) noexcept;
Status destroy_qwen4_35b_megakernel_cache_opaque(void* cache) noexcept;

uint64_t qwen4_35b_megakernel_program_fingerprint(
    const runtime::Program& program,
    const execution::HostExecutionContext& ctx) noexcept;

bool qwen4_35b_megakernel_graph_compatible(
    const runtime::Program& program,
    const execution::HostExecutionContext& ctx,
    uint64_t program_fingerprint);

Status copy_qwen4_35b_megakernel_last_block_mask(
    const Qwen4_35bMegakernelCache* cache,
    void* dst,
    size_t bytes,
    hipStream_t stream) noexcept;

bool qwen4_35b_megakernel_eligible(const execution::HostExecutionContext& ctx);
uint32_t qwen4_35b_verify_batch_row_budget(uint32_t kv_dtype) noexcept;
Result<bool> try_qwen4_35b_megakernel(const runtime::Program& program,
                                      execution::HostExecutionContext& ctx,
                                      hipStream_t stream,
                                      size_t* out_tail_begin = nullptr,
                                      runtime::TpBarrierHook* group = nullptr);
Result<bool> try_qwen4_35b_megakernel_single(const runtime::Program& program,
                                             execution::HostExecutionContext& ctx,
                                             hipStream_t stream);
Result<bool> try_qwen4_35b_megakernel_tp(const runtime::Program& program,
                                         execution::HostExecutionContext& ctx,
                                         hipStream_t stream,
                                         size_t* out_tail_begin,
                                         runtime::TpBarrierHook* group);

struct Qwen4FlashNextMegakernelCache;

Status destroy_qwen4_flashnext_megakernel_cache(Qwen4FlashNextMegakernelCache* cache) noexcept;
Status destroy_qwen4_flashnext_megakernel_cache_opaque(void* cache) noexcept;

uint64_t qwen4_flashnext_megakernel_program_fingerprint(
    const runtime::Program& program,
    const execution::HostExecutionContext& ctx) noexcept;

bool qwen4_flashnext_megakernel_graph_compatible(
    const runtime::Program& program,
    const execution::HostExecutionContext& ctx,
    uint64_t program_fingerprint);

bool qwen4_flashnext_megakernel_eligible(const execution::HostExecutionContext& ctx);
uint32_t qwen4_flashnext_verify_batch_row_budget(uint32_t kv_dtype) noexcept;
Result<bool> try_qwen4_flashnext_megakernel(const runtime::Program& program,
                                            execution::HostExecutionContext& ctx,
                                            hipStream_t stream,
                                            size_t* out_tail_begin = nullptr,
                                            runtime::TpBarrierHook* group = nullptr);
Result<bool> try_qwen4_flashnext_megakernel_single(const runtime::Program& program,
                                                   execution::HostExecutionContext& ctx,
                                                   hipStream_t stream);
Result<bool> try_qwen4_flashnext_megakernel_tp(const runtime::Program& program,
                                               execution::HostExecutionContext& ctx,
                                               hipStream_t stream,
                                               size_t* out_tail_begin,
                                               runtime::TpBarrierHook* group);

}
