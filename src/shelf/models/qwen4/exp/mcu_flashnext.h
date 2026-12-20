#pragma once

#include <shelf/core/status.h>
#include <shelf/inference/execution/program_executor.h>
#include <shelf/kernels/fused/qwen4_flashnext/mcu_abi.h>
#include <shelf/kernels/fused/qwen4_flashnext/megakernel.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/program/program.h>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace shelf::qwen4 {

struct McuFlashNextRuntime;

bool mcu_flashnext_enabled(int device = -1) noexcept;
bool mcu_flashnext_eligible(const ::shelf::execution::HostExecutionContext& ctx) noexcept;

struct McuFlashNextStats {
    uint64_t epochs = 0u;
    uint64_t burst_epochs = 0u;
    uint64_t burst_total_steps = 0u;
    uint64_t chained_lm_head_epochs = 0u;
    uint64_t mtp_commit_epochs = 0u;
    uint64_t mtp_batch_commit_epochs = 0u;
    uint64_t resident_starts = 0u;
    uint64_t host_doorbell_kicks = 0u;
    uint32_t decode_grid = 0u;
    uint32_t verify_grid = 0u;
    bool shared_wgp = false;
    bool resident_active = false;
};

struct McuFlashNextLmHeadPlan {
    bool valid = false;
    bool is_exl3 = false;
    const uint16_t* hidden = nullptr;
    uint16_t* output_hidden_out = nullptr;
    const uint8_t* codes = nullptr;
    const uint16_t* scales = nullptr;
    const uint32_t* trellis = nullptr;
    const uint16_t* suh = nullptr;
    const uint16_t* svh = nullptr;
    const void* rate_blocks = nullptr;
    uint32_t rate_x2 = 0u;
    uint32_t mul_scale_mode = 0u;
    uint32_t nmajor = 0u;
    const uint32_t* output_row_indices = nullptr;
    int32_t* out_tokens = nullptr;
    int32_t* out_tokens_host = nullptr;
    uint32_t rows = 0u;
    uint32_t max_input_rows = 0u;
    uint32_t hidden_size = 0u;
    uint32_t hidden_row_stride = 0u;
    uint32_t vocab = 0u;
    uint32_t vocab_offset = 0u;
    uint32_t num_blocks = 0u;
};

Result<bool> try_qwen4_flashnext_mcu_execute(
    McuFlashNextRuntime*& rt,
    const ::shelf::kernel::Qwen4FlashNextMegakernelArgs& args,
    bool use_multi,
    bool retain_resident,
    hipStream_t stream,
    const McuFlashNextLmHeadPlan* chained_lm_head = nullptr,
    bool* out_tail_executed = nullptr,
    ::shelf::runtime::gpu_mcu::McuMultiReqBurstContext* burst = nullptr,
    const ::shelf::execution::HostExecutionContext* burst_ctx = nullptr,
    bool* out_burst_executed = nullptr,
    ::shelf::runtime::TpBarrierHook* group = nullptr);

Result<bool> probe_qwen4_flashnext_mcu_plan(
    const ::shelf::runtime::Program& program,
    const ::shelf::execution::HostExecutionContext& ctx,
    size_t tail_begin,
    const uint16_t* final_hidden,
    McuFlashNextLmHeadPlan& out_plan);

Result<uint32_t> submit_qwen4_flashnext_mcu_mtp_commit(
    void* cache_opaque,
    const ::shelf::runtime::ExecutorConfig::McuMtpCommitRequest& req);
Status wait_qwen4_flashnext_mcu_mtp_commit(
    void* cache_opaque,
    uint32_t epoch,
    uint32_t timeout_ms);

Result<uint32_t> submit_qwen4_flashnext_mcu_mtp_batch_commit(
    void* cache_opaque,
    const ::shelf::runtime::ExecutorConfig::McuMtpBatchCommitRequest& req);
Status wait_qwen4_flashnext_mcu_mtp_batch_commit(
    void* cache_opaque,
    uint32_t epoch,
    uint32_t timeout_ms);

Status release_qwen4_flashnext_mcu_runtime(McuFlashNextRuntime* rt) noexcept;
Status destroy_qwen4_flashnext_mcu_runtime(McuFlashNextRuntime*& rt) noexcept;
McuFlashNextStats get_qwen4_flashnext_mcu_stats(const McuFlashNextRuntime* rt) noexcept;

// Exposed for cache release hook on ExecutorConfig::custom_decode
Status release_qwen4_flashnext_mcu_opaque(void* cache_opaque) noexcept;
McuFlashNextRuntime* get_qwen4_flashnext_mcu_runtime_from_cache(void* cache_opaque) noexcept;

}
