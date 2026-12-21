#pragma once

#include <shelf/core/status.h>
#include <shelf/inference/execution/program_executor.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/megakernel.h>
#include <shelf/components/gpu_mcu/sampling/in_wgp_json_dfa.h>
#include <shelf/runtime/program/program.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace shelf::qwen4 {

bool mcu_mtp_verify_enabled() noexcept;
bool mcu_mtp_verify_resident_active() noexcept;
uint64_t mcu_mtp_verify_fsm_start_count() noexcept;

bool mcu_in_wgp_env_constraints_enabled() noexcept;
Status prepare_mcu_sampling(void* runtime, std::vector<int32_t> stops, uint32_t vocab,
                            ::shelf::runtime::gpu_mcu::sampling::InWgpSamplingState& state,
                            uint32_t& version, uint32_t& accept_state);

Result<::shelf::runtime::gpu_mcu::sampling::CompiledInWgpDfa>
compile_qwen4_json_object_dfa_from_tokenizer(
    const std::string& tokenizer_json_path,
    std::span<const int32_t> stop_tokens,
    uint32_t vocab_size_override = 0u,
    uint32_t max_table_bytes = ::shelf::runtime::gpu_mcu::sampling::kInWgpDefaultDfaMaxTableBytes);

Status warmup_qwen4_35b_mcu_mtp_verify(int device, void*& runtime);
Status release_qwen4_35b_mcu_mtp_verify(void* runtime) noexcept;
bool is_qwen4_35b_mcu_mtp_verify_resident(void* runtime) noexcept;
uint32_t set_qwen4_35b_mcu_mtp_max_loop_rounds(void* runtime, uint32_t max_rounds) noexcept;
::shelf::execution::McuMtpSamplingOverride set_qwen4_35b_mcu_mtp_sampling_override(
    void* runtime, ::shelf::execution::McuMtpSamplingOverride override_cfg) noexcept;

Result<bool> try_launch_qwen4_35b_mcu_mtp_verify(
    const ::shelf::runtime::Program& program,
    size_t tail_begin,
    const ::shelf::kernel::Qwen4_35bMegakernelArgs& base_verify_args,
    ::shelf::execution::HostExecutionContext& ctx,
    hipStream_t stream,
    const ::shelf::runtime::WeightSlot* direct_lm_w = nullptr,
    const ::shelf::bf16_t* const* direct_qsa_k_norms = nullptr,
    uint32_t direct_qsa_k_norm_count = 0u);

Status shutdown_qwen4_35b_mcu_mtp_verify(void* runtime) noexcept;

}
