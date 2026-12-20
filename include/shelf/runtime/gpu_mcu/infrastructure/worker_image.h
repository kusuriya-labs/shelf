#pragma once

#include <cstddef>
#include <cstdint>

namespace shelf::runtime::gpu_mcu {

inline constexpr const char* kGpuMcuProbeWorkerSymbol = "shelf_gpu_mcu_probe_worker";
inline constexpr const char* kGpuMcuFsmKernelSymbol = "shelf_gpu_mcu_fsm_kernel";

inline constexpr const char* kGpuMcuQwen4FlashNextDecodeBf16Tp1Symbol =
    "shelf_gpu_mcu_qwen4_flashnext_decode_bf16_tp1";
inline constexpr const char* kGpuMcuQwen4FlashNextDecodeRotG4Tp1Symbol =
    "shelf_gpu_mcu_qwen4_flashnext_decode_rotg4_tp1";
inline constexpr const char* kGpuMcuQwen4FlashNextDecodeFp8Tp1Symbol =
    "shelf_gpu_mcu_qwen4_flashnext_decode_fp8_tp1";
inline constexpr const char* kGpuMcuQwen4FlashNextDecodeBf16Tp2Symbol =
    "shelf_gpu_mcu_qwen4_flashnext_decode_bf16_tp2";
inline constexpr const char* kGpuMcuQwen4FlashNextDecodeRotG4Tp2Symbol =
    "shelf_gpu_mcu_qwen4_flashnext_decode_rotg4_tp2";
inline constexpr const char* kGpuMcuQwen4FlashNextDecodeFp8Tp2Symbol =
    "shelf_gpu_mcu_qwen4_flashnext_decode_fp8_tp2";
inline constexpr const char* kGpuMcuQwen4FlashNextDecodeBf16Tp4Symbol =
    "shelf_gpu_mcu_qwen4_flashnext_decode_bf16_tp4";
inline constexpr const char* kGpuMcuQwen4FlashNextDecodeRotG4Tp4Symbol =
    "shelf_gpu_mcu_qwen4_flashnext_decode_rotg4_tp4";
inline constexpr const char* kGpuMcuQwen4FlashNextDecodeFp8Tp4Symbol =
    "shelf_gpu_mcu_qwen4_flashnext_decode_fp8_tp4";

inline constexpr const char* kGpuMcuQwen4FlashNextVerifyBf16Tp1Symbol =
    "shelf_gpu_mcu_qwen4_flashnext_verify_bf16_tp1";
inline constexpr const char* kGpuMcuQwen4FlashNextVerifyRotG4Tp1Symbol =
    "shelf_gpu_mcu_qwen4_flashnext_verify_rotg4_tp1";
inline constexpr const char* kGpuMcuQwen4FlashNextVerifyFp8Tp1Symbol =
    "shelf_gpu_mcu_qwen4_flashnext_verify_fp8_tp1";
inline constexpr const char* kGpuMcuQwen4FlashNextVerifyBf16Tp2Symbol =
    "shelf_gpu_mcu_qwen4_flashnext_verify_bf16_tp2";
inline constexpr const char* kGpuMcuQwen4FlashNextVerifyRotG4Tp2Symbol =
    "shelf_gpu_mcu_qwen4_flashnext_verify_rotg4_tp2";
inline constexpr const char* kGpuMcuQwen4FlashNextVerifyFp8Tp2Symbol =
    "shelf_gpu_mcu_qwen4_flashnext_verify_fp8_tp2";
inline constexpr const char* kGpuMcuQwen4FlashNextVerifyBf16Tp4Symbol =
    "shelf_gpu_mcu_qwen4_flashnext_verify_bf16_tp4";
inline constexpr const char* kGpuMcuQwen4FlashNextVerifyRotG4Tp4Symbol =
    "shelf_gpu_mcu_qwen4_flashnext_verify_rotg4_tp4";
inline constexpr const char* kGpuMcuQwen4FlashNextVerifyFp8Tp4Symbol =
    "shelf_gpu_mcu_qwen4_flashnext_verify_fp8_tp4";

inline constexpr const char* kGpuMcuQwen4FlashNextLmHeadInt8W32Symbol =
    "shelf_gpu_mcu_qwen4_flashnext_lm_head_int8_w32";
inline constexpr const char* kGpuMcuQwen4FlashNextLmHeadExl3Symbol =
    "shelf_gpu_mcu_qwen4_flashnext_lm_head_exl3";
inline constexpr const char* kGpuMcuQwen4FlashNextTpArgmaxP2pSymbol =
    "shelf_gpu_mcu_qwen4_flashnext_tp_argmax_p2p";
inline constexpr const char* kGpuMcuQwen4FlashNextMtpBatchRollbackSymbol =
    "shelf_gpu_mcu_qwen4_flashnext_mtp_batch_rollback";
inline constexpr const char* kGpuMcuQwen4FlashNextMtpBatchGdnCommitSymbol =
    "shelf_gpu_mcu_qwen4_flashnext_mtp_batch_gdn_commit";
inline constexpr const char* kGpuMcuQwen4FlashNextMtpBatchCopyHiddenSymbol =
    "shelf_gpu_mcu_qwen4_flashnext_mtp_batch_copy_hidden";
inline constexpr const char* kGpuMcuQwen4FlashNextPleGatherSymbol =
    "shelf_gpu_mcu_qwen4_flashnext_ple_gather";
inline constexpr const char* kGpuMcuQwen4FlashNextArLoopStepSymbol =
    "shelf_gpu_mcu_qwen4_flashnext_ar_loop_step";

struct GpuMcuWorkerArgs {
    uint64_t output = 0;
    uint64_t completion = 0;
    uint32_t value = 0;
    uint32_t element_count = 0;
    uint32_t generation = 0;
    uint32_t status_detail = 0;
    uint64_t timestamps = 0;
};

static_assert(sizeof(GpuMcuWorkerArgs) == 40);
static_assert(offsetof(GpuMcuWorkerArgs, output) == 0);
static_assert(offsetof(GpuMcuWorkerArgs, completion) == 8);
static_assert(offsetof(GpuMcuWorkerArgs, value) == 16);
static_assert(offsetof(GpuMcuWorkerArgs, element_count) == 20);
static_assert(offsetof(GpuMcuWorkerArgs, generation) == 24);
static_assert(offsetof(GpuMcuWorkerArgs, status_detail) == 28);
static_assert(offsetof(GpuMcuWorkerArgs, timestamps) == 32);

struct GpuMcuWorkerImage {
    const unsigned char* data = nullptr;
    unsigned int bytes = 0;
};

GpuMcuWorkerImage gpu_mcu_worker_image();
GpuMcuWorkerImage gpu_mcu_fsm_kernel_image();
GpuMcuWorkerImage gpu_mcu_qwen4_flashnext_decode_image();
GpuMcuWorkerImage gpu_mcu_qwen4_flashnext_verify_image();
GpuMcuWorkerImage gpu_mcu_qwen4_flashnext_aux_image();

}
