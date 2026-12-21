#pragma once

namespace shelf::runtime::gpu_mcu {

inline constexpr const char* kGpuMcuQwen4VerifyRotG4Symbol =
    "shelf_gpu_mcu_qwen4_35b_verify_rotg4";
inline constexpr const char* kGpuMcuQwen4VerifyBf16Symbol =
    "shelf_gpu_mcu_qwen4_35b_verify_bf16";
inline constexpr const char* kGpuMcuQwen4VerifyFp8Symbol =
    "shelf_gpu_mcu_qwen4_35b_verify_fp8";
inline constexpr const char* kGpuMcuQwen4VerifyRotG4M5Symbol =
    "shelf_gpu_mcu_qwen4_35b_verify_rotg4_m5";
inline constexpr const char* kGpuMcuQwen4VerifyBf16M5Symbol =
    "shelf_gpu_mcu_qwen4_35b_verify_bf16_m5";
inline constexpr const char* kGpuMcuQwen4VerifyFp8M5Symbol =
    "shelf_gpu_mcu_qwen4_35b_verify_fp8_m5";
inline constexpr const char* kGpuMcuQwen4MtpDraftFp8Symbol =
    "shelf_gpu_mcu_qwen4_35b_mtp_draft_fp8";
inline constexpr const char* kGpuMcuQwen4MtpDraftTreeD2Fp8Symbol =
    "shelf_gpu_mcu_qwen4_35b_mtp_draft_tree_d2_fp8";

inline constexpr const char* kGpuMcuQwen4BatchDecodeSingleRotG4Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_single_rotg4";
inline constexpr const char* kGpuMcuQwen4BatchDecodeRotG4Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_rotg4";
inline constexpr const char* kGpuMcuQwen4BatchDecodeBf16Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_bf16";
inline constexpr const char* kGpuMcuQwen4BatchDecodeFp8Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_fp8";
inline constexpr const char* kGpuMcuQwen4BatchDecodeM16RotG4Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_m16_rotg4";
inline constexpr const char* kGpuMcuQwen4BatchDecodeM16Bf16Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_m16_bf16";
inline constexpr const char* kGpuMcuQwen4BatchDecodeM16Fp8Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_m16_fp8";
inline constexpr const char* kGpuMcuQwen4BatchDecodeTp2SingleRotG4Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_tp2_single_rotg4";
inline constexpr const char* kGpuMcuQwen4BatchDecodeTp2RotG4Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_tp2_rotg4";
inline constexpr const char* kGpuMcuQwen4BatchDecodeTp2Bf16Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_tp2_bf16";
inline constexpr const char* kGpuMcuQwen4BatchDecodeTp2Fp8Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_tp2_fp8";
inline constexpr const char* kGpuMcuQwen4BatchDecodeM16Tp2RotG4Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_m16_tp2_rotg4";
inline constexpr const char* kGpuMcuQwen4BatchDecodeM16Tp2Bf16Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_m16_tp2_bf16";
inline constexpr const char* kGpuMcuQwen4BatchDecodeM16Tp2Fp8Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_m16_tp2_fp8";
inline constexpr const char* kGpuMcuQwen4BatchDecodeFinalizeSymbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_finalize";
inline constexpr const char* kGpuMcuQwen4BatchLmHeadInt8W32Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_lm_head_int8_w32";
inline constexpr const char* kGpuMcuQwen4BatchLmHeadInt8W32WmmaSymbol =
    "shelf_gpu_mcu_qwen4_35b_batch_lm_head_int8_w32_wmma";
inline constexpr const char* kGpuMcuQwen4BatchHeadScreenRotatePrepWmmaSymbol =
    "shelf_gpu_mcu_qwen4_35b_batch_head_screen_rotate_prep_wmma";
inline constexpr const char* kGpuMcuQwen4BatchHeadScreenFwdWmmaSymbol =
    "shelf_gpu_mcu_qwen4_35b_batch_head_screen_fwd_wmma";
inline constexpr const char* kGpuMcuQwen4BatchPleGatherSymbol =
    "shelf_gpu_mcu_qwen4_35b_batch_ple_gather";
inline constexpr const char* kGpuMcuQwen4BatchLoopStepSymbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_loop_step";

}
