#include <shelf/runtime/gpu_mcu/infrastructure/worker_image.h>
#include <shelf/runtime/gpu_mcu/execution/multi_req_batch_abi.h>
#include <shelf/runtime/gpu_mcu/workers/moe_exl3_abi.h>

#include <shelf_gpu_mcu_bf16_linear_pair_hsaco.inc>
#include <shelf_gpu_mcu_exl3_grouped_hsaco.inc>
#include <shelf_gpu_mcu_gdn_conv1d_hsaco.inc>
#include <shelf_gpu_mcu_gdn_recurrence_hsaco.inc>
#include <shelf_gpu_mcu_hyper_connection_hsaco.inc>
#include <shelf_gpu_mcu_micro_fsm_hsaco.inc>
#include <shelf_gpu_mcu_moe_combine_hsaco.inc>
#include <shelf_gpu_mcu_moe_router_hsaco.inc>
#include <shelf_gpu_mcu_probe_worker_hsaco.inc>
#include <shelf_gpu_mcu_qsa_key_cache_hsaco.inc>
#include <shelf_gpu_mcu_qsa_select_hsaco.inc>
#include <shelf_gpu_mcu_qsa_sparse_hsaco.inc>
#include <shelf_gpu_mcu_qwen4_verify_hsaco.inc>
#include <shelf_gpu_mcu_qwen4_batch_decode_hsaco.inc>
#include <shelf_gpu_mcu_qwen4_batch_decode_m16_hsaco.inc>
#include <shelf_gpu_mcu_qwen4_mtp_draft_hsaco.inc>
#include <shelf_gpu_mcu_head_screen_hsaco.inc>
#include <shelf_gpu_mcu_mtp_batch_ops_hsaco.inc>
#include <shelf_gpu_mcu_ple_gather_hsaco.inc>
#include <shelf_gpu_mcu_qwen4_flashnext_decode_hsaco.inc>
#include <shelf_gpu_mcu_qwen4_flashnext_verify_hsaco.inc>
#include <shelf_gpu_mcu_qwen4_flashnext_aux_hsaco.inc>

namespace shelf::runtime::gpu_mcu {

GpuMcuWorkerImage gpu_mcu_worker_image() {
    return GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_probe_worker_hsaco),
        shelf_gpu_mcu_probe_worker_hsaco_len,
    };
}

GpuMcuWorkerImage gpu_mcu_fsm_kernel_image() {
    return GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_micro_fsm_hsaco),
        shelf_gpu_mcu_micro_fsm_hsaco_len,
    };
}

GpuMcuWorkerImage gpu_mcu_moe_router_image() {
    return GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_moe_router_hsaco),
        shelf_gpu_mcu_moe_router_hsaco_len,
    };
}

GpuMcuWorkerImage gpu_mcu_exl3_grouped_image() {
    return GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_exl3_grouped_hsaco),
        shelf_gpu_mcu_exl3_grouped_hsaco_len,
    };
}

GpuMcuWorkerImage gpu_mcu_moe_combine_image() {
    return GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_moe_combine_hsaco),
        shelf_gpu_mcu_moe_combine_hsaco_len,
    };
}

GpuMcuWorkerImage gpu_mcu_bf16_linear_pair_image() {
    return GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_bf16_linear_pair_hsaco),
        shelf_gpu_mcu_bf16_linear_pair_hsaco_len,
    };
}

GpuMcuWorkerImage gpu_mcu_hyper_connection_image() {
    return GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_hyper_connection_hsaco),
        shelf_gpu_mcu_hyper_connection_hsaco_len,
    };
}

GpuMcuWorkerImage gpu_mcu_gdn_conv1d_image() {
    return GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_gdn_conv1d_hsaco),
        shelf_gpu_mcu_gdn_conv1d_hsaco_len,
    };
}

GpuMcuWorkerImage gpu_mcu_gdn_recurrence_image() {
    return GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_gdn_recurrence_hsaco),
        shelf_gpu_mcu_gdn_recurrence_hsaco_len,
    };
}

GpuMcuWorkerImage gpu_mcu_qsa_key_cache_image() {
    return GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_qsa_key_cache_hsaco),
        shelf_gpu_mcu_qsa_key_cache_hsaco_len,
    };
}

GpuMcuWorkerImage gpu_mcu_qsa_select_image() {
    return GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_qsa_select_hsaco),
        shelf_gpu_mcu_qsa_select_hsaco_len,
    };
}

GpuMcuWorkerImage gpu_mcu_qsa_sparse_image() {
    return GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_qsa_sparse_hsaco),
        shelf_gpu_mcu_qsa_sparse_hsaco_len,
    };
}

GpuMcuWorkerImage gpu_mcu_qwen4_verify_image() {
    return GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_qwen4_verify_hsaco),
        shelf_gpu_mcu_qwen4_verify_hsaco_len,
    };
}

GpuMcuWorkerImage gpu_mcu_qwen4_batch_decode_image() {
    return GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_qwen4_batch_decode_hsaco),
        shelf_gpu_mcu_qwen4_batch_decode_hsaco_len,
    };
}

GpuMcuWorkerImage gpu_mcu_qwen4_batch_decode_m16_image() {
    return GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_qwen4_batch_decode_m16_hsaco),
        shelf_gpu_mcu_qwen4_batch_decode_m16_hsaco_len,
    };
}

GpuMcuWorkerImage gpu_mcu_qwen4_mtp_draft_image() {
    return GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_qwen4_mtp_draft_hsaco),
        shelf_gpu_mcu_qwen4_mtp_draft_hsaco_len,
    };
}

GpuMcuWorkerImage gpu_mcu_head_screen_image() {
    return GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_head_screen_hsaco),
        shelf_gpu_mcu_head_screen_hsaco_len,
    };
}

GpuMcuWorkerImage gpu_mcu_mtp_batch_ops_image() {
    return GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_mtp_batch_ops_hsaco),
        shelf_gpu_mcu_mtp_batch_ops_hsaco_len,
    };
}

GpuMcuWorkerImage gpu_mcu_ple_gather_image() {
    return GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_ple_gather_hsaco),
        shelf_gpu_mcu_ple_gather_hsaco_len,
    };
}

GpuMcuWorkerImage gpu_mcu_qwen4_flashnext_decode_image() {
    return GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_qwen4_flashnext_decode_hsaco),
        shelf_gpu_mcu_qwen4_flashnext_decode_hsaco_len,
    };
}

GpuMcuWorkerImage gpu_mcu_qwen4_flashnext_verify_image() {
    return GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_qwen4_flashnext_verify_hsaco),
        shelf_gpu_mcu_qwen4_flashnext_verify_hsaco_len,
    };
}

GpuMcuWorkerImage gpu_mcu_qwen4_flashnext_aux_image() {
    return GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_qwen4_flashnext_aux_hsaco),
        shelf_gpu_mcu_qwen4_flashnext_aux_hsaco_len,
    };
}

}
