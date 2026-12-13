find_package(hsa-runtime64 1.0 REQUIRED)

function(shelf_embed_gpu_mcu_worker_hsaco name source owner)
    set(_hsaco "${CMAKE_CURRENT_BINARY_DIR}/gpu_mcu_${name}.elf.hsaco")
    set(_inc "${CMAKE_CURRENT_BINARY_DIR}/gen/shelf_gpu_mcu_${name}_hsaco.inc")
    add_custom_command(
        OUTPUT "${_hsaco}"
        COMMAND "${CMAKE_HIP_COMPILER}"
            -x hip
            --cuda-device-only
            --no-gpu-bundle-output
            -O3
            -DNDEBUG
            -DSHELF_GPU_MCU_HSACO=1
            -std=c++20
            --offload-arch=${CMAKE_HIP_ARCHITECTURES}
            --rocm-path=${SHELF_ROCM_ROOT}
            -I${CMAKE_SOURCE_DIR}/include
            -I${CMAKE_SOURCE_DIR}/src
            "${CMAKE_SOURCE_DIR}/${source}"
            -o "${_hsaco}"
        DEPENDS
            "${CMAKE_SOURCE_DIR}/${source}"
            "${CMAKE_SOURCE_DIR}/include/shelf/runtime/gpu_mcu/infrastructure/mcu_chain.h"
            "${CMAKE_SOURCE_DIR}/include/shelf/runtime/gpu_mcu/workers/moe_exl3_abi.h"
            ${ARGN}
        VERBATIM)
    add_custom_command(
        OUTPUT "${_inc}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/gen"
        COMMAND sh -c
            "xxd -i -n shelf_gpu_mcu_${name}_hsaco '${_hsaco}' > '${_inc}'"
        DEPENDS "${_hsaco}"
        VERBATIM)
    set_source_files_properties("${_inc}"
        PROPERTIES GENERATED TRUE HEADER_FILE_ONLY TRUE)
    target_sources(${owner} PRIVATE "${_inc}")
endfunction()

add_library(shelf_gpu_mcu STATIC
    src/shelf/runtime/gpu_mcu/infrastructure/aql.hip
    src/shelf/runtime/gpu_mcu/infrastructure/cu_partition.hip
    src/shelf/runtime/gpu_mcu/execution/micro_fsm.hip
    src/shelf/runtime/gpu_mcu/infrastructure/wall_clock.cpp
    src/shelf/runtime/gpu_mcu/infrastructure/worker_image.cpp
)

shelf_embed_gpu_mcu_worker_hsaco(
    probe_worker
    src/shelf/runtime/gpu_mcu/infrastructure/worker_probe.hip
    shelf_gpu_mcu
    "${CMAKE_SOURCE_DIR}/include/shelf/runtime/gpu_mcu/infrastructure/worker_image.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/runtime/gpu_mcu/infrastructure/completion.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/runtime/gpu_mcu/infrastructure/device_completion.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/runtime/gpu_mcu/infrastructure/fsm_worker.h"
)

shelf_embed_gpu_mcu_worker_hsaco(
    moe_router
    src/shelf/kernels/fused/moe/router.hip
    shelf_gpu_mcu
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/fused/moe/router.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/fused/moe/plan_arrays.h"
)

shelf_embed_gpu_mcu_worker_hsaco(
    exl3_grouped
    src/shelf/kernels/fused/exl3/grouped.hip
    shelf_gpu_mcu
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/fused/exl3/grouped.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/optimized/linear/exl3_family/group_plan.h"
)

shelf_embed_gpu_mcu_worker_hsaco(
    moe_combine
    src/shelf/kernels/fused/moe/combine.hip
    shelf_gpu_mcu
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/fused/moe/combine.h"
)

shelf_embed_gpu_mcu_worker_hsaco(
    bf16_linear_pair
    src/shelf/kernels/fused/bf16_linear_pair.hip
    shelf_gpu_mcu
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/fused/bf16_linear_pair.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/fused/detail/bf16_exact_rows_device.h"
)

shelf_embed_gpu_mcu_worker_hsaco(
    hyper_connection
    src/shelf/kernels/fused/hyper_connection.hip
    shelf_gpu_mcu
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/fused/hyper_connection.h"
)

shelf_embed_gpu_mcu_worker_hsaco(
    gdn_conv1d
    src/shelf/kernels/optimized/gdn/conv1d.hip
    shelf_gpu_mcu
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/optimized/gdn/conv1d.h"
)

shelf_embed_gpu_mcu_worker_hsaco(
    gdn_recurrence
    src/shelf/kernels/optimized/gdn/recurrence_decode.hip
    shelf_gpu_mcu
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/optimized/gdn/recurrence.h"
)

shelf_embed_gpu_mcu_worker_hsaco(
    qsa_key_cache
    src/shelf/kernels/fused/qsa_key_cache.hip
    shelf_gpu_mcu
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/fused/qsa_key_cache.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/optimized/qsa.h"
)

shelf_embed_gpu_mcu_worker_hsaco(
    qsa_select
    src/shelf/kernels/optimized/qsa.hip
    shelf_gpu_mcu
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/optimized/qsa.h"
)

shelf_embed_gpu_mcu_worker_hsaco(
    qsa_sparse
    src/shelf/kernels/optimized/attention/qsa_sparse.hip
    shelf_gpu_mcu
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/optimized/attention/qsa_sparse.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/optimized/attention/paged_attention.h"
)

shelf_embed_gpu_mcu_worker_hsaco(
    qwen4_verify
    src/shelf/kernels/fused/qwen4_35b/mcu_verify_megakernel.hip
    shelf_gpu_mcu
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/fused/qwen4_35b/megakernel.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/kernels/fused/qwen4_35b/detail/common_device.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/kernels/fused/qwen4_35b/detail/mcu_exl3_dotm.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/kernels/fused/qwen4_35b/detail/mcu_qsa_batch.h"
)

shelf_embed_gpu_mcu_worker_hsaco(
    qwen4_mtp_draft
    src/shelf/kernels/fused/qwen4_35b/mtp_draft_megakernel.hip
    shelf_gpu_mcu
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/fused/qwen4_35b/megakernel.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/fused/qwen4_35b/mtp_draft_megakernel.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/kernels/fused/qwen4_35b/detail/common_device.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/kernels/fused/qwen4_35b/detail/mcu_exl3_dotm.h"
)

shelf_embed_gpu_mcu_worker_hsaco(
    head_screen
    src/shelf/kernels/optimized/linear/head_screen.hip
    shelf_gpu_mcu
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/optimized/linear/head_screen.h"
)

shelf_embed_gpu_mcu_worker_hsaco(
    mtp_batch_ops
    src/shelf/kernels/fused/mtp_batch_ops.hip
    shelf_gpu_mcu
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/fused/mtp_batch_ops.h"
)

shelf_embed_gpu_mcu_worker_hsaco(
    ple_gather
    src/shelf/kernels/fused/ple_gather.hip
    shelf_gpu_mcu
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/fused/ple_gather.h"
)

shelf_embed_gpu_mcu_worker_hsaco(
    micro_fsm
    src/shelf/runtime/gpu_mcu/execution/micro_fsm.hip
    shelf_gpu_mcu
    "${CMAKE_SOURCE_DIR}/include/shelf/runtime/gpu_mcu/infrastructure/aql.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/runtime/gpu_mcu/execution/micro_fsm.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/runtime/gpu_mcu/execution/fsm_contract.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/runtime/gpu_mcu/execution/detail/mcu_log.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/runtime/gpu_mcu/execution/detail/micro_fsm_kernarg.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/runtime/gpu_mcu/execution/detail/micro_fsm_in_wgp_router.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/runtime/gpu_mcu/execution/detail/micro_fsm_run_once.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/runtime/gpu_mcu/execution/detail/micro_fsm_control.h"
)

target_compile_features(shelf_gpu_mcu PRIVATE cxx_std_20)
target_include_directories(shelf_gpu_mcu PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(shelf_gpu_mcu PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/gen")
target_link_libraries(shelf_gpu_mcu PUBLIC
    shelf_core
    shelf_gpu
    hip::host
    hsa-runtime64::hsa-runtime64
)
target_compile_options(shelf_gpu_mcu PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)
shelf_set_hip_archs(shelf_gpu_mcu)
shelf_set_rocm_rpath(shelf_gpu_mcu)
