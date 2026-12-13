find_package(hsa-runtime64 1.0 REQUIRED)

set(_SHELF_GPU_MCU_PROBE_HSACO "${CMAKE_CURRENT_BINARY_DIR}/gpu_mcu_probe_worker.elf.hsaco")
set(_SHELF_GPU_MCU_PROBE_INC
    "${CMAKE_CURRENT_BINARY_DIR}/gen/shelf_gpu_mcu_probe_worker_hsaco.inc")

add_custom_command(
    OUTPUT "${_SHELF_GPU_MCU_PROBE_HSACO}"
    COMMAND "${CMAKE_HIP_COMPILER}"
        -x hip
        --cuda-device-only
        --no-gpu-bundle-output
        -O3
        -DNDEBUG
        -std=c++20
        --offload-arch=${CMAKE_HIP_ARCHITECTURES}
        --rocm-path=${SHELF_ROCM_ROOT}
        -I${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/src/shelf/runtime/gpu_mcu/infrastructure/worker_probe.hip
        -o "${_SHELF_GPU_MCU_PROBE_HSACO}"
    DEPENDS
        "${CMAKE_SOURCE_DIR}/src/shelf/runtime/gpu_mcu/infrastructure/worker_probe.hip"
        "${CMAKE_SOURCE_DIR}/include/shelf/runtime/gpu_mcu/infrastructure/worker_image.h"
        "${CMAKE_SOURCE_DIR}/include/shelf/runtime/gpu_mcu/infrastructure/completion.h"
        "${CMAKE_SOURCE_DIR}/include/shelf/runtime/gpu_mcu/infrastructure/device_completion.h"
        "${CMAKE_SOURCE_DIR}/include/shelf/runtime/gpu_mcu/infrastructure/fsm_worker.h"
        "${CMAKE_SOURCE_DIR}/include/shelf/runtime/gpu_mcu/infrastructure/mcu_chain.h"
    VERBATIM)

add_custom_command(
    OUTPUT "${_SHELF_GPU_MCU_PROBE_INC}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/gen"
    COMMAND sh -c
        "xxd -i -n shelf_gpu_mcu_probe_worker_hsaco '${_SHELF_GPU_MCU_PROBE_HSACO}' > '${_SHELF_GPU_MCU_PROBE_INC}'"
    DEPENDS "${_SHELF_GPU_MCU_PROBE_HSACO}"
    VERBATIM)

add_library(shelf_gpu_mcu STATIC
    src/shelf/runtime/gpu_mcu/infrastructure/aql.hip
    src/shelf/runtime/gpu_mcu/infrastructure/cu_partition.hip
    src/shelf/runtime/gpu_mcu/execution/micro_fsm.hip
    src/shelf/runtime/gpu_mcu/infrastructure/wall_clock.cpp
    src/shelf/runtime/gpu_mcu/infrastructure/worker_image.cpp
)
set_source_files_properties("${_SHELF_GPU_MCU_PROBE_INC}"
    PROPERTIES GENERATED TRUE HEADER_FILE_ONLY TRUE)
target_sources(shelf_gpu_mcu PRIVATE "${_SHELF_GPU_MCU_PROBE_INC}")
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
