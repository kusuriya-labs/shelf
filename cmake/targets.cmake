# Shelf production / library targets.
#
# Included from root CMakeLists.txt. Defines the library targets and their
# dependency graph.

# Base INTERFACE target: public include root.
add_library(shelf_core INTERFACE)
target_compile_features(shelf_core INTERFACE cxx_std_20)
target_include_directories(
    shelf_core
    INTERFACE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

add_library(shelf_kernels_device INTERFACE)
target_include_directories(
    shelf_kernels_device
    INTERFACE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(shelf_kernels_device INTERFACE shelf_core)

add_library(shelf_cpu_moe STATIC src/shelf/kernels/cpu/moe.cpp)
target_link_libraries(shelf_cpu_moe PUBLIC shelf_core)
target_compile_options(shelf_cpu_moe PRIVATE -mavx2 -mfma -mf16c)

# Reference quantizers (pure CPU math; independent of model_format).
add_library(shelf_quant_reference STATIC
    src/shelf/quantization/codec/e4m3.cpp
    src/shelf/quantization/codec/ue4m3.cpp
    src/shelf/quantization/fp8/fp8.cpp
    src/shelf/quantization/fp8/fp8_native.cpp
    src/shelf/quantization/mxfp4/mxfp4.cpp
    src/shelf/quantization/mxfp4/mxfp4_native.cpp
    src/shelf/quantization/mxfp8/mxfp8.cpp
    src/shelf/quantization/exl3/exl3.cpp
    src/shelf/quantization/exl3/exl3_int8.cpp
)
set_source_files_properties(
    src/shelf/quantization/fp8/fp8.cpp
    src/shelf/quantization/fp8/fp8_native.cpp
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
target_compile_features(shelf_quant_reference PRIVATE cxx_std_20)
target_include_directories(shelf_quant_reference PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(shelf_quant_reference PUBLIC shelf_core)
target_compile_options(shelf_quant_reference PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)

# GPU abstraction.
add_library(shelf_gpu STATIC
    src/shelf/core/memory/tensor.cpp
    src/shelf/core/gpu/display_output.cpp
    src/shelf/core/gpu/scoped_device.cpp
    src/shelf/core/gpu/staged_upload.cpp
    src/shelf/core/gpu/debug_ring.hip
    src/shelf/core/memory/arena.hip
    src/shelf/core/memory/gpu_memory_manager.hip
)
target_compile_features(shelf_gpu PRIVATE cxx_std_20)
target_include_directories(shelf_gpu PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(shelf_gpu PUBLIC shelf_core hip::host)
target_compile_options(shelf_gpu PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)
shelf_set_hip_archs(shelf_gpu)

# File I/O.
add_library(shelf_io STATIC
    src/shelf/io/token_ids.cpp
    src/shelf/io/safetensors_reader.cpp
    src/shelf/io/safetensors_writer.cpp
)

target_compile_features(shelf_io PRIVATE cxx_std_20)
target_include_directories(shelf_io PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(shelf_io SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/vendor")
target_link_libraries(shelf_io PUBLIC shelf_core hip::host)
target_compile_options(shelf_io PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)

add_library(shelf_exl3_prefill STATIC
    src/shelf/kernels/optimized/linear/exl3_family/mul24/prefill.hip
)
target_link_libraries(shelf_exl3_prefill PRIVATE shelf_core hip::host)
set_target_properties(shelf_exl3_prefill PROPERTIES POSITION_INDEPENDENT_CODE ON)
shelf_set_hip_archs(shelf_exl3_prefill)

add_library(shelf_hy4_wmma OBJECT src/shelf/models/hy4_flash/kernels/prefill_wmma.hip src/shelf/models/hy4_flash/kernels/wmma.hip src/shelf/models/hy4_flash/kernels/mla_prefill.hip)
target_link_libraries(shelf_hy4_wmma PRIVATE shelf_core shelf_kernels_device hip::host)
set_target_properties(shelf_hy4_wmma PROPERTIES HIP_ARCHITECTURES "${CMAKE_HIP_ARCHITECTURES}" POSITION_INDEPENDENT_CODE ON)
add_library(shelf_hy4_flash SHARED src/shelf/models/hy4_flash/kernels/linear.hip $<TARGET_OBJECTS:shelf_hy4_wmma>)
target_link_libraries(shelf_hy4_flash PRIVATE shelf_core shelf_kernels_device hip::host shelf_exl3_prefill)
set_target_properties(shelf_hy4_flash PROPERTIES HIP_ARCHITECTURES "${CMAKE_HIP_ARCHITECTURES}")
shelf_set_rocm_rpath(shelf_hy4_flash)
set_property(TARGET shelf_hy4_flash APPEND PROPERTY BUILD_RPATH "${SHELF_LIBCXX_LLVM_ROOT}/lib")

add_library(shelf_cpu_moe_doorbell STATIC src/shelf/kernels/fused/moe/cpu_doorbell.hip)
target_compile_features(shelf_cpu_moe_doorbell PRIVATE cxx_std_20)
target_include_directories(shelf_cpu_moe_doorbell PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(shelf_cpu_moe_doorbell PUBLIC shelf_core shelf_gpu)
target_compile_options(shelf_cpu_moe_doorbell PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)
shelf_set_hip_archs(shelf_cpu_moe_doorbell)

add_library(shelf_cpu_moe_runtime STATIC src/shelf/inference/execution/cpu_moe.cpp)
target_compile_features(shelf_cpu_moe_runtime PRIVATE cxx_std_20)
target_include_directories(shelf_cpu_moe_runtime PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(shelf_cpu_moe_runtime PUBLIC shelf_core shelf_cpu_moe shelf_cpu_moe_doorbell shelf_gpu)
target_compile_options(shelf_cpu_moe_runtime PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)

add_library(shelf_head_screen STATIC src/shelf/kernels/optimized/linear/head_screen.hip)
target_compile_features(shelf_head_screen PRIVATE cxx_std_20)
target_include_directories(shelf_head_screen PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(shelf_head_screen PUBLIC shelf_core hip::host)
target_compile_options(shelf_head_screen PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)
set_target_properties(shelf_head_screen PROPERTIES POSITION_INDEPENDENT_CODE ON)
shelf_set_hip_archs(shelf_head_screen)

add_library(shelf_spec_budget STATIC
    src/shelf/components/spec/speculative_budget.cpp
    src/shelf/components/spec/spec_dyn_k.cpp
)
target_compile_features(shelf_spec_budget PRIVATE cxx_std_20)
target_include_directories(shelf_spec_budget PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_options(shelf_spec_budget PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)

add_library(shelf_spec_coupling STATIC src/shelf/components/spec/spec_sampling_coupling.cpp)
target_compile_features(shelf_spec_coupling PRIVATE cxx_std_20)
target_include_directories(shelf_spec_coupling PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(shelf_spec_coupling PUBLIC shelf_core hip::host)
target_compile_options(shelf_spec_coupling PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)

add_library(shelf_logit_processors STATIC
    src/shelf/components/sampling/logit_processor.cpp
    src/shelf/components/sampling/logit_bias.cpp
    src/shelf/components/sampling/ja_langmix_guard.cpp
    src/shelf/components/sampling/muse_reasoning_guard.cpp
)
target_compile_features(shelf_logit_processors PRIVATE cxx_std_20)
target_include_directories(shelf_logit_processors PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(shelf_logit_processors SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/vendor")
target_link_libraries(shelf_logit_processors PUBLIC shelf_core shelf_gpu hip::host)
target_compile_options(shelf_logit_processors PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)

add_library(shelf_prefix_radix STATIC
    src/shelf/components/prefix/prefix_retention.cpp
    src/shelf/components/prefix/paged_radix_pool.cpp
)
target_compile_features(shelf_prefix_radix PRIVATE cxx_std_20)
target_include_directories(shelf_prefix_radix PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(shelf_prefix_radix PUBLIC shelf_core)
target_compile_options(shelf_prefix_radix PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)

add_library(shelf_tp_host STATIC
    src/shelf/components/tp/rank_worker_pool.cpp
    src/shelf/components/tp/pcie_topology.cpp
)
target_compile_features(shelf_tp_host PRIVATE cxx_std_20)
target_include_directories(shelf_tp_host PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(shelf_tp_host PUBLIC shelf_core hip::host)
target_compile_options(shelf_tp_host PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)

add_library(shelf_hip_graph_util INTERFACE)
target_include_directories(shelf_hip_graph_util INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(shelf_hip_graph_util INTERFACE shelf_core hip::host)

add_library(shelf_quant_io STATIC
    src/shelf/weights/quant_tensor_io.cpp
)
target_compile_features(shelf_quant_io PRIVATE cxx_std_20)
target_include_directories(shelf_quant_io PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(shelf_quant_io PUBLIC shelf_core shelf_io shelf_quant_reference)
target_compile_options(shelf_quant_io PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)

add_library(shelf_opaque_state STATIC
    src/shelf/inference/state/opaque_state_pool.cpp
)
target_compile_features(shelf_opaque_state PRIVATE cxx_std_20)
target_include_directories(shelf_opaque_state PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(shelf_opaque_state PUBLIC shelf_core shelf_gpu)
target_compile_options(shelf_opaque_state PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)

add_library(shelf_engine_core STATIC
    src/shelf/engine/model_registry.cpp
    src/shelf/engine/scheduler/batch_scheduler.cpp
    src/shelf/engine/scheduler/prefix_manager.cpp
    src/shelf/engine/tp/p2p_ring.cpp
)
target_compile_features(shelf_engine_core PRIVATE cxx_std_20)
target_include_directories(shelf_engine_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(shelf_engine_core PUBLIC
    shelf_core
    shelf_gpu
    shelf_io
    shelf_opaque_state
    shelf_spec_budget
    shelf_spec_coupling
    shelf_logit_processors
    shelf_prefix_radix
    shelf_tp_host
    shelf_hip_graph_util
)
target_compile_options(shelf_engine_core PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)

add_library(shelf_hy4_model STATIC
    src/shelf/models/hy4_flash/state/checkpoint.cpp
    src/shelf/models/hy4_flash/state/graph.cpp
    src/shelf/models/hy4_flash/state/residency.cpp
    src/shelf/models/hy4_flash/kernels/ops.hip
    src/shelf/models/hy4_flash/kernels/attention.hip
    src/shelf/models/hy4_flash/kernels/absorbed.hip
    src/shelf/models/hy4_flash/exec/engram.hip
    src/shelf/models/hy4_flash/exec/moe.hip
    src/shelf/models/hy4_flash/kernels/persistent.hip
    src/shelf/models/hy4_flash/generate.hip
    src/shelf/models/hy4_flash/runner.cpp
)
target_include_directories(shelf_hy4_model SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/vendor")
target_link_libraries(shelf_hy4_model PUBLIC shelf_io shelf_gpu shelf_engine_core shelf_kernels_device shelf_hy4_flash shelf_head_screen shelf_cpu_moe_runtime shelf_quant_reference shelf_spec_budget shelf_spec_coupling shelf_logit_processors shelf_prefix_radix shelf_tp_host shelf_hip_graph_util shelf_quant_io)
set_target_properties(shelf_hy4_model PROPERTIES HIP_ARCHITECTURES "${CMAKE_HIP_ARCHITECTURES}")

if(SHELF_HIP_GRAPH)
    set_property(SOURCE src/shelf/models/hy4_flash/generate.hip APPEND PROPERTY COMPILE_DEFINITIONS SHELF_HIP_GRAPH)
endif()

if(SHELF_HY4_ONLY)
    return()
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/gpu_mcu/substrate.cmake")

# Generic weight loading (model-independent): safetensors / quantized
# safetensors -> GPU MatrixWeight / Tensor. Depends on format + quantization
# layers, never on models/.
add_library(shelf_weights STATIC
    src/shelf/weights/weight_loader.cpp
    src/shelf/weights/weight_store.cpp
    src/shelf/weights/tensor_partition.cpp
    src/shelf/weights/canonical_partition.cpp
    src/shelf/weights/pinned_host_arena.cpp
    src/shelf/weights/exl3_linear_loader.cpp
)
target_compile_features(shelf_weights PRIVATE cxx_std_20)
target_include_directories(shelf_weights PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(shelf_weights SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/vendor")
target_link_libraries(shelf_weights PUBLIC
    shelf_core
    shelf_gpu
    shelf_io
    shelf_quant_io
    shelf_quant_format
    shelf_quant_bundle
    shelf_quant_reference
)
target_compile_options(shelf_weights PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)

# Model-independent correctness reference kernels. One model reference executor = one translation
# unit. model_dispatch_correctness.hip is the single __global__ dispatch and
# includes detail/*.inc (elementwise / normalization / linear / attention / gdn
# / embedding / output) as source fragments. standalone/ keeps the per-op
# reference kernels used by kernel-level tests.
add_library(shelf_kernels_correctness STATIC
    src/shelf/kernels/correctness/model_dispatch_correctness.hip
    src/shelf/kernels/correctness/standalone/rmsnorm_correctness.hip
    src/shelf/kernels/correctness/standalone/silu_correctness.hip
    src/shelf/kernels/correctness/standalone/swiglu_correctness.hip
    src/shelf/kernels/correctness/standalone/gemm_bf16_correctness.hip
    src/shelf/kernels/correctness/standalone/gemm_block_scaled_correctness.hip
)
target_compile_features(shelf_kernels_correctness PRIVATE cxx_std_20)
target_include_directories(shelf_kernels_correctness PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(shelf_kernels_correctness PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(shelf_kernels_correctness PUBLIC shelf_gpu shelf_runtime shelf_inference_state)
target_compile_options(shelf_kernels_correctness PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)
shelf_set_hip_archs(shelf_kernels_correctness)

# Model-independent optimized kernels (linear / attention / gdn / elementwise /
# normalization / embedding / quantize / sampling). One source per implementation
# family (the same optimization problem), not per KernelId or dtype. Public
# launchers live in the matching kernels/optimized/*.h and select
# dtype/algorithm variants internally. Shared by Qwen35 and future Qwen-family
# models; never depends on models/.
add_library(shelf_kernels_types INTERFACE)
target_include_directories(shelf_kernels_types INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(shelf_kernels_types INTERFACE shelf_core)

add_library(shelf_gpu_mcu_abi INTERFACE)
target_include_directories(shelf_gpu_mcu_abi INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")

set(SHELF_OPTIMIZED_KERNEL_SOURCES
    src/shelf/kernels/optimized/linear/bf16.hip
    src/shelf/kernels/optimized/linear/fp8.hip
    src/shelf/kernels/optimized/linear/fp8_ptpc.hip
    src/shelf/kernels/optimized/linear/lm_head_int8.hip
    src/shelf/kernels/optimized/linear/mxfp4.hip
    src/shelf/kernels/optimized/linear/mxfp8.hip
    src/shelf/kernels/optimized/linear/exl3_family/mul24/decode.hip
    src/shelf/kernels/optimized/linear/exl3_family/mul24/projection.hip
    src/shelf/kernels/optimized/linear/exl3_family/mul24/projection_prefill.hip
    src/shelf/kernels/optimized/linear/exl3_family/mul24/prefill_super64.hip
    src/shelf/kernels/optimized/linear/exl3_family/mul24/workspace.cpp
    src/shelf/kernels/optimized/linear/exl3_family/mul24/split_plan.cpp
    src/shelf/kernels/optimized/linear/exl3_family/variant.cpp
    src/shelf/kernels/optimized/attention/paged_decode.hip
    src/shelf/kernels/optimized/attention/paged_verify.hip
    src/shelf/kernels/optimized/attention/paged_prefill.hip
    src/shelf/kernels/optimized/attention/rotg4.hip
    src/shelf/kernels/optimized/attention/rope.hip
    src/shelf/kernels/optimized/embedding.hip
    src/shelf/kernels/optimized/elementwise.hip
    src/shelf/kernels/optimized/rmsnorm.hip
    src/shelf/kernels/optimized/l2_normalize.hip
    src/shelf/kernels/optimized/output_gather.hip
    src/shelf/kernels/optimized/activation_quantize.hip
    src/shelf/kernels/optimized/kv_append.hip
    src/shelf/kernels/optimized/sampling.hip
    src/shelf/kernels/optimized/stochastic_sampling.hip
    src/shelf/kernels/optimized/radix_topn.hip
)

set(SHELF_FUSED_KERNEL_SOURCES
    src/shelf/kernels/fused/attention/rotg4.hip
    src/shelf/kernels/fused/bf16_linear_pair.hip
    src/shelf/kernels/fused/exl3/decode.hip
    src/shelf/kernels/fused/exl3/group_gemm.hip
    src/shelf/kernels/fused/exl3/grouped.hip
    src/shelf/kernels/fused/exl3/producer_rotate.hip
    src/shelf/kernels/fused/exl3/producer_rotate_rows.hip
    src/shelf/kernels/fused/exl3/rotate_out.hip
    src/shelf/kernels/fused/fp8_activation_producer.hip
    src/shelf/kernels/fused/mxfp4_activation_producer.hip
    src/shelf/kernels/fused/exl3/rotate_quantize.hip
    src/shelf/kernels/fused/exl3/row_prepare.hip
    src/shelf/kernels/fused/kv_append_rotg4.hip
    src/shelf/kernels/fused/moe/combine.hip
    src/shelf/kernels/fused/moe/persistent_m1.hip
    src/shelf/kernels/fused/moe/router.hip
    src/shelf/kernels/fused/silu_scale.hip
    src/shelf/kernels/fused/tp_combine.hip
)

set(SHELF_ARCH_KERNEL_SOURCES
    src/shelf/kernels/arch/gdn/conv1d.hip
    src/shelf/kernels/arch/gdn/recurrence.hip
    src/shelf/kernels/arch/gdn/recurrence_decode.hip
    src/shelf/kernels/arch/gdn/recurrence_prefill.hip
    src/shelf/kernels/arch/gdn/recurrence_v32.hip
    src/shelf/kernels/arch/hyper_connection/hyper_connection.hip
    src/shelf/kernels/arch/hyper_connection/mean_streams.hip
    src/shelf/kernels/arch/hyper_connection/repeat_streams.hip
    src/shelf/kernels/arch/mtp/mtp_batch_ops.hip
    src/shelf/kernels/arch/ple/ple.hip
    src/shelf/kernels/arch/ple/ple_conv.hip
    src/shelf/kernels/arch/ple/ple_gather.hip
    src/shelf/kernels/arch/qsa/qsa.hip
    src/shelf/kernels/arch/qsa/qsa_key_cache.hip
    src/shelf/kernels/arch/qsa/qsa_sparse.hip
)

add_library(shelf_kernels_fused STATIC ${SHELF_FUSED_KERNEL_SOURCES})
target_compile_features(shelf_kernels_fused PRIVATE cxx_std_20)
target_include_directories(shelf_kernels_fused PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(shelf_kernels_fused PUBLIC shelf_core shelf_gpu shelf_kernels_device shelf_kernels_types shelf_gpu_mcu_abi shelf_cpu_moe_doorbell)
target_compile_options(shelf_kernels_fused PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)
shelf_set_hip_archs(shelf_kernels_fused)

add_library(shelf_kernels_optimized STATIC ${SHELF_OPTIMIZED_KERNEL_SOURCES})
target_compile_features(shelf_kernels_optimized PRIVATE cxx_std_20)
target_include_directories(shelf_kernels_optimized PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(shelf_kernels_optimized PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(shelf_kernels_optimized PUBLIC shelf_exl3_prefill shelf_head_screen shelf_gpu shelf_kernels_device shelf_kernels_types shelf_gpu_mcu_abi shelf_kernels_fused)
target_compile_options(shelf_kernels_optimized PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)
shelf_set_hip_archs(shelf_kernels_optimized)

add_library(shelf_kernels_arch STATIC ${SHELF_ARCH_KERNEL_SOURCES})
target_compile_features(shelf_kernels_arch PRIVATE cxx_std_20)
target_include_directories(shelf_kernels_arch PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(shelf_kernels_arch PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(shelf_kernels_arch PUBLIC shelf_core shelf_gpu shelf_kernels_device shelf_kernels_types shelf_gpu_mcu_abi shelf_kernels_optimized shelf_kernels_fused)
target_compile_options(shelf_kernels_arch PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)
shelf_set_hip_archs(shelf_kernels_arch)

# Qwen35 speculative-decode kernels (DFlash2). Model-specific drafter kernels
# stay under models/qwen35 until a second model needs them.
add_library(shelf_qwen35_kernels_optimized INTERFACE)
target_link_libraries(shelf_qwen35_kernels_optimized INTERFACE shelf_dflash2)


# Qwen3.5 paged sequence state management.
add_library(shelf_runtime STATIC
    src/shelf/runtime/batch/device_batch_context.hip
    src/shelf/runtime/decode_backend.cpp
    src/shelf/runtime/dflash2/dflash2_config.cpp
    src/shelf/runtime/presence_penalty.cpp
    src/shelf/runtime/spec/online_ngram.cpp
    src/shelf/runtime/cvec.hip
    src/shelf/runtime/executor.hip
    src/shelf/runtime/executor_footprint.cpp
    src/shelf/runtime/memory_plan.cpp
    src/shelf/runtime/local_runtime.cpp
    src/shelf/runtime/local_runtime_prepare.cpp
    src/shelf/runtime/gdn_checkpoint.hip
    src/shelf/runtime/spec/gdn_spec_history.hip
    src/shelf/runtime/spec/spec_decode.cpp
    src/shelf/runtime/spec/spec_drafter.cpp
    src/shelf/runtime/spec/spec_coordinator.cpp
    src/shelf/runtime/runtime_request.cpp
    src/shelf/runtime/token_budget_scheduler.cpp
    src/shelf/runtime/dflash2/dflash2_spec_decoder.cpp
    src/shelf/runtime/continuous_batcher.cpp
    src/shelf/runtime/prefix_cache.cpp
    src/shelf/runtime/kv_tier_adapter.cpp
    src/shelf/runtime/stream_bridge.cpp
    src/shelf/runtime/tp/parallel_topology.cpp
    src/shelf/runtime/tp/sequence_mirrors.cpp
    src/shelf/runtime/tp/tensor_parallel.cpp
    src/shelf/runtime/tp/tp_execution.cpp
    src/shelf/runtime/tp/tp_barrier_group.cpp
    src/shelf/runtime/tp/tp_transports.cpp
    src/shelf/runtime/tp/tp_argmax.hip
    src/shelf/runtime/tp/hip_peer_tp_transport.hip
)
target_compile_features(shelf_runtime PRIVATE cxx_std_20)
target_include_directories(shelf_runtime PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(shelf_runtime SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/vendor")
target_link_libraries(shelf_runtime PUBLIC shelf_core shelf_gpu shelf_gpu_mcu shelf_kernels_fused shelf_kernels_arch shelf_spec_budget shelf_spec_coupling shelf_logit_processors shelf_tp_host)
target_compile_options(shelf_runtime PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)
shelf_set_hip_archs(shelf_runtime)

if(SHELF_ENABLE_KV_TIER)
    if(NOT SHELF_KV_TIER_DIR)
        message(FATAL_ERROR "SHELF_ENABLE_KV_TIER=ON requires -DSHELF_KV_TIER_DIR=<path>")
    endif()
    set(_shelf_kv_tier_header "${SHELF_KV_TIER_DIR}/include/kv_tier.h")
    set(_shelf_kv_tier_lib "${SHELF_KV_TIER_DIR}/target/release/libkv_tier.a")
    if(NOT EXISTS "${_shelf_kv_tier_header}")
        message(FATAL_ERROR "kv_tier.h not found at ${_shelf_kv_tier_header}")
    endif()
    if(NOT EXISTS "${_shelf_kv_tier_lib}")
        message(FATAL_ERROR "libkv_tier.a not found at ${_shelf_kv_tier_lib} (run cargo build --release in ${SHELF_KV_TIER_DIR})")
    endif()
    find_package(Threads REQUIRED)
    add_library(shelf_kv_tier_rust STATIC IMPORTED GLOBAL)
    set_target_properties(shelf_kv_tier_rust PROPERTIES
        IMPORTED_LOCATION "${_shelf_kv_tier_lib}"
        INTERFACE_INCLUDE_DIRECTORIES "${SHELF_KV_TIER_DIR}/include"
        INTERFACE_LINK_LIBRARIES "Threads::Threads;dl;m"
    )
    target_link_libraries(shelf_runtime PUBLIC shelf_kv_tier_rust)
    target_compile_definitions(shelf_runtime PUBLIC SHELF_HAS_KV_TIER=1)
endif()

add_library(shelf_kernels_dflash2 STATIC
    src/shelf/kernels/dflash2/attention.hip
    src/shelf/kernels/dflash2/candidate_selector.hip
    src/shelf/kernels/dflash2/feature_concat.hip
    src/shelf/kernels/dflash2/grouped_dynamic_conv.hip
    src/shelf/kernels/dflash2/kv_ring.hip
    src/shelf/kernels/dflash2/noise_input.hip
    src/shelf/kernels/dflash2/proposal_stats.hip
    src/shelf/kernels/dflash2/rmsnorm.hip
    src/shelf/kernels/dflash2/rope.hip
    src/shelf/kernels/dflash2/swiglu.hip
    src/shelf/kernels/dflash2/topk.hip
    src/shelf/kernels/dflash2/topk_optimized.hip
)
target_compile_features(shelf_kernels_dflash2 PRIVATE cxx_std_20)
target_include_directories(shelf_kernels_dflash2 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(shelf_kernels_dflash2 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(shelf_kernels_dflash2 PUBLIC shelf_gpu shelf_kernels_optimized)
target_compile_options(shelf_kernels_dflash2 PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)
shelf_set_hip_archs(shelf_kernels_dflash2)

add_library(shelf_dflash2 STATIC
    src/shelf/runtime/dflash2/dflash2_footprint.cpp
    src/shelf/runtime/dflash2/dflash2_online_lora.hip
    src/shelf/runtime/dflash2/dflash2_spec_batch.cpp
    src/shelf/runtime/dflash2/dflash2_session_pool.cpp
    src/shelf/runtime/dflash2/context_state.hip
    src/shelf/runtime/dflash2/executor.hip
    src/shelf/runtime/dflash2/proposal_shard.cpp
    src/shelf/runtime/dflash2/tp_proposal.hip
    src/shelf/runtime/dflash2/weights.cpp
)
target_compile_features(shelf_dflash2 PRIVATE cxx_std_20)
target_include_directories(shelf_dflash2 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(shelf_dflash2 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(shelf_dflash2 PUBLIC shelf_runtime shelf_kernels_dflash2 shelf_inference_state shelf_inference_execution shelf_gpu)
target_compile_options(shelf_dflash2 PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)
shelf_set_hip_archs(shelf_dflash2)

add_library(shelf_inference_state STATIC
    src/shelf/inference/state/paged_sequence_state.cpp
    src/shelf/inference/state/sequence_slot_pool.cpp
    src/shelf/inference/state/gdn_state_pool.cpp
    src/shelf/inference/state/qsa_state_pool.cpp
    src/shelf/inference/state/spec_state_history.cpp
    src/shelf/inference/state/ple_conv_state_pool.cpp
    src/shelf/inference/state/swa_ring_kv_pool.cpp
    src/shelf/inference/state/paged_kv_pool.cpp
    src/shelf/inference/state/state_pool.cpp
    src/shelf/inference/state/cold_page_codec.hip
)
target_compile_features(shelf_inference_state PRIVATE cxx_std_20)
target_include_directories(shelf_inference_state PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(shelf_inference_state PUBLIC shelf_core shelf_gpu shelf_opaque_state PRIVATE shelf_kernels_fused shelf_kernels_arch)
target_compile_options(shelf_inference_state PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)
shelf_set_hip_archs(shelf_inference_state)

# Model-independent scheduling (sampling params / scheduled batch / schedule
# plan / KV capacity / KV banker). Consumed by the Qwen35 runtime today and by
# future Qwen-family runtimes without copying.
add_library(shelf_inference_scheduling STATIC
    src/shelf/inference/scheduling/sampling_params.cpp
    src/shelf/inference/scheduling/scheduled_batch.cpp
    src/shelf/inference/scheduling/kv_capacity_manager.cpp
    src/shelf/inference/scheduling/kv_banker.cpp
)
target_compile_features(shelf_inference_scheduling PRIVATE cxx_std_20)
target_include_directories(shelf_inference_scheduling PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(shelf_inference_scheduling PUBLIC shelf_core shelf_gpu shelf_inference_state)
target_compile_options(shelf_inference_scheduling PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)

# Model-independent paged-KV prefix cache. Owns the radix tree, refcounted page
# sharing and eviction; model-specific recurrent state is supplied by a
# per-family adapter.
add_library(shelf_inference_prefix STATIC
    src/shelf/inference/prefix/prefix_kv_cache.cpp
)
target_compile_features(shelf_inference_prefix PRIVATE cxx_std_20)
target_include_directories(shelf_inference_prefix PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(shelf_inference_prefix PUBLIC shelf_core shelf_gpu shelf_inference_state shelf_prefix_radix)
target_compile_options(shelf_inference_prefix PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)

# Model-independent op selectors (choose optimized kernel variants from
# Program / DispatchBinding shape facts). Shared by Qwen35 and future
# Qwen-family runtimes; never touches model weights or model config.
add_library(shelf_inference_execution STATIC
    src/shelf/inference/execution/selectors/linear_selector.cpp
    src/shelf/inference/execution/selectors/rmsnorm_selector.cpp
    src/shelf/inference/execution/selectors/l2_normalize_selector.cpp
    src/shelf/inference/execution/selectors/kv_append_selector.cpp
    src/shelf/inference/execution/selectors/paged_attention_selector.cpp
    src/shelf/inference/execution/selectors/gdn_recurrence_selector.cpp
    src/shelf/inference/execution/selectors/gdn_conv_selector.cpp
    src/shelf/inference/execution/selectors/rope_selector.cpp
    src/shelf/inference/execution/selectors/elementwise_selector.cpp
    src/shelf/inference/execution/selectors/embedding_selector.cpp
    src/shelf/inference/execution/selectors/sampling_selector.cpp
    src/shelf/inference/execution/decode_perf_stats.cpp
    src/shelf/inference/execution/direct_ops.hip
    src/shelf/inference/execution/drafter_linear.hip
    src/shelf/inference/execution/fixedcost_lucebox.hip
    src/shelf/inference/execution/launch_attn.hip
    src/shelf/inference/execution/launch_boundary.hip
    src/shelf/inference/execution/launch_boundary_fast.hip
    src/shelf/inference/execution/launch_final_rotate.hip
    src/shelf/inference/execution/execution_context.hip
    src/shelf/inference/execution/gemm_lt.hip
    src/shelf/inference/execution/fp8_ptpc_dispatch.hip
    src/shelf/inference/execution/gdn_conv_dispatch.hip
    src/shelf/inference/execution/gdn_recurrence_dispatch.hip
    src/shelf/inference/execution/kv_append_dispatch.hip
    src/shelf/inference/execution/moe_dispatch.hip
    src/shelf/inference/execution/hyper_connection_dispatch.hip
    src/shelf/inference/execution/ple_dispatch.hip
    src/shelf/inference/execution/qsa_dispatch.hip
    src/shelf/inference/execution/optimized_dispatch.hip
    src/shelf/inference/execution/paged_attention_dispatch.hip
    src/shelf/inference/execution/physical_launch.hip
    src/shelf/inference/execution/weight_slot_validation.cpp
    src/shelf/inference/execution/sampling_dispatch.hip
)
target_compile_features(shelf_inference_execution PRIVATE cxx_std_20)
target_include_directories(shelf_inference_execution PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
find_library(SHELF_HIPBLASLT_LIBRARY NAMES hipblaslt PATHS "${SHELF_ROCM_ROOT}/lib" NO_DEFAULT_PATH)
target_link_libraries(shelf_inference_execution PUBLIC shelf_core shelf_cpu_moe shelf_cpu_moe_runtime shelf_gpu shelf_gpu_mcu shelf_runtime shelf_inference_state shelf_inference_scheduling shelf_kernels_optimized shelf_kernels_arch shelf_kernels_correctness shelf_quant_reference)
if(SHELF_HIPBLASLT_LIBRARY)
    target_link_libraries(shelf_inference_execution PUBLIC "${SHELF_HIPBLASLT_LIBRARY}")
else()
    message(FATAL_ERROR "hipblaslt was not found under ${SHELF_ROCM_ROOT}/lib")
endif()
target_compile_options(shelf_inference_execution PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)

# Qwen3.5 model sources.
set(
    SHELF_QWEN35_SOURCES
    src/shelf/models/qwen35/model/qwen35_config.cpp
    src/shelf/models/qwen35/weights/model_weights.cpp
    src/shelf/models/qwen35/weights/tensor_parallel_plan.cpp
    src/shelf/models/qwen35/model/tensor_parallel_context.cpp
    src/shelf/models/qwen35/model/qwen35_model.cpp
)

# Family-neutral model connection layer: the checkpoint identity gate and the Graph
# emitter / shape checks that every family lowering uses. It names no family.
add_library(shelf_model_common STATIC
    src/shelf/models/common/model_identity.cpp
    src/shelf/models/common/rope_profile.cpp
    src/shelf/models/common/weight_slot.cpp
    src/shelf/models/common/tensor_partition.cpp
)
target_compile_features(shelf_model_common PRIVATE cxx_std_20)
target_include_directories(shelf_model_common PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(shelf_model_common SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/vendor")
target_link_libraries(shelf_model_common PUBLIC shelf_core shelf_weights shelf_io shelf_quant_reference shelf_runtime)
target_compile_options(shelf_model_common PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)

find_package(Threads REQUIRED)

add_library(shelf_qwen35 STATIC ${SHELF_QWEN35_SOURCES})
target_compile_features(shelf_qwen35 PRIVATE cxx_std_20)
target_include_directories(shelf_qwen35 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(shelf_qwen35 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_include_directories(shelf_qwen35 SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/vendor")
target_link_libraries(shelf_qwen35 PUBLIC shelf_dflash2 shelf_moe shelf_model_common shelf_weights shelf_io shelf_inference_state shelf_kernels_arch shelf_quant_reference shelf_quant_format shelf_quant_bundle shelf_runtime)
target_compile_options(shelf_qwen35 PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)


# Family-neutral routed-expert residency cache. A model family describes its expert planes
# with moe::ExpertResidency; the cache itself knows nothing about the checkpoint.
add_library(shelf_moe STATIC
    src/shelf/models/common/moe/expert_cache.cpp
)
target_compile_features(shelf_moe PRIVATE cxx_std_20)
target_include_directories(shelf_moe PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(shelf_moe PUBLIC shelf_core shelf_weights shelf_gpu)
target_compile_options(shelf_moe PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)

# Qwen4 family: the shared text architecture (config, PLE, QSA, GDN, body and layer
# lowering, rank load), the routed-expert module, and the two checkpoint contracts
# (qwen4_exp, qwen4_moe). One target; the checkpoint identity only selects an adapter.
set(
    SHELF_QWEN4_SOURCES
    src/shelf/models/qwen4/model/config.cpp
    src/shelf/models/qwen4/model/tensor_parallel_context.cpp
    src/shelf/models/qwen4/ple/input.cpp
    src/shelf/models/qwen4/ple/table.cpp
    src/shelf/models/qwen4/model/ple_geometry.cpp
    src/shelf/models/qwen4/model/direct_forward.hip
    src/shelf/models/qwen4/model/executor_footprint.cpp
    src/shelf/models/qwen4/model/megakernel_eligibility.cpp
    src/shelf/models/qwen4/model/megakernel_dispatch.hip
    src/shelf/models/qwen4/model/mcu_batch_decode.hip
    src/shelf/models/qwen4/model/mcu_mtp_verify.hip
    src/shelf/models/qwen4/model/mcu_batch_mtp.hip
    src/shelf/models/qwen4/model/mcu_tp_p2p.hip
    src/shelf/models/qwen4/model/mcu_worker_images.cpp
    src/shelf/models/qwen4/exp/megakernel_dispatch.hip
    src/shelf/models/qwen4/moe/config.cpp
    src/shelf/models/qwen4/moe/expert_residency.cpp
    src/shelf/models/qwen4/exp/model.cpp
    src/shelf/models/qwen4/exp/load.cpp
    src/shelf/models/qwen4/exp/executor_definition.cpp
    src/shelf/models/qwen4/exp/tp_rank_model.cpp
    src/shelf/models/qwen4/moe/model.cpp
    src/shelf/models/qwen4/moe/executor_definition.cpp
    src/shelf/models/qwen4/moe/load.cpp
    src/shelf/models/qwen4/moe/tp_rank_model.cpp
    src/shelf/models/qwen4/clef/clef_head_config.cpp
    src/shelf/models/qwen4/clef/clef_head_weights.cpp
    src/shelf/models/qwen4/clef/clef_head_cpu.cpp
    src/shelf/models/qwen4/clef/clef_head_kernels.hip
    src/shelf/models/qwen4/clef/clef_hidden_cache.hip
    src/shelf/models/qwen4/clef/clef_head_executor.hip
    src/shelf/models/qwen4/vision/vision_weights.cpp
    src/shelf/models/qwen4/vision/vision_encoder.hip
    src/shelf/models/qwen4/kernels/qwen4_35b/megakernel.hip
    src/shelf/models/qwen4/kernels/qwen4_35b/verify_megakernel.hip
    src/shelf/models/qwen4/kernels/qwen4_flashnext/megakernel.hip
    src/shelf/models/qwen4/kernels/qwen4_flashnext/verify_megakernel.hip
)

add_library(shelf_qwen4 STATIC ${SHELF_QWEN4_SOURCES})
target_compile_features(shelf_qwen4 PRIVATE cxx_std_20)
target_include_directories(shelf_qwen4 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(shelf_qwen4 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_include_directories(shelf_qwen4 SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/vendor")
target_link_libraries(shelf_qwen4 PUBLIC
    shelf_moe shelf_model_common shelf_io shelf_quant_format
    shelf_quant_reference shelf_runtime shelf_weights shelf_quant_bundle shelf_gpu
    shelf_quant_ngram shelf_inference_state shelf_inference_scheduling shelf_inference_execution
    shelf_kernels_device shelf_kernels_arch shelf_opaque_state shelf_engine_core Threads::Threads)
target_compile_options(shelf_qwen4 PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)
shelf_set_hip_archs(shelf_qwen4)
target_include_directories(shelf_qwen4 PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/gen")
shelf_embed_gpu_mcu_worker_hsaco(
    qwen4_verify
    src/shelf/models/qwen4/kernels/qwen4_35b/mcu_verify_megakernel.hip
    shelf_qwen4
    "${CMAKE_SOURCE_DIR}/include/shelf/models/qwen4/kernels/qwen4_35b/mcu_qwen4_abi.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/models/qwen4/kernels/qwen4_35b/megakernel.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/models/qwen4/kernels/qwen4_35b/detail/common_device.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/models/qwen4/kernels/qwen4_35b/detail/qsa_indexer_batch.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/models/qwen4/kernels/qwen4_35b/detail/mcu_exl3_dotm.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/models/qwen4/kernels/qwen4_35b/detail/mcu_qsa_batch.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/models/qwen4/kernels/qwen4_35b/detail/mcu_verify_body.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/fused/detail/rotg4_encode.h"
)
shelf_embed_gpu_mcu_worker_hsaco(
    qwen4_batch_decode
    src/shelf/models/qwen4/kernels/qwen4_35b/mcu_batch_decode_megakernel.hip
    shelf_qwen4
    "${CMAKE_SOURCE_DIR}/include/shelf/models/qwen4/kernels/qwen4_35b/mcu_qwen4_abi.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/models/qwen4/kernels/qwen4_35b/megakernel.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/arch/ple/ple_gather.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/components/gpu_mcu/execution/multi_req_batch_abi.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/models/qwen4/kernels/qwen4_35b/mcu_batch_lm_head.hip"
    "${CMAKE_SOURCE_DIR}/src/shelf/models/qwen4/kernels/qwen4_35b/detail/common_device.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/models/qwen4/kernels/qwen4_35b/detail/qsa_indexer_batch.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/models/qwen4/kernels/qwen4_35b/detail/mcu_exl3_dotm.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/models/qwen4/kernels/qwen4_35b/detail/mcu_qsa_batch.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/models/qwen4/kernels/qwen4_35b/detail/mcu_verify_body.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/fused/detail/rotg4_encode.h"
)
shelf_embed_gpu_mcu_worker_hsaco(
    qwen4_batch_decode_m16
    src/shelf/models/qwen4/kernels/qwen4_35b/mcu_batch_decode_m16_megakernel.hip
    shelf_qwen4
    "${CMAKE_SOURCE_DIR}/include/shelf/models/qwen4/kernels/qwen4_35b/mcu_qwen4_abi.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/models/qwen4/kernels/qwen4_35b/megakernel.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/components/gpu_mcu/execution/multi_req_batch_abi.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/models/qwen4/kernels/qwen4_35b/detail/common_device.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/models/qwen4/kernels/qwen4_35b/detail/qsa_indexer_batch.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/models/qwen4/kernels/qwen4_35b/detail/mcu_exl3_dotm.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/models/qwen4/kernels/qwen4_35b/detail/mcu_qsa_batch.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/fused/detail/rotg4_encode.h"
)
shelf_embed_gpu_mcu_worker_hsaco(
    qwen4_mtp_draft
    src/shelf/models/qwen4/kernels/qwen4_35b/mtp_draft_megakernel.hip
    shelf_qwen4
    "${CMAKE_SOURCE_DIR}/include/shelf/models/qwen4/kernels/qwen4_35b/mcu_qwen4_abi.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/models/qwen4/kernels/qwen4_35b/megakernel.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/models/qwen4/kernels/qwen4_35b/mtp_draft_megakernel.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/models/qwen4/kernels/qwen4_35b/detail/common_device.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/models/qwen4/kernels/qwen4_35b/detail/qsa_indexer_batch.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/models/qwen4/kernels/qwen4_35b/detail/mcu_exl3_dotm.h"
)
shelf_embed_gpu_mcu_worker_hsaco(
    qwen4_batch_mtp_draft
    src/shelf/models/qwen4/kernels/qwen4_35b/mcu_batch_mtp_draft.hip
    shelf_qwen4
    "${CMAKE_SOURCE_DIR}/include/shelf/models/qwen4/kernels/qwen4_35b/mcu_qwen4_abi.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/models/qwen4/kernels/qwen4_35b/mcu_batch_mtp_abi.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/components/gpu_mcu/execution/shadow_ngram.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/components/gpu_mcu/sampling/in_wgp_sampling_engine.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/models/qwen4/kernels/qwen4_35b/megakernel.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/arch/ple/ple_gather.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/models/qwen4/kernels/qwen4_35b/detail/common_device.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/models/qwen4/kernels/qwen4_35b/detail/qsa_indexer_batch.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/models/qwen4/kernels/qwen4_35b/detail/mcu_exl3_dotm.h"
    "${CMAKE_SOURCE_DIR}/src/shelf/models/qwen4/kernels/qwen4_35b/detail/mcu_qsa_batch.h"
)

add_library(shelf_mistral5_model STATIC
    src/shelf/models/mistral5/config.cpp
    src/shelf/models/mistral5/state/checkpoint.cpp
    src/shelf/models/mistral5/state/residency.cpp
    src/shelf/models/mistral5/kernels/ops.hip
    src/shelf/models/mistral5/kernels/gdp.hip
    src/shelf/models/mistral5/kernels/dsa.hip
    src/shelf/models/mistral5/kernels/moe.hip
    src/shelf/models/mistral5/kernels/mtp.hip
    src/shelf/models/mistral5/kernels/p2p_fused.hip
    src/shelf/models/mistral5/state/tp_team.cpp
    src/shelf/models/mistral5/state/graph.cpp
    src/shelf/models/mistral5/state/slot_pool.cpp
    src/shelf/models/mistral5/mcu_v2/runtime.hip
    src/shelf/models/mistral5/mcu_v2/worker_images.cpp
    src/shelf/models/mistral5/backend.cpp
    src/shelf/models/mistral5/runner.cpp
    src/shelf/models/mistral5/reference_cpu.cpp
)
target_compile_features(shelf_mistral5_model PRIVATE cxx_std_20)
target_include_directories(shelf_mistral5_model PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(shelf_mistral5_model PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/gen")
target_include_directories(shelf_mistral5_model SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/vendor")
target_link_libraries(shelf_mistral5_model PUBLIC
    shelf_core
    shelf_io
    shelf_gpu
    shelf_gpu_mcu
    shelf_engine_core
    shelf_kernels_device
    shelf_quant_reference
    shelf_kernels_optimized
    shelf_spec_budget
    shelf_spec_coupling
    shelf_logit_processors
    shelf_prefix_radix
    shelf_tp_host
    shelf_hip_graph_util
    shelf_quant_io
)
target_compile_options(shelf_mistral5_model PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)
shelf_set_hip_archs(shelf_mistral5_model)

shelf_embed_gpu_mcu_worker_hsaco(
    m5_ops
    src/shelf/models/mistral5/kernels/ops.hip
    shelf_mistral5_model
    "${CMAKE_SOURCE_DIR}/include/shelf/models/mistral5/kernels/ops.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/models/mistral5/state/residency.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/components/gpu_mcu/infrastructure/launch_recorder.h"
)
shelf_embed_gpu_mcu_worker_hsaco(
    m5_moe
    src/shelf/models/mistral5/kernels/moe.hip
    shelf_mistral5_model
    "${CMAKE_SOURCE_DIR}/include/shelf/models/mistral5/kernels/moe.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/models/mistral5/state/residency.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/components/gpu_mcu/infrastructure/launch_recorder.h"
)
shelf_embed_gpu_mcu_worker_hsaco(
    m5_gdp
    src/shelf/models/mistral5/kernels/gdp.hip
    shelf_mistral5_model
    "${CMAKE_SOURCE_DIR}/include/shelf/models/mistral5/kernels/gdp.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/models/mistral5/state/graph.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/components/gpu_mcu/infrastructure/launch_recorder.h"
)
shelf_embed_gpu_mcu_worker_hsaco(
    m5_dsa
    src/shelf/models/mistral5/kernels/dsa.hip
    shelf_mistral5_model
    "${CMAKE_SOURCE_DIR}/include/shelf/models/mistral5/kernels/dsa.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/models/mistral5/state/graph.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/components/gpu_mcu/infrastructure/launch_recorder.h"
)
shelf_embed_gpu_mcu_worker_hsaco(
    m5_tp
    src/shelf/models/mistral5/kernels/p2p_fused.hip
    shelf_mistral5_model
    "${CMAKE_SOURCE_DIR}/include/shelf/models/mistral5/state/tp_team.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/models/mistral5/state/residency.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/components/gpu_mcu/infrastructure/launch_recorder.h"
)
shelf_embed_gpu_mcu_worker_hsaco(
    m5_mtp
    src/shelf/models/mistral5/kernels/mtp.hip
    shelf_mistral5_model
    "${CMAKE_SOURCE_DIR}/include/shelf/models/mistral5/kernels/mtp.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/models/mistral5/state/graph.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/components/gpu_mcu/infrastructure/launch_recorder.h"
)
shelf_embed_gpu_mcu_worker_hsaco(
    m5_ext_linear
    src/shelf/kernels/optimized/linear/m5_ext_linear_hsaco.hip
    shelf_mistral5_model
    "${CMAKE_SOURCE_DIR}/src/shelf/kernels/optimized/linear/bf16.hip"
    "${CMAKE_SOURCE_DIR}/src/shelf/kernels/optimized/linear/lm_head_int8.hip"
    "${CMAKE_SOURCE_DIR}/src/shelf/kernels/optimized/linear/mxfp4.hip"
    "${CMAKE_SOURCE_DIR}/src/shelf/kernels/optimized/linear/mxfp8.hip"
    "${CMAKE_SOURCE_DIR}/include/shelf/components/gpu_mcu/infrastructure/launch_recorder.h"
)
shelf_embed_gpu_mcu_worker_hsaco(
    m5_ctrl
    src/shelf/models/mistral5/mcu_v2/ctrl_kernels.hip
    shelf_mistral5_model
    "${CMAKE_SOURCE_DIR}/include/shelf/models/mistral5/mcu_v2/abi.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/models/mistral5/state/graph.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/models/mistral5/state/residency.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/optimized/sampling_rng.h"
)

# Model weight loading entry for the qwen35 family: the one place that links both the
# dense and the MoE loaders and picks between them.
add_library(shelf_models STATIC
    src/shelf/models/inkling2/config.cpp
    src/shelf/models/inkling2/checkpoint.cpp
    src/shelf/models/inkling2/reference.cpp
    src/shelf/models/inkling2/gpu_ops.hip
    src/shelf/models/inkling2/decode_ops.hip
    src/shelf/models/inkling2/exl3_decode.hip
    src/shelf/models/inkling2/mcu_decode.hip
    src/shelf/models/inkling2/dspark.hip
    src/shelf/models/inkling2/executor.cpp
    src/shelf/models/inkling2/runner.cpp
    src/shelf/models/inkling2/compute.cpp
    src/shelf/models/common/direct_ops.hip
    src/shelf/models/hunyuan_dense/model/config.cpp
    src/shelf/models/hunyuan_dense/model/direct_forward.hip
    src/shelf/models/hunyuan_dense/model/decode_dispatch.hip
    src/shelf/models/hunyuan_dense/kernels/decode.hip
    src/shelf/models/hunyuan_dense/model/executor_definition.cpp
    src/shelf/models/hunyuan_dense/weights/model_weights.cpp
    src/shelf/models/muse_glimmer/model/config.cpp
    src/shelf/models/muse_glimmer/model/direct_forward.hip
    src/shelf/models/muse_glimmer/model/executor_definition.cpp
    src/shelf/models/muse_glimmer/model/mcu_decode.hip
    src/shelf/models/muse_glimmer/model/mcu_worker_images.cpp
    src/shelf/models/muse_glimmer/model/franken_ple.hip
    src/shelf/models/muse_glimmer/model/dstreamer.hip
    src/shelf/models/muse_glimmer/model/qsa_sidecar.hip
    src/shelf/models/muse_glimmer/model/kv_bank.hip
    src/shelf/models/muse_glimmer/model/sidecar_v6.cpp
    src/shelf/models/muse_glimmer/model/verify_mk_dispatch.hip
    src/shelf/models/muse_glimmer/kernels/nope_crystal_spike.hip
    src/shelf/models/muse_glimmer/kernels/sparse_attention.hip
    src/shelf/models/muse_glimmer/kernels/qsa_teacher_dump.hip
    src/shelf/models/muse_glimmer/kernels/verify_megakernel.hip
    src/shelf/models/muse_glimmer/weights/model_weights.cpp
    src/shelf/models/muse_glimmer/weights/tp_rank_model.cpp
    src/shelf/models/muse_glimmer/vision/vision_weights.cpp
    src/shelf/models/muse_glimmer/vision/vision_encoder.hip
    src/shelf/models/plamo3/model/config.cpp
    src/shelf/models/plamo3/model/direct_forward.hip
    src/shelf/models/plamo3/model/megakernel_dispatch.hip
    src/shelf/models/plamo3/kernels/megakernel.hip
    src/shelf/models/plamo3/model/executor_definition.cpp
    src/shelf/models/plamo3/weights/model_weights.cpp
    src/shelf/models/model_classification.cpp
    src/shelf/models/model_descriptor.cpp
    src/shelf/models/loaded_model.cpp
    src/shelf/models/model_info.cpp
    src/shelf/models/model_policy.cpp
    src/shelf/models/private_target_weights.cpp
    src/shelf/models/tp_rank_model.cpp
    src/shelf/models/register_runners.cpp
    src/shelf/models/clef_head.cpp
    src/shelf/models/vision_encoder.cpp)
target_compile_features(shelf_models PRIVATE cxx_std_20)
target_include_directories(shelf_models PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(shelf_models PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_BINARY_DIR}/gen")
target_include_directories(shelf_models SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/vendor")
target_link_libraries(shelf_models PUBLIC shelf_moe shelf_qwen35 shelf_qwen35_runtime shelf_qwen4 shelf_hy4_model shelf_mistral5_model shelf_kernels_device shelf_gpu shelf_gpu_mcu)
target_compile_options(shelf_models PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type -Werror=switch)
shelf_set_hip_archs(shelf_models)
shelf_embed_gpu_mcu_worker_hsaco(
    muse_glimmer_mcu
    src/shelf/models/muse_glimmer/kernels/mcu_workers.hip
    shelf_models
    "${CMAKE_SOURCE_DIR}/include/shelf/models/muse_glimmer/kernels/mcu_abi.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/models/muse_glimmer/kernels/exl3_sdot4_device.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/fused/detail/rotg4_encode.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/components/tp/p2p_protocol_contract.h"
)
shelf_embed_gpu_mcu_worker_hsaco(
    inkling2_exl3_decode
    src/shelf/models/inkling2/mcu_decode_megakernel.hip
    shelf_gpu_mcu
    "${CMAKE_SOURCE_DIR}/include/shelf/models/inkling2/mcu_decode_abi.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/models/inkling2/gpu_ops.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/optimized/linear/exl3_family/fwht.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/kernels/optimized/linear/exl3_family/mul24/unpack_fast.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/quantization/exl3/exl3_int8.h"
    "${CMAKE_SOURCE_DIR}/include/shelf/components/gpu_mcu/infrastructure/mcu_chain.h"
)

# Family-neutral speculative drafter runtime (MTP). The lowering of a family's MTP
# block stays in that family; the drafter graph, reserve, snapshot and batch step are
# shared by dense, QSA and Qwen4Exp.
add_library(shelf_mtp STATIC
    src/shelf/runtime/mtp/mtp_drafter.cpp
)
target_compile_features(shelf_mtp PRIVATE cxx_std_20)
target_include_directories(shelf_mtp PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(shelf_mtp PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(shelf_mtp PUBLIC
    shelf_runtime
    shelf_inference_state
    shelf_inference_execution
    shelf_kernels_optimized
    shelf_kernels_arch
    shelf_gpu
)
target_compile_options(shelf_mtp PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)
shelf_set_hip_archs(shelf_mtp)

add_library(shelf_qwen35_runtime STATIC
    src/shelf/models/qwen35/model/direct_forward.hip
    src/shelf/models/qwen35/model/executor_definition.cpp
    src/shelf/models/qwen35/model/megakernel_dispatch.hip
    src/shelf/models/qwen35/kernels/megakernel.hip
    src/shelf/models/qwen35/kernels/verify_megakernel.hip
    src/shelf/models/qwen35/weights/tp_rank_model.cpp
)
target_compile_features(shelf_qwen35_runtime PRIVATE cxx_std_20)
target_include_directories(shelf_qwen35_runtime PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(shelf_qwen35_runtime PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(shelf_qwen35_runtime PUBLIC shelf_dflash2 shelf_mtp shelf_qwen35 shelf_inference_state shelf_inference_scheduling shelf_inference_execution shelf_inference_prefix shelf_kernels_correctness shelf_qwen35_kernels_optimized shelf_runtime shelf_gpu)
target_compile_options(shelf_qwen35_runtime PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)
shelf_set_hip_archs(shelf_qwen35_runtime)
if(SHELF_HIP_GRAPH)
    set_source_files_properties(
        src/shelf/inference/execution/direct_ops.hip
        src/shelf/inference/execution/execution_context.hip
        src/shelf/runtime/dflash2/executor.hip
        src/shelf/runtime/tp/hip_peer_tp_transport.hip
        src/shelf/runtime/executor.hip
        PROPERTIES COMPILE_DEFINITIONS "SHELF_HIP_GRAPH")
endif()

# Execution orchestration above the model layer. It resolves a request through
# shelf::models and drives shelf::runtime; the application only sees its public API.
add_library(shelf_engine STATIC
    src/shelf/engine/compute_session.hip
    src/shelf/engine/muse_kv_fork.hip
    src/shelf/engine/legacy_graph_model_runner.hip
    src/shelf/engine/mm_payload.cpp
    src/shelf/engine/speculation.hip
    src/shelf/engine/serve.hip
)
target_compile_features(shelf_engine PRIVATE cxx_std_20)
target_include_directories(shelf_engine PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(shelf_engine PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(shelf_engine PUBLIC
    shelf_engine_core
    shelf_models
    shelf_runtime
    shelf_dflash2
    shelf_mtp
    shelf_inference_execution
    shelf_gpu
)
target_compile_options(shelf_engine PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)
shelf_set_hip_archs(shelf_engine)

# Aggregate INTERFACE target. Tests and benchmarks link against this.
add_library(shelf INTERFACE)
target_link_libraries(
    shelf
    INTERFACE
        shelf_core
        shelf_gpu
        shelf_io
        shelf_weights
        shelf_kernels_correctness
        shelf_kernels_optimized
        shelf_kernels_fused
        shelf_kernels_arch
        shelf_qwen35_kernels_optimized
        shelf_runtime
        shelf_inference_state
        shelf_inference_scheduling
        shelf_inference_execution
        shelf_qwen35
        shelf_mtp
        shelf_qwen35_runtime
        shelf_models
        shelf_engine
        shelf_quant_format
        shelf_quant_bundle
)

# Quantized safetensors manifest contract (schema / CRC32). Header-only
# runtime resolution lives in include/shelf/quantization/manifest/.
add_library(shelf_quant_format STATIC
    src/shelf/quantization/manifest/crc32.cpp
    src/shelf/quantization/manifest/manifest_v4.cpp
    src/shelf/quantization/manifest/quantized_manifest.cpp
)
target_compile_features(shelf_quant_format PRIVATE cxx_std_20)
target_include_directories(shelf_quant_format PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(shelf_quant_format SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/vendor")
target_link_libraries(shelf_quant_format PUBLIC shelf_core)
target_compile_options(shelf_quant_format PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)

# Quantized bundle I/O (bundle reader / HF adapter) over the manifest contract.
add_library(shelf_quant_bundle STATIC
    src/shelf/quantization/bundle/hf_manifest.cpp
    src/shelf/quantization/bundle/quantized_model_reader.cpp
)
target_compile_features(shelf_quant_bundle PRIVATE cxx_std_20)
target_include_directories(shelf_quant_bundle PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(shelf_quant_bundle PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_include_directories(shelf_quant_bundle SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/vendor")
target_link_libraries(shelf_quant_bundle PUBLIC shelf_quant_format shelf_io)
target_compile_options(shelf_quant_bundle PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)

add_library(shelf_quant_ngram STATIC src/shelf/quantization/ngram/ngram.cpp)
target_compile_features(shelf_quant_ngram PRIVATE cxx_std_20)
target_include_directories(shelf_quant_ngram PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(shelf_quant_ngram SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/vendor")
target_link_libraries(shelf_quant_ngram PUBLIC shelf_core shelf_io)
target_compile_options(shelf_quant_ngram PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)

find_package(Threads REQUIRED)
add_library(shelf_ngram_quant_c SHARED
    src/shelf/quantization/ngram/ngram_c_api.cpp
    src/shelf/quantization/ngram/ngram.cpp
    src/shelf/io/safetensors_reader.cpp
)
target_compile_features(shelf_ngram_quant_c PRIVATE cxx_std_20)
target_include_directories(shelf_ngram_quant_c PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(shelf_ngram_quant_c SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/vendor")
target_link_libraries(shelf_ngram_quant_c PRIVATE hip::host Threads::Threads)
