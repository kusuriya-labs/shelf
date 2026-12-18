# Shelf test targets.
#
# Test policy:
#   - required: self-contained contract / correctness tests.
#     Repository + ROCm + 1 GPU only. No external files.
#   - optional: external-model / heavy tests. Built only when
#     SHELF_BUILD_OPTIONAL_TESTS=ON.
#
# File layout follows the same taxonomy, in this order:
#   1. test helper (shelf-gpu-test-runner, shared fixtures)
#   2. required — self-contained contract / correctness
#   3. benchmarks-only smoke (SHELF_BUILD_BENCHMARKS)
#   4. optional — current regression / infrastructure acceptance
#
#
# Included via tests/CMakeLists.txt (thin wrapper).

set(_SHELF_TESTS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(shelf-gpu-test-runner
    "${_SHELF_TESTS_ROOT}/support/gpu_test_runner/main.cpp"
)
target_compile_features(shelf-gpu-test-runner PRIVATE cxx_std_20)

add_custom_target(shelf-required-tests DEPENDS shelf-compute)

# shelf_add_test(
#   NAME <test>
#   SOURCE <relpath from tests/>
#   [LABELS <label...>]
#   [LIBRARIES <libs...>]
#   [TIMEOUT <sec>]
#   [GPU_COUNT <n>]
#   [GPU_COST_GB <gb>]
# )
#
# Links exactly the listed libraries (never the shelf aggregate).
# GPU_COUNT > 0 wraps the test in shelf-gpu-test-runner:
# integrated GPUs are dropped from the candidate list, VRAM budget reservation
# (per-GPU budget derived from the device's own VRAM, forced by --budget-gb /
# env SHELF_TEST_GPU_BUDGET_GB), GPU assignment via HIP_VISIBLE_DEVICES,
# hard deadline (SIGKILL on timeout), exit code normalization. Exit 77 is
# reported as CTest SKIP, but required acceptance still counts it as a failure.
function(shelf_add_test)
    cmake_parse_arguments(
        SHELF_TEST
        ""
        "NAME;SOURCE;TIMEOUT;GPU_COUNT;GPU_COST_GB"
        "LIBRARIES;LABELS;DEFS;DEPENDS"
        ${ARGN}
    )
    add_executable(${SHELF_TEST_NAME} "${_SHELF_TESTS_ROOT}/${SHELF_TEST_SOURCE}")
    if("required" IN_LIST SHELF_TEST_LABELS)
        add_dependencies(shelf-required-tests ${SHELF_TEST_NAME})
    endif()
    shelf_set_rocm_rpath(${SHELF_TEST_NAME})
    shelf_set_hip_archs(${SHELF_TEST_NAME})
    target_compile_features(${SHELF_TEST_NAME} PRIVATE cxx_std_20)
    target_include_directories(${SHELF_TEST_NAME} PRIVATE "${_SHELF_TESTS_ROOT}")
    target_link_libraries(${SHELF_TEST_NAME} PRIVATE ${SHELF_TEST_LIBRARIES})
    if(SHELF_TEST_DEFS)
        target_compile_definitions(${SHELF_TEST_NAME} PRIVATE ${SHELF_TEST_DEFS})
    endif()
    if(SHELF_TEST_DEPENDS)
        add_dependencies(${SHELF_TEST_NAME} ${SHELF_TEST_DEPENDS})
    endif()
    if(SHELF_TEST_GPU_COUNT GREATER 0)
        if(NOT SHELF_TEST_TIMEOUT)
            set(SHELF_TEST_TIMEOUT 120)
        endif()
        if(NOT SHELF_TEST_GPU_COST_GB)
            set(SHELF_TEST_GPU_COST_GB 1)
        endif()
        math(EXPR SHELF_TEST_BACKSTOP "${SHELF_TEST_TIMEOUT} + 960")
        add_test(NAME ${SHELF_TEST_NAME} COMMAND shelf-gpu-test-runner
            --gpu-count ${SHELF_TEST_GPU_COUNT}
            --cost-gb ${SHELF_TEST_GPU_COST_GB}
            --timeout ${SHELF_TEST_TIMEOUT}
            --state-dir "${CMAKE_BINARY_DIR}/gpu-test-state"
            -- $<TARGET_FILE:${SHELF_TEST_NAME}>)
        add_dependencies(${SHELF_TEST_NAME} shelf-gpu-test-runner)
        set_tests_properties(${SHELF_TEST_NAME} PROPERTIES TIMEOUT ${SHELF_TEST_BACKSTOP})
    else()
        add_test(NAME ${SHELF_TEST_NAME} COMMAND ${SHELF_TEST_NAME})
        if(SHELF_TEST_TIMEOUT)
            set_tests_properties(${SHELF_TEST_NAME} PROPERTIES TIMEOUT ${SHELF_TEST_TIMEOUT})
        endif()
    endif()
    set_tests_properties(${SHELF_TEST_NAME} PROPERTIES
        LABELS "${SHELF_TEST_LABELS}"
        SKIP_RETURN_CODE 77)
endfunction()

# ---------------------------------------------------------------------------
# required — self-contained contract / correctness tests
# ---------------------------------------------------------------------------

shelf_add_test(NAME test_arena_budget SOURCE unit/test_arena_budget.cpp LABELS "cpu;required")
target_include_directories(test_arena_budget PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_jsonl_input SOURCE unit/test_jsonl_input.cpp LABELS "cpu;required" TIMEOUT 15)
target_include_directories(test_jsonl_input PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_stdio_request_parse SOURCE unit/test_stdio_request_parse.cpp LABELS "cpu;required" TIMEOUT 15 LIBRARIES shelf_inference_scheduling)
target_include_directories(test_stdio_request_parse PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_include_directories(test_stdio_request_parse SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/vendor")
shelf_add_test(NAME test_vision_payload SOURCE unit/test_vision_payload.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_engine)
target_include_directories(test_vision_payload PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_include_directories(test_vision_payload SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/vendor")
shelf_add_test(NAME test_prefix_cache_retention SOURCE unit/test_prefix_cache_retention.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_inference_prefix)
shelf_add_test(NAME test_post_thinking_sampling SOURCE unit/test_post_thinking_sampling.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35_runtime shelf_models)
target_sources(test_post_thinking_sampling PRIVATE "${CMAKE_SOURCE_DIR}/src/apps/compute/compute_cli.cpp")
target_include_directories(test_post_thinking_sampling PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_include_directories(test_post_thinking_sampling SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/vendor")
shelf_add_test(NAME test_presence_penalty SOURCE unit/test_presence_penalty.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35_runtime shelf_models)
add_test(NAME test_required_acceptance COMMAND python3 "${_SHELF_TESTS_ROOT}/unit/test_required_acceptance.py")
set_tests_properties(test_required_acceptance PROPERTIES LABELS "cpu;required")
add_test(NAME test_cmake_test_taxonomy COMMAND python3 "${_SHELF_TESTS_ROOT}/unit/test_cmake_test_taxonomy.py")
set_tests_properties(test_cmake_test_taxonomy PROPERTIES LABELS "cpu;required"
    ENVIRONMENT "SHELF_TEST_CMAKE_BUILD=${CMAKE_BINARY_DIR}")
add_test(NAME test_kld_report COMMAND python3 "${_SHELF_TESTS_ROOT}/unit/test_kld_report.py")
set_tests_properties(test_kld_report PROPERTIES LABELS "cpu;required")
add_test(NAME test_exl3_validate COMMAND python3 "${_SHELF_TESTS_ROOT}/unit/test_exl3_validate.py")
set_tests_properties(test_exl3_validate PROPERTIES LABELS "cpu;required")
add_test(NAME test_quantizer_cli_boundaries COMMAND python3 "${_SHELF_TESTS_ROOT}/unit/test_quantizer_cli_boundaries.py")
set_tests_properties(test_quantizer_cli_boundaries PROPERTIES LABELS "cpu;required" TIMEOUT 30)
add_test(NAME test_server_ignore_eos_readiness COMMAND python3 "${_SHELF_TESTS_ROOT}/server/test_server_ignore_eos_readiness.py")
set_tests_properties(test_server_ignore_eos_readiness PROPERTIES LABELS "cpu;required" TIMEOUT 30)
add_test(NAME test_server_arena_gib COMMAND python3 "${_SHELF_TESTS_ROOT}/unit/test_server_arena_gib.py")
set_tests_properties(test_server_arena_gib PROPERTIES LABELS "cpu;required")
add_test(NAME test_server_ja_langmix_guard COMMAND python3 "${_SHELF_TESTS_ROOT}/unit/test_server_ja_langmix_guard.py")
set_tests_properties(test_server_ja_langmix_guard PROPERTIES LABELS "cpu;required")
add_test(NAME test_server_mtp_default COMMAND python3 "${_SHELF_TESTS_ROOT}/unit/test_server_mtp_default.py")
set_tests_properties(test_server_mtp_default PROPERTIES LABELS "cpu;required")
add_test(NAME test_server_auto_tp_default COMMAND python3 "${_SHELF_TESTS_ROOT}/unit/test_server_auto_tp_default.py")
set_tests_properties(test_server_auto_tp_default PROPERTIES LABELS "cpu;required"
    ENVIRONMENT "SHELF_COMPUTE=$<TARGET_FILE:shelf-compute>")
shelf_add_test(NAME test_auto_parallel_policy SOURCE unit/test_auto_parallel_policy.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35_runtime shelf_models shelf_hy4_flash)
target_sources(test_auto_parallel_policy PRIVATE "${CMAKE_SOURCE_DIR}/src/apps/compute/compute_cli.cpp")
target_include_directories(test_auto_parallel_policy PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_include_directories(test_auto_parallel_policy SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/vendor")
shelf_add_test(NAME test_compute_default_resolver SOURCE unit/test_compute_default_resolver.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35_runtime shelf_models)
target_sources(test_compute_default_resolver PRIVATE "${CMAKE_SOURCE_DIR}/src/apps/compute/compute_cli.cpp")
target_include_directories(test_compute_default_resolver PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_include_directories(test_compute_default_resolver SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/vendor")
add_test(NAME test_server_random_seed COMMAND python3 "${_SHELF_TESTS_ROOT}/unit/test_server_random_seed.py")
set_tests_properties(test_server_random_seed PROPERTIES LABELS "cpu;required")
add_test(NAME test_server_post_thinking COMMAND python3 "${_SHELF_TESTS_ROOT}/unit/test_server_post_thinking.py")
set_tests_properties(test_server_post_thinking PROPERTIES LABELS "cpu;required")
add_test(NAME test_server_presence_penalty COMMAND python3 "${_SHELF_TESTS_ROOT}/unit/test_server_presence_penalty.py")
set_tests_properties(test_server_presence_penalty PROPERTIES LABELS "cpu;required")
add_test(NAME test_server_thinking_soft_close COMMAND python3 "${_SHELF_TESTS_ROOT}/unit/test_server_thinking_soft_close.py")
set_tests_properties(test_server_thinking_soft_close PROPERTIES LABELS "cpu;required")
add_test(NAME test_plamo3_startup COMMAND python3 "${_SHELF_TESTS_ROOT}/server/test_plamo3_startup.py")
set_tests_properties(test_plamo3_startup PROPERTIES LABELS "cpu;required")
add_test(NAME test_strict_tool_stream_unit COMMAND python3 "${_SHELF_TESTS_ROOT}/server/test_strict_tool_stream_unit.py")
set_tests_properties(test_strict_tool_stream_unit PROPERTIES LABELS "cpu;required")
add_test(NAME test_qwen4_reasoning_codec COMMAND python3 "${_SHELF_TESTS_ROOT}/unit/test_qwen4_reasoning_codec.py")
set_tests_properties(test_qwen4_reasoning_codec PROPERTIES LABELS "cpu;required")
add_test(NAME test_pillar_d_stream_parser_contracts COMMAND python3 "${_SHELF_TESTS_ROOT}/unit/test_pillar_d_stream_parser_contracts.py")
set_tests_properties(test_pillar_d_stream_parser_contracts PROPERTIES LABELS "cpu;required" TIMEOUT 30)
set_source_files_properties(unit/test_pillar_d_sampling_guard_contracts.cpp PROPERTIES LANGUAGE HIP)
shelf_add_test(NAME test_pillar_d_sampling_guard_contracts SOURCE unit/test_pillar_d_sampling_guard_contracts.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_models shelf_qwen_hybrid shelf_runtime shelf_inference_scheduling)
target_include_directories(test_pillar_d_sampling_guard_contracts PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_include_directories(test_pillar_d_sampling_guard_contracts SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/vendor")
target_compile_options(test_pillar_d_sampling_guard_contracts PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)
add_test(NAME test_pillar_c_quantizer_contracts COMMAND python3 "${_SHELF_TESTS_ROOT}/unit/test_pillar_c_quantizer_contracts.py")
set_tests_properties(test_pillar_c_quantizer_contracts PROPERTIES LABELS "cpu;required" TIMEOUT 60)
shelf_add_test(NAME test_clef_head_cpu SOURCE unit/test_clef_head_cpu.cpp LABELS "cpu;required" TIMEOUT 60 LIBRARIES shelf_qwen4 shelf_inference_scheduling)
target_include_directories(test_clef_head_cpu PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_include_directories(test_clef_head_cpu SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/vendor")
shelf_add_test(NAME test_clef_head_gpu SOURCE unit/test_clef_head_gpu.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_qwen4)
target_compile_options(test_clef_head_gpu PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)
add_test(NAME test_systemone_protocol COMMAND python3 "${_SHELF_TESTS_ROOT}/unit/test_systemone_protocol.py")
set_tests_properties(test_systemone_protocol PROPERTIES LABELS "cpu;required" TIMEOUT 120
    ENVIRONMENT "SHELF_TEST_CLEF_CPU_BIN=$<TARGET_FILE:test_clef_head_cpu>")

shelf_add_test(NAME test_safetensors_writer SOURCE unit/test_safetensors_writer.cpp LABELS "cpu;required" LIBRARIES shelf_io)
add_executable(test_inkling2_checkpoint "${_SHELF_TESTS_ROOT}/unit/test_inkling2_checkpoint.cpp")
target_link_libraries(test_inkling2_checkpoint PRIVATE shelf_models)
shelf_set_rocm_rpath(test_inkling2_checkpoint)
add_dependencies(shelf-required-tests test_inkling2_checkpoint)
add_test(NAME test_inkling2_checkpoint COMMAND python3 "${_SHELF_TESTS_ROOT}/unit/inkling2_fixture.py"
    $<TARGET_FILE:test_inkling2_checkpoint>)
set_tests_properties(test_inkling2_checkpoint PROPERTIES LABELS "cpu;required" TIMEOUT 60)
shelf_add_test(NAME test_inkling2_reference SOURCE unit/test_inkling2_reference.cpp LABELS "cpu;required" LIBRARIES shelf_models)
add_executable(test_inkling2_gpu "${_SHELF_TESTS_ROOT}/unit/test_inkling2_gpu.cpp")
target_sources(test_inkling2_gpu PRIVATE
    unit/inkling2_gpu/fixtures.cpp
    unit/inkling2_gpu/kernels.cpp
    unit/inkling2_gpu/batch.cpp
    unit/inkling2_gpu/decode.cpp
    unit/inkling2_gpu/end_to_end.cpp
)
target_include_directories(test_inkling2_gpu PRIVATE "${_SHELF_TESTS_ROOT}")
target_link_libraries(test_inkling2_gpu PRIVATE shelf_models)
shelf_set_rocm_rpath(test_inkling2_gpu)
add_dependencies(test_inkling2_gpu shelf-gpu-test-runner)
add_dependencies(shelf-required-tests test_inkling2_gpu)
if(SHELF_BUILD_BENCHMARKS)
    set(_inkling2_bench_arg $<TARGET_FILE:shelf-bench>)
endif()
add_test(NAME test_inkling2_gpu COMMAND shelf-gpu-test-runner
    --gpu-count 1 --cost-gb 2 --timeout 240
    --state-dir "${CMAKE_BINARY_DIR}/gpu-test-state"
    -- python3 "${_SHELF_TESTS_ROOT}/unit/inkling2_fixture.py"
    $<TARGET_FILE:test_inkling2_gpu> gpu $<TARGET_FILE:shelf-compute> ${_inkling2_bench_arg})
unset(_inkling2_bench_arg)
set_tests_properties(test_inkling2_gpu PROPERTIES LABELS "gpu1;required" TIMEOUT 1200 SKIP_RETURN_CODE 77)
add_test(NAME test_inkling2_exl3_gpu COMMAND shelf-gpu-test-runner
    --gpu-count 1 --cost-gb 2 --timeout 240
    --state-dir "${CMAKE_BINARY_DIR}/gpu-test-state"
    -- python3 "${_SHELF_TESTS_ROOT}/unit/inkling2_fixture.py"
    $<TARGET_FILE:test_inkling2_gpu> exl3)
set_tests_properties(test_inkling2_exl3_gpu PROPERTIES LABELS "gpu1;required" TIMEOUT 1200 SKIP_RETURN_CODE 77)
foreach(model hunyuan_dense plamo3)
    add_test(NAME test_${model}_exl3_synthetic COMMAND shelf-gpu-test-runner
        --gpu-count 1 --cost-gb 3 --timeout 420 --state-dir "${CMAKE_BINARY_DIR}/gpu-test-state"
        -- python3 "${_SHELF_TESTS_ROOT}/server/test_${model}_exl3_synthetic.py")
    set_tests_properties(test_${model}_exl3_synthetic PROPERTIES LABELS "gpu1;required"
        ENVIRONMENT "SHELF_BUILD_DIR=${CMAKE_BINARY_DIR}" TIMEOUT 1200 SKIP_RETURN_CODE 77)
endforeach()
shelf_add_test(NAME test_safetensors_population SOURCE unit/test_safetensors_population.cpp LABELS "cpu;required" LIBRARIES shelf_io)
shelf_add_test(NAME test_expert_slice_fixture SOURCE unit/test_expert_slice_fixture.cpp LABELS "cpu;required" TIMEOUT 120 LIBRARIES shelf_weights shelf_io)
shelf_add_test(NAME test_expert_slice_load SOURCE unit/test_expert_slice_load.hip LABELS "gpu1;required" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_weights shelf_kernels_correctness shelf_qwen35_kernels_optimized)
shelf_add_test(NAME test_safetensors_partial_read SOURCE unit/test_safetensors_partial_read.cpp LABELS "cpu;required" TIMEOUT 60 LIBRARIES shelf_io shelf_weights)
shelf_add_test(NAME test_quant_format_layout SOURCE unit/test_quant_format_layout.cpp LABELS "cpu;required" LIBRARIES shelf_quant_format)
shelf_add_test(NAME test_quant_spec SOURCE unit/test_quant_spec.cpp LABELS "cpu;required" LIBRARIES shelf_quant_format)
shelf_add_test(NAME test_manifest_v4 SOURCE unit/test_manifest_v4.cpp LABELS "cpu;required" LIBRARIES shelf_quant_format)
shelf_add_test(NAME test_int8_compute_contract SOURCE unit/test_int8_compute_contract.cpp LABELS "cpu;required" LIBRARIES shelf_quant_reference)
shelf_add_test(NAME test_physical_alignment_contract SOURCE unit/test_physical_alignment_contract.cpp LABELS "cpu;required" TIMEOUT 60 LIBRARIES shelf_core shelf_inference_state)
shelf_add_test(NAME test_ocp_e4m3_codec SOURCE unit/test_ocp_e4m3_codec.cpp LABELS "cpu;required" LIBRARIES shelf_quant_reference)
shelf_add_test(NAME test_activation_quantize_sensitivity SOURCE unit/test_activation_quantize_sensitivity.cpp LABELS "cpu;required" TIMEOUT 60 LIBRARIES shelf_quant_reference)
shelf_add_test(NAME test_fp8_payload SOURCE unit/test_fp8_payload.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_quant_reference shelf_quant_format)
shelf_add_test(NAME test_mxfp4_codec SOURCE unit/test_mxfp4_codec.cpp LABELS "cpu;required" TIMEOUT 120 LIBRARIES shelf_quant_reference)
shelf_add_test(NAME test_mxfp8_cpu SOURCE unit/test_mxfp8_cpu.cpp LABELS "cpu;required" TIMEOUT 120 LIBRARIES shelf_quant_reference)
shelf_add_test(NAME test_exl3_mul24_codec_decode SOURCE unit/test_exl3_mul24_codec_decode.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_quant_reference)
shelf_add_test(NAME test_exl3_contracts SOURCE unit/test_exl3_contracts.cpp LABELS "gpu1;required" TIMEOUT 60 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_pcie_budget SOURCE unit/test_pcie_budget.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_core)
shelf_add_test(NAME test_serve_host_memory SOURCE unit/test_serve_host_memory.cpp LABELS "cpu;required")
target_include_directories(test_serve_host_memory PRIVATE "${CMAKE_SOURCE_DIR}/src/apps/compute")
shelf_add_test(NAME test_exl3_mul24_workspace SOURCE unit/test_exl3_mul24_workspace.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_exl3_variant SOURCE unit/test_exl3_variant.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_exl3_dispatch_decision SOURCE unit/test_exl3_dispatch_decision.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_inference_execution shelf_kernels_optimized shelf_gpu)
add_test(NAME test_exl3_dispatch_wide_rb32 COMMAND test_exl3_dispatch_decision rb32_5_6bpw)
add_test(NAME test_exl3_dispatch_narrow_rb32 COMMAND test_exl3_dispatch_decision rb32_4bpw)
set_tests_properties(test_exl3_dispatch_wide_rb32 PROPERTIES LABELS "cpu;required" TIMEOUT 30)
set_tests_properties(test_exl3_dispatch_narrow_rb32 PROPERTIES LABELS "cpu;required" TIMEOUT 30)
shelf_add_test(NAME test_exl3_track1_paths SOURCE kernels/linear/test_exl3_track1_paths.hip LABELS "gpu1;required" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_kernels_optimized shelf_quant_reference shelf_gpu)
shelf_add_test(NAME test_exl3_mul24_linear SOURCE kernels/linear/test_exl3_mul24_linear.hip LABELS "gpu1;required" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_inference_execution shelf_kernels_optimized shelf_quant_reference shelf_weights shelf_gpu)
target_sources(test_exl3_mul24_linear PRIVATE
    kernels/linear/exl3_mul24/linear.hip
    kernels/linear/exl3_mul24/rows.hip
    kernels/linear/exl3_mul24/prefill.hip
)
shelf_add_test(NAME test_cpu_moe SOURCE unit/test_cpu_moe.cpp LABELS "cpu;required" LIBRARIES shelf_inference_execution shelf_quant_reference shelf_gpu shelf_hy4_flash)
add_test(NAME test_cpu_moe_gpu COMMAND shelf-gpu-test-runner --gpu-count 1 --cost-gb 1 --timeout 120 --state-dir "${CMAKE_BINARY_DIR}/gpu-test-state" -- $<TARGET_FILE:test_cpu_moe> --gpu)
set_tests_properties(test_cpu_moe_gpu PROPERTIES LABELS "gpu1;required" TIMEOUT 1080)
shelf_add_test(NAME test_exl3_half_mixed_parity SOURCE kernels/linear/test_exl3_half_mixed_parity.hip LABELS "gpu1;required" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_kernels_fused shelf_kernels_optimized shelf_quant_reference shelf_gpu)
shelf_add_test(NAME test_exl3_mul24_grouped SOURCE kernels/linear/test_exl3_mul24_grouped.hip LABELS "gpu1;required" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_kernels_optimized shelf_quant_reference shelf_gpu)
shelf_add_test(NAME test_exl3_mul24_tp SOURCE kernels/linear/test_exl3_mul24_tp.hip LABELS "gpu1;required" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_inference_execution shelf_kernels_optimized shelf_quant_reference shelf_weights shelf_gpu)
find_library(SHELF_TEST_HIPBLASLT_LIBRARY NAMES hipblaslt PATHS "${SHELF_ROCM_ROOT}/lib" NO_DEFAULT_PATH)
if(SHELF_TEST_HIPBLASLT_LIBRARY)
    target_link_libraries(test_exl3_mul24_linear PRIVATE "${SHELF_TEST_HIPBLASLT_LIBRARY}")
    target_link_libraries(test_exl3_mul24_tp PRIVATE "${SHELF_TEST_HIPBLASLT_LIBRARY}")
endif()
shelf_add_test(NAME test_mxfp4_canonical_payload SOURCE unit/test_mxfp4_canonical_payload.cpp LABELS "cpu;required" TIMEOUT 60 LIBRARIES shelf_quant_reference shelf_quant_bundle shelf_weights)
shelf_add_test(NAME test_mxfp4_linear SOURCE unit/test_mxfp4_linear.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_kernels_correctness shelf_kernels_optimized shelf_quant_reference shelf_runtime shelf_gpu)
shelf_add_test(NAME test_fp8_wmma_subnormal SOURCE unit/test_fp8_wmma_subnormal.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_gpu)
shelf_add_test(NAME test_fp8_ptpc SOURCE unit/test_fp8_ptpc.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_optimized shelf_runtime shelf_quant_reference shelf_gpu)
shelf_add_test(NAME test_activation_rowref_fold SOURCE unit/test_activation_rowref_fold.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_optimized shelf_quant_reference shelf_gpu)
shelf_add_test(NAME test_hf_manifest SOURCE unit/test_hf_manifest.cpp LABELS "cpu;required" TIMEOUT 60 LIBRARIES shelf_weights shelf_quant_bundle shelf_io)
shelf_add_test(NAME test_tensor_partition SOURCE unit/test_tensor_partition.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_weights)
shelf_add_test(NAME test_canonical_partition SOURCE unit/test_canonical_partition.cpp LABELS "cpu;required" TIMEOUT 60 LIBRARIES shelf_weights shelf_quant_reference)
shelf_add_test(NAME test_fp8_frag_layout SOURCE unit/test_fp8_frag_layout.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_quant_format)
shelf_add_test(NAME test_qwen35_tensor_parallel_plan SOURCE unit/test_qwen35_tensor_parallel_plan.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35)
shelf_add_test(NAME test_qwen35_tp_context SOURCE unit/test_qwen35_tp_context.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35)
shelf_add_test(NAME test_qwen35_pipeline_stage SOURCE unit/test_qwen35_pipeline_stage.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35)
shelf_add_test(NAME test_tp_reduction SOURCE unit/test_tp_reduction.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_runtime)
target_include_directories(test_tp_reduction PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_tp_argmax SOURCE unit/test_tp_argmax.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_runtime)
shelf_add_test(NAME test_tp_peer_links SOURCE unit/test_tp_peer_links.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35_runtime)
shelf_add_test(NAME test_tp_argmax_kernels SOURCE unit/test_tp_argmax.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_runtime)
shelf_add_test(NAME test_tp_barrier_group SOURCE unit/test_tp_barrier_group.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_runtime)
target_include_directories(test_tp_barrier_group PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_entry_point_parity SOURCE unit/test_entry_point_parity.hip LABELS "gpu1;required" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_models shelf_qwen35 shelf_qwen35_runtime shelf_qwen_hybrid shelf_runtime shelf_inference_state shelf_inference_execution shelf_kernels_optimized shelf_weights shelf_io shelf_quant_bundle shelf_gpu)
target_include_directories(test_entry_point_parity PRIVATE "${CMAKE_SOURCE_DIR}/tests")

shelf_add_test(NAME test_qwen4moe_fp8_grouped SOURCE unit/test_qwen4moe_fp8_grouped.cpp LABELS "gpu1;required" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_optimized shelf_runtime shelf_quant_format shelf_quant_reference shelf_gpu)
target_include_directories(test_qwen4moe_fp8_grouped SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/vendor")
shelf_add_test(NAME test_qwen35_tp_weight_load SOURCE unit/test_qwen35_tp_weight_load.cpp LABELS "gpu1;required" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_qwen35)

shelf_add_test(NAME test_gpu_debug_ring SOURCE unit/test_gpu_debug_ring.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_gpu)
shelf_add_test(NAME test_staged_upload SOURCE unit/test_staged_upload.cpp LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_gpu)
target_link_options(test_staged_upload PRIVATE "LINKER:--wrap=hipHostMalloc" "LINKER:--wrap=hipHostFree"
    "LINKER:--wrap=hipEventRecord" "LINKER:--wrap=hipEventSynchronize"
    "LINKER:--wrap=hipStreamSynchronize" "LINKER:--wrap=hipDeviceSynchronize")
shelf_add_test(NAME test_weight_load SOURCE unit/test_weight_load.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_models shelf_weights shelf_qwen35)
target_sources(test_weight_load PRIVATE
    unit/weight_load/fixtures.hip
    unit/weight_load/bf16.hip
    unit/weight_load/quantized_reader.hip
    unit/weight_load/hf_fpx.hip
    unit/weight_load/hf_exl3.hip
    unit/weight_load/int8_w32.hip
)
shelf_add_test(NAME test_weight_store SOURCE unit/test_weight_store.cpp LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_weights shelf_io)
shelf_add_test(NAME test_quant_codecs SOURCE unit/test_quant_codecs.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_weights)
shelf_add_test(NAME test_state_pool SOURCE unit/test_state_pool.cpp LABELS "gpu1;required" LIBRARIES shelf_inference_state GPU_COUNT 1 GPU_COST_GB 1 TIMEOUT 30)
shelf_add_test(NAME test_qwen35_mtp_weight_load SOURCE unit/test_qwen35_mtp_weight_load.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_weights shelf_qwen35)
shelf_add_test(NAME test_dflash2_config SOURCE unit/test_dflash2_config.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35)
shelf_add_test(NAME test_dflash2_adaptive SOURCE unit/test_dflash2_adaptive.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35_runtime)
set_tests_properties(test_dflash2_adaptive PROPERTIES ENVIRONMENT "SHELF_DFLASH2_POLICY_MAX_SESSIONS=12")
add_test(NAME test_dflash2_adaptive_cap_override COMMAND test_dflash2_adaptive --check-cap-override)
set_tests_properties(test_dflash2_adaptive_cap_override PROPERTIES LABELS "cpu;required" TIMEOUT 30 ENVIRONMENT "SHELF_DFLASH2_POLICY_MAX_SESSIONS=4")
shelf_add_test(NAME test_dflash2_tree SOURCE unit/test_dflash2_tree.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_core)
shelf_add_test(NAME test_online_ngram SOURCE unit/test_online_ngram.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_runtime)
shelf_add_test(NAME test_spec_sampling_coupling_cpu SOURCE unit/test_spec_sampling_coupling_cpu.cpp LABELS "cpu;required" TIMEOUT 60 LIBRARIES shelf_spec_coupling shelf_runtime)
shelf_add_test(NAME test_spec_drafter SOURCE unit/test_spec_drafter.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_mtp shelf_runtime shelf_inference_state)
shelf_add_test(NAME test_spec_coordinator SOURCE unit/test_spec_coordinator.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_mtp shelf_runtime shelf_inference_state)
shelf_add_test(NAME test_speculative_budget SOURCE unit/test_speculative_budget.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_spec_budget)
shelf_add_test(NAME test_kv_pages SOURCE unit/test_kv_pages.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_core)
shelf_add_test(NAME test_kv_l2_far_lru_cpu SOURCE unit/test_kv_l2_far_lru_cpu.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35_runtime shelf_models)
target_sources(test_kv_l2_far_lru_cpu PRIVATE "${CMAKE_SOURCE_DIR}/src/apps/compute/compute_cli.cpp")
target_include_directories(test_kv_l2_far_lru_cpu PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_include_directories(test_kv_l2_far_lru_cpu SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/vendor")
shelf_add_test(NAME test_kv_l2_far_lru_gpu SOURCE unit/test_kv_l2_far_lru_gpu.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_inference_state shelf_kernels_fused shelf_gpu shelf_core)
shelf_add_test(NAME test_a302_tp_l2_prefix_cpu SOURCE unit/test_a302_tp_l2_prefix_cpu.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_runtime shelf_inference_state shelf_inference_prefix shelf_spec_budget shelf_models)
target_sources(test_a302_tp_l2_prefix_cpu PRIVATE "${CMAKE_SOURCE_DIR}/src/apps/bench/kv_tier_common.cpp" "${CMAKE_SOURCE_DIR}/src/apps/bench/suite_spec.cpp")
target_include_directories(test_a302_tp_l2_prefix_cpu PRIVATE "${CMAKE_SOURCE_DIR}/src/apps/bench")
target_include_directories(test_a302_tp_l2_prefix_cpu SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/vendor")
shelf_add_test(NAME test_a302_tiered_prefix_gpu SOURCE unit/test_a302_tiered_prefix_gpu.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_qwen35_runtime shelf_inference_state shelf_inference_prefix shelf_kernels_fused shelf_gpu shelf_core)
add_test(NAME test_gdn_tree_chunk_reference COMMAND python3 "${CMAKE_SOURCE_DIR}/tests/unit/test_gdn_tree_chunk_reference.py")
set_tests_properties(test_gdn_tree_chunk_reference PROPERTIES LABELS "cpu;required" TIMEOUT 30)
shelf_add_test(NAME test_thinking_budget SOURCE unit/test_thinking_budget.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35_runtime)
shelf_add_test(NAME test_dflash2_footprint SOURCE unit/test_dflash2_footprint.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35_runtime)
shelf_add_test(NAME test_mtp_reserve SOURCE unit/test_mtp_reserve.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_models shelf_qwen35_runtime)
foreach(mode IN ITEMS fixed ar-only thresholds)
    add_test(NAME test_mtp_adaptive_${mode} COMMAND test_mtp_reserve --${mode})
    set_tests_properties(test_mtp_adaptive_${mode} PROPERTIES LABELS "cpu;required" TIMEOUT 30)
endforeach()
set_tests_properties(test_mtp_adaptive_fixed PROPERTIES ENVIRONMENT
    "SHELF_MTP_ADAPTIVE_K=0;SHELF_MTP_ADAPTIVE_K1_MIN=2;SHELF_MTP_ADAPTIVE_AR_MIN=4")
set_tests_properties(test_mtp_adaptive_ar-only PROPERTIES ENVIRONMENT
    "SHELF_MTP_ADAPTIVE_K=1;SHELF_MTP_ADAPTIVE_K1_MIN=;SHELF_MTP_ADAPTIVE_AR_MIN=8")
set_tests_properties(test_mtp_adaptive_thresholds PROPERTIES ENVIRONMENT
    "SHELF_MTP_ADAPTIVE_K=1;SHELF_MTP_ADAPTIVE_K1_MIN=5;SHELF_MTP_ADAPTIVE_AR_MIN=8")
shelf_add_test(NAME test_mtp_prefill_batch SOURCE unit/test_mtp_prefill_batch.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35_runtime)
shelf_add_test(NAME test_mtp_prefill_1tok SOURCE unit/test_mtp_prefill_1tok.hip LABELS "gpu1;required" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_qwen35_runtime shelf_qwen35)
shelf_add_test(NAME test_mtp_batch_ops SOURCE unit/test_mtp_batch_ops.hip LABELS "gpu1;required" TIMEOUT 60 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_fused shelf_inference_state)
shelf_add_test(NAME test_dflash2_exl3_head SOURCE unit/test_dflash2_exl3_head.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_qwen35_runtime shelf_quant_reference)
shelf_add_test(NAME test_head_screen SOURCE unit/test_head_screen.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_inference_execution shelf_kernels_optimized shelf_kernels_fused shelf_quant_reference shelf_core)
shelf_add_test(NAME test_dflash2_executor_alloc SOURCE unit/test_dflash2_executor_alloc.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_qwen35_runtime)
shelf_add_test(NAME test_executor_footprint SOURCE unit/test_executor_footprint.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35_runtime)
shelf_add_test(NAME test_family_definition_contract SOURCE unit/test_family_definition_contract.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_models shelf_qwen35_runtime shelf_runtime shelf_weights shelf_gpu)
shelf_add_test(NAME test_qwen4_definition_contract SOURCE unit/test_qwen4_definition_contract.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen4 shelf_qwen35_runtime shelf_qwen_hybrid shelf_runtime shelf_inference_state shelf_inference_execution shelf_kernels_optimized shelf_weights shelf_io shelf_quant_bundle shelf_gpu)
shelf_add_test(NAME test_quality_metrics SOURCE unit/test_quality_metrics.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_core)
target_include_directories(test_quality_metrics PRIVATE "${CMAKE_SOURCE_DIR}/src/apps/bench")
shelf_add_test(NAME test_bench_executor_config SOURCE unit/test_bench_executor_config.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen4 shelf_qwen35_runtime)
target_include_directories(test_bench_executor_config PRIVATE "${CMAKE_SOURCE_DIR}/src/apps/bench")
shelf_add_test(NAME test_bench_suite SOURCE unit/test_bench_suite.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35_runtime)
target_sources(test_bench_suite PRIVATE "${CMAKE_SOURCE_DIR}/src/apps/bench/suite_spec.cpp")
target_include_directories(test_bench_suite PRIVATE "${CMAKE_SOURCE_DIR}/src/apps/bench")
target_include_directories(test_bench_suite SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/vendor")
shelf_add_test(NAME test_bench_kv_tier_multi_turn SOURCE unit/test_bench_kv_tier_multi_turn.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_inference_prefix)
target_sources(test_bench_kv_tier_multi_turn PRIVATE "${CMAKE_SOURCE_DIR}/src/apps/bench/kv_tier_common.cpp")
target_include_directories(test_bench_kv_tier_multi_turn PRIVATE "${CMAKE_SOURCE_DIR}/src/apps/bench")
target_include_directories(test_bench_kv_tier_multi_turn SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/vendor")
shelf_add_test(NAME test_qwen35_config_tie SOURCE unit/test_qwen35_config_tie.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35)
shelf_add_test(NAME test_moe_config SOURCE unit/test_moe_config.cpp LABELS "cpu;required" TIMEOUT 60 LIBRARIES shelf_qwen35)
shelf_add_test(NAME test_plamo3_lowering SOURCE unit/test_plamo3_lowering.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_models)
shelf_add_test(NAME test_hunyuan_dense_config SOURCE unit/test_hunyuan_dense_config.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_models shelf_qwen35_runtime)
shelf_add_test(NAME test_hunyuan_dense_lowering SOURCE unit/test_hunyuan_dense_lowering.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_models)
shelf_add_test(NAME test_hunyuan_dense_megakernel SOURCE unit/test_hunyuan_dense_megakernel.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_fused shelf_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_plamo_exl3_projection SOURCE kernels/linear/test_plamo_exl3_projection.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_fixedcost_hipfire_producer SOURCE kernels/linear/test_fixedcost_hipfire_producer.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_plamo_exl3_prefill SOURCE kernels/linear/test_plamo_exl3_prefill.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_inference_execution shelf_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_plamo3_megakernel SOURCE unit/test_plamo3_megakernel.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_models shelf_inference_execution shelf_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_qwen4_35b_megakernel SOURCE unit/test_qwen4_35b_megakernel.hip LABELS "gpu1;required" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 12 LIBRARIES shelf_qwen4 shelf_qwen35 shelf_inference_execution shelf_kernels_fused shelf_kernels_optimized shelf_gpu)
target_sources(test_qwen4_35b_megakernel PRIVATE
    unit/qwen4_megakernel/weights.hip
    unit/qwen4_megakernel/decode.hip
    unit/qwen4_megakernel/eligibility.hip
    unit/qwen4_megakernel/fallbacks.hip
    unit/qwen4_megakernel/qsa.hip
    unit/qwen4_megakernel/hybrid_weights.hip
    unit/qwen4_megakernel/verify.hip
    unit/qwen4_megakernel/batch.hip
    unit/qwen4_megakernel/tp.hip
    unit/qwen4_megakernel/batch_qsa.hip
)
if(SHELF_HIP_GRAPH)
    target_compile_definitions(test_qwen4_35b_megakernel PRIVATE SHELF_HIP_GRAPH)
endif()
shelf_add_test(NAME test_qwen4_flashnext_megakernel SOURCE unit/test_qwen4_flashnext_megakernel.hip LABELS "gpu1;required" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 12 LIBRARIES shelf_qwen4 shelf_qwen35 shelf_inference_execution shelf_kernels_fused shelf_kernels_optimized shelf_gpu)
if(SHELF_HIP_GRAPH)
    target_compile_definitions(test_qwen4_flashnext_megakernel PRIVATE SHELF_HIP_GRAPH)
endif()
shelf_add_test(NAME test_qwen4_verify_routes SOURCE unit/test_qwen4_verify_routes.hip LABELS "gpu1;required" TIMEOUT 60 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_fused shelf_gpu)
target_include_directories(test_qwen4_verify_routes PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_exl3_rate12_fast6 SOURCE unit/test_exl3_rate12_fast6.hip LABELS "gpu1;required" TIMEOUT 60 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_fused shelf_gpu)
target_include_directories(test_exl3_rate12_fast6 PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_plamo3_policy SOURCE unit/test_plamo3_policy.cpp LABELS "cpu;required" LIBRARIES shelf_models)
shelf_add_test(NAME test_model_identity SOURCE unit/test_model_identity.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35)
shelf_add_test(NAME test_moe_weight_plan SOURCE unit/test_moe_weight_plan.cpp LABELS "cpu;required" TIMEOUT 60 LIBRARIES shelf_qwen35)
shelf_add_test(NAME test_qwen35moe_tensor_parallel_plan SOURCE unit/test_qwen35moe_tensor_parallel_plan.cpp LABELS "cpu;required" TIMEOUT 60 LIBRARIES shelf_qwen35)
shelf_add_test(NAME test_moe_expert_slice_fixture SOURCE unit/test_moe_expert_slice_fixture.cpp LABELS "cpu;required" TIMEOUT 120 LIBRARIES shelf_qwen35)
shelf_add_test(NAME test_weight_slot_validation SOURCE unit/test_weight_slot_validation.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_inference_execution shelf_qwen35 shelf_qwen_hybrid shelf_core)
shelf_add_test(NAME test_decode_perf_stats SOURCE unit/test_decode_perf_stats.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_inference_execution shelf_runtime)
shelf_add_test(NAME test_looped_qwen_contract SOURCE unit/test_looped_qwen_contract.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35)
shelf_add_test(NAME test_looped_qwen_kernels SOURCE unit/test_looped_qwen_kernels.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_fused shelf_runtime shelf_gpu)
shelf_add_test(NAME test_looped_qwen4exp_contract SOURCE unit/test_looped_qwen4exp_contract.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen4 shelf_runtime)
shelf_add_test(NAME test_looped_qwen4exp_kernels SOURCE unit/test_looped_qwen4exp_kernels.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_qwen4 shelf_kernels_fused shelf_runtime shelf_gpu shelf_io)
shelf_add_test(NAME test_moe_expert_load SOURCE unit/test_moe_expert_load.hip LABELS "gpu1;required" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_qwen35 shelf_gpu)
shelf_add_test(NAME test_moe_router SOURCE unit/test_moe_router.hip LABELS "gpu1;required" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_moe_grouped_linear SOURCE unit/test_moe_grouped_linear.hip LABELS "gpu1;required" TIMEOUT 600 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_kernels_optimized shelf_qwen35 shelf_quant_bundle shelf_gpu)
shelf_add_test(NAME test_moe_combine SOURCE unit/test_moe_combine.hip LABELS "gpu1;required" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_moe_down_combine_fused SOURCE unit/test_moe_down_combine_fused.hip LABELS "gpu1;required" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_kernels_optimized shelf_kernels_fused shelf_gpu)
shelf_add_test(NAME test_moe_persistent_m1 SOURCE unit/test_moe_persistent_m1.hip LABELS "gpu1;required" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_kernels_optimized shelf_kernels_fused shelf_runtime shelf_gpu)
target_link_options(test_moe_persistent_m1 PRIVATE "LINKER:--wrap=hipLaunchCooperativeKernel")
shelf_add_test(NAME test_qwen35moe_decode_fusion SOURCE unit/test_qwen35moe_decode_fusion.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_optimized shelf_kernels_fused shelf_gpu)
shelf_add_test(NAME test_tp_combine_fused SOURCE unit/test_tp_combine_fused.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_optimized shelf_kernels_fused shelf_gpu)
shelf_add_test(NAME test_tp_twoshot_ti8 SOURCE unit/test_tp_twoshot_ti8.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_optimized shelf_kernels_fused shelf_gpu)
shelf_add_test(NAME test_qwen35moe_model_load SOURCE unit/test_qwen35moe_model_load.hip LABELS "gpu1;required" TIMEOUT 600 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_models shelf_qwen35 shelf_quant_bundle shelf_gpu)
shelf_add_test(NAME test_qwen35moe_lowering SOURCE unit/test_qwen35moe_lowering.hip LABELS "gpu1;required" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_qwen35 shelf_qwen35_runtime shelf_qwen_hybrid shelf_runtime shelf_weights shelf_io shelf_quant_bundle shelf_gpu)
shelf_add_test(NAME test_qwen35moe_executor SOURCE unit/test_qwen35moe_executor.hip LABELS "gpu1;required" TIMEOUT 600 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_models shelf_qwen35 shelf_qwen35_runtime shelf_qwen_hybrid shelf_runtime shelf_inference_state shelf_inference_execution shelf_inference_scheduling shelf_kernels_correctness shelf_kernels_optimized shelf_qwen35_kernels_optimized shelf_weights shelf_io shelf_quant_bundle shelf_gpu)
target_compile_definitions(test_qwen35moe_executor PRIVATE SHELF_TEST_HIP_GRAPH=$<BOOL:${SHELF_HIP_GRAPH}>)
shelf_add_test(NAME test_qwen35moe_exl3 SOURCE unit/test_qwen35moe_exl3.hip LABELS "gpu1;required" TIMEOUT 600 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_models shelf_qwen35 shelf_qwen35_runtime shelf_qwen_hybrid shelf_runtime shelf_inference_state shelf_inference_execution shelf_inference_scheduling shelf_kernels_optimized shelf_qwen35_kernels_optimized shelf_weights shelf_io shelf_quant_bundle shelf_gpu)
shelf_add_test(NAME test_qwen35moe_rows_parity SOURCE unit/test_qwen35moe_rows_parity.hip LABELS "gpu1;required" TIMEOUT 600 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_models shelf_qwen35 shelf_qwen35_runtime shelf_qwen_hybrid shelf_runtime shelf_inference_state shelf_inference_execution shelf_inference_scheduling shelf_kernels_correctness shelf_kernels_optimized shelf_qwen35_kernels_optimized shelf_weights shelf_io shelf_quant_bundle shelf_gpu)
shelf_add_test(NAME test_qwen35moe_spec_verify_rollback SOURCE unit/test_qwen35moe_spec_verify_rollback.hip LABELS "gpu1;required" TIMEOUT 600 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_models shelf_qwen35 shelf_qwen35_runtime shelf_qwen_hybrid shelf_runtime shelf_inference_state shelf_inference_execution shelf_inference_scheduling shelf_kernels_correctness shelf_kernels_optimized shelf_qwen35_kernels_optimized shelf_weights shelf_io shelf_quant_bundle shelf_gpu)
shelf_add_test(NAME test_pillar_b_workspace_lifetime_cpu SOURCE unit/test_pillar_b_workspace_lifetime_cpu.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_runtime)
shelf_add_test(NAME test_pillar_b_p2p_protocol_cpu SOURCE unit/test_pillar_b_p2p_protocol_cpu.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_runtime)
shelf_add_test(NAME test_pillar_a_state_rollback_gpu SOURCE unit/test_pillar_a_state_rollback_gpu.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_models shelf_qwen35 shelf_qwen35_runtime shelf_qwen_hybrid shelf_runtime shelf_inference_state shelf_inference_execution shelf_inference_scheduling shelf_kernels_correctness shelf_kernels_fused shelf_kernels_optimized shelf_qwen35_kernels_optimized shelf_weights shelf_io shelf_quant_bundle shelf_gpu)
if(SHELF_HIP_GRAPH)
    target_compile_definitions(test_pillar_a_state_rollback_gpu PRIVATE SHELF_HIP_GRAPH)
endif()
add_executable(test_pillar_b_poison_p2p_gpu "${_SHELF_TESTS_ROOT}/unit/test_pillar_b_poison_p2p_gpu.hip")
add_dependencies(shelf-required-tests test_pillar_b_poison_p2p_gpu)
shelf_set_rocm_rpath(test_pillar_b_poison_p2p_gpu)
shelf_set_hip_archs(test_pillar_b_poison_p2p_gpu)
target_compile_features(test_pillar_b_poison_p2p_gpu PRIVATE cxx_std_20)
target_include_directories(test_pillar_b_poison_p2p_gpu PRIVATE "${_SHELF_TESTS_ROOT}" "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(test_pillar_b_poison_p2p_gpu PRIVATE shelf_models shelf_qwen35 shelf_qwen35_runtime shelf_qwen_hybrid shelf_runtime shelf_inference_state shelf_inference_execution shelf_inference_scheduling shelf_kernels_correctness shelf_kernels_fused shelf_kernels_optimized shelf_qwen35_kernels_optimized shelf_weights shelf_io shelf_quant_bundle shelf_gpu)
add_dependencies(test_pillar_b_poison_p2p_gpu shelf-gpu-test-runner)
add_test(NAME test_pillar_b_workspace_poison_gpu COMMAND shelf-gpu-test-runner
    --gpu-count 1 --cost-gb 2 --timeout 120
    --state-dir "${CMAKE_BINARY_DIR}/gpu-test-state"
    -- $<TARGET_FILE:test_pillar_b_poison_p2p_gpu> --poison-only)
set_tests_properties(test_pillar_b_workspace_poison_gpu PROPERTIES
    LABELS "gpu1;required" TIMEOUT 1080 SKIP_RETURN_CODE 77)
shelf_add_test(NAME test_moe_layer_e2e SOURCE unit/test_moe_layer_e2e.hip LABELS "gpu1;required" TIMEOUT 900 GPU_COUNT 1 GPU_COST_GB 2 DEFS SHELF_MOE_FIXTURE_DIR="${CMAKE_SOURCE_DIR}/tests/fixtures/qwen35moe" LIBRARIES shelf_kernels_optimized shelf_qwen35 shelf_quant_bundle shelf_io shelf_gpu)
shelf_add_test(NAME test_dflash2_weight_contract SOURCE unit/test_dflash2_weight_contract.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_weights shelf_qwen35)
shelf_add_test(NAME test_dflash2_feature_concat SOURCE unit/test_dflash2_feature_concat.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_qwen35_kernels_optimized)
shelf_add_test(NAME test_dflash2_grouped_dynamic_conv SOURCE unit/test_dflash2_grouped_dynamic_conv.hip LABELS "gpu1;required" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_qwen35_kernels_optimized)
shelf_add_test(NAME test_dflash2_bf16_geometry SOURCE unit/test_dflash2_bf16_geometry.hip LABELS "gpu1;required" TIMEOUT 600 GPU_COUNT 1 GPU_COST_GB 3 LIBRARIES shelf_qwen35_runtime)
target_include_directories(test_dflash2_bf16_geometry PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_dflash2_rope SOURCE unit/test_dflash2_rope.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_qwen35_kernels_optimized)
shelf_add_test(NAME test_dflash2_attention SOURCE unit/test_dflash2_attention.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_qwen35_kernels_optimized)
shelf_add_test(NAME test_dflash2_topk SOURCE unit/test_dflash2_topk.hip LABELS "gpu1;required" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_qwen35_kernels_optimized)
shelf_add_test(NAME test_dflash2_proposal_shard SOURCE unit/test_dflash2_proposal_shard.hip LABELS "gpu1;required" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_dflash2 shelf_kernels_optimized shelf_quant_reference)
shelf_add_test(NAME test_gdn_checkpoint SOURCE unit/test_gdn_checkpoint.hip LABELS "gpu1;required" TIMEOUT 60 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_runtime)
shelf_add_test(NAME test_gdn_spec_history SOURCE unit/test_gdn_spec_history.hip LABELS "gpu1;required" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_qwen35_kernels_optimized shelf_qwen35_runtime)
shelf_add_test(NAME test_prefix_cache SOURCE unit/test_prefix_cache.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_qwen35_runtime)
target_sources(test_prefix_cache PRIVATE
    unit/prefix_cache/fixture.hip
    unit/prefix_cache/qsa_ple.hip
    unit/prefix_cache/lookup.hip
    unit/prefix_cache/roundtrip.hip
    unit/prefix_cache/capture.hip
    unit/prefix_cache/retention.hip
    unit/prefix_cache/tier_formats.hip
    unit/prefix_cache/ring.hip
)
shelf_add_test(NAME test_prefix_cache_batcher SOURCE unit/test_prefix_cache_batcher.hip LABELS "gpu1;required" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_qwen35_runtime shelf_qwen35)
shelf_add_test(NAME test_kv_tier_adapter SOURCE unit/test_kv_tier_adapter.cpp LABELS "cpu;required" TIMEOUT 60 LIBRARIES shelf_runtime shelf_inference_state shelf_inference_prefix shelf_gpu)
shelf_add_test(NAME test_state_pool_lifecycle SOURCE unit/test_state_pool_lifecycle.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_models shelf_qwen35_runtime shelf_inference_prefix shelf_inference_state shelf_gpu)
shelf_add_test(NAME test_cold_page_codec SOURCE unit/test_cold_page_codec.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_inference_state shelf_gpu)
shelf_add_test(NAME test_executor_move_assignment SOURCE unit/test_executor_move_assignment.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_qwen35_runtime shelf_gpu)
shelf_add_test(NAME test_batch_graph_external_input SOURCE unit/test_batch_graph_external_input.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_qwen35_runtime shelf_inference_state shelf_inference_execution shelf_qwen_hybrid shelf_gpu)
if(SHELF_HIP_GRAPH)
    target_compile_definitions(test_batch_graph_external_input PRIVATE SHELF_HIP_GRAPH)
endif()
shelf_add_test(NAME test_dflash2_candidate_selector SOURCE unit/test_dflash2_candidate_selector.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_qwen35_kernels_optimized)
shelf_add_test(NAME test_dflash2_kv_ring SOURCE unit/test_dflash2_kv_ring.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_qwen35_kernels_optimized)
shelf_add_test(NAME test_dflash2_attention_ring SOURCE unit/test_dflash2_attention_ring.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_qwen35_kernels_optimized)
shelf_add_test(NAME test_dflash2_radix_topn SOURCE unit/test_dflash2_radix_topn.hip LABELS "gpu1;required" TIMEOUT 900 GPU_COUNT 1 GPU_COST_GB 3 LIBRARIES shelf_qwen35_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_qwen35_mtp_lowering SOURCE unit/test_qwen35_mtp_lowering.hip LABELS "gpu1;required" TIMEOUT 60 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_qwen35 shelf_qwen35_runtime)
shelf_add_test(NAME test_qwen35_lowering_contract SOURCE unit/test_qwen35_lowering_contract.hip LABELS "gpu1;required" TIMEOUT 60 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_qwen35)
shelf_add_test(NAME test_qwen35_pipeline_lowering SOURCE unit/test_qwen35_pipeline_lowering.hip LABELS "gpu1;required" TIMEOUT 60 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_qwen35)
shelf_add_test(NAME test_qwen35_spec_verify SOURCE unit/test_qwen35_spec_verify.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35_runtime)

# 合成 Qwen3.5 checkpoint（output_gate_type 非宣言）の層 0 = GDN を f64 参照で固定する。
add_test(NAME test_qwen35_gdn_gate_reference
         COMMAND $<TARGET_FILE:shelf-gpu-test-runner>
             --gpu-count 1 --cost-gb 2 --timeout 300
             --state-dir "${CMAKE_BINARY_DIR}/gpu-test-state"
             -- ${CMAKE_COMMAND} -E env
                "SHELF_BUILD_DIR=${CMAKE_BINARY_DIR}"
                python3 "${CMAKE_SOURCE_DIR}/tests/correctness/test_qwen35_gdn_gate_reference.py")
set_tests_properties(test_qwen35_gdn_gate_reference PROPERTIES
                     LABELS "gpu1;required"
                     TIMEOUT 420)
shelf_add_test(NAME test_tensor SOURCE unit/test_tensor.hip LABELS "gpu1;required" TIMEOUT 60 GPU_COUNT 1 LIBRARIES shelf_gpu)
shelf_add_test(NAME test_correctness_primitives SOURCE kernels/common/test_correctness_primitives.hip LABELS "gpu1;required" TIMEOUT 30 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_correctness)
shelf_add_test(NAME test_architecture_boundaries SOURCE unit/test_architecture_boundaries.cpp LABELS "cpu;required" TIMEOUT 60 LIBRARIES shelf_core DEFS SHELF_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")
target_sources(test_architecture_boundaries PRIVATE
    unit/architecture/source_scan.cpp
    unit/architecture/target_graph.cpp
)
shelf_add_test(NAME test_mistral5_cpu SOURCE unit/test_mistral5_cpu.cpp LABELS "cpu;required" TIMEOUT 120 LIBRARIES shelf_models shelf_mistral5_model shelf_io shelf_quant_reference)
target_include_directories(test_mistral5_cpu SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/vendor")
shelf_add_test(NAME test_mistral5_splitk_topk_gpu SOURCE unit/test_mistral5_splitk_topk_gpu.cpp LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_mistral5_model)
shelf_add_test(NAME test_gpu_mcu_chain_contract SOURCE unit/test_gpu_mcu_chain_contract.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_gpu_mcu)
shelf_add_test(NAME test_gpu_mcu_in_wgp_sampling_cpu SOURCE unit/test_gpu_mcu_in_wgp_sampling_cpu.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_gpu_mcu)
shelf_add_test(NAME test_gpu_mcu_in_wgp_sampling_gpu SOURCE unit/test_gpu_mcu_in_wgp_sampling_gpu.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_gpu_mcu)
add_test(NAME test_gpu_mcu_lean_static
    COMMAND python3 "${_SHELF_TESTS_ROOT}/unit/test_gpu_mcu_lean_verify.py" --static-only)
set_tests_properties(test_gpu_mcu_lean_static PROPERTIES LABELS "cpu;required" TIMEOUT 30)
find_program(SHELF_LAKE_EXECUTABLE lake NO_CACHE)
find_program(SHELF_LEAN_EXECUTABLE lean NO_CACHE)
if(SHELF_LAKE_EXECUTABLE AND SHELF_LEAN_EXECUTABLE AND EXISTS "${SHELF_LAKE_EXECUTABLE}" AND EXISTS "${SHELF_LEAN_EXECUTABLE}")
    add_test(NAME test_gpu_mcu_lean_verify
        COMMAND python3 "${_SHELF_TESTS_ROOT}/unit/test_gpu_mcu_lean_verify.py" --require-lake)
    set_tests_properties(test_gpu_mcu_lean_verify PROPERTIES
        LABELS "cpu;required;formal"
        TIMEOUT 120
        ENVIRONMENT "SHELF_LAKE_EXECUTABLE=${SHELF_LAKE_EXECUTABLE}")
endif()
shelf_add_test(NAME test_gpu_mcu_chained_launch SOURCE unit/test_gpu_mcu_chained_launch.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_gpu_mcu)
shelf_add_test(NAME test_gpu_mcu_doorbell_coalesce SOURCE unit/test_gpu_mcu_doorbell_coalesce.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_gpu_mcu)
shelf_add_test(NAME test_gpu_mcu_scalar_cache SOURCE unit/test_gpu_mcu_scalar_cache.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_gpu_mcu)
shelf_add_test(NAME test_gpu_mcu_chained_perf SOURCE unit/test_gpu_mcu_chained_perf.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_gpu_mcu)
shelf_add_test(NAME test_gpu_mcu_moe_dynamic SOURCE unit/test_gpu_mcu_moe_dynamic.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_gpu_mcu)
shelf_add_test(NAME test_gpu_mcu_qwen4_moe_exl3_layer SOURCE unit/test_gpu_mcu_qwen4_moe_exl3_layer.hip LABELS "gpu1;required" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_gpu_mcu shelf_kernels_fused shelf_gpu)
shelf_add_test(NAME test_gpu_mcu_exl3_dotm SOURCE unit/test_gpu_mcu_exl3_dotm.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_fused shelf_gpu)
target_include_directories(test_gpu_mcu_exl3_dotm PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_gpu_mcu_qsa_split SOURCE unit/test_gpu_mcu_qsa_split.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_gpu_mcu shelf_kernels_fused shelf_gpu)
target_include_directories(test_gpu_mcu_qsa_split PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_gpu_mcu_p2p_barrier_gpu SOURCE unit/test_gpu_mcu_p2p_barrier_gpu.hip LABELS "gpu2;required" TIMEOUT 180 GPU_COUNT 2 GPU_COST_GB 2 LIBRARIES shelf_gpu_mcu shelf_runtime shelf_gpu)
shelf_add_test(NAME test_gpu_mcu_p2p_tp2_qwen4_gpu SOURCE unit/test_gpu_mcu_p2p_tp2_qwen4_gpu.hip LABELS "gpu2;required" TIMEOUT 240 GPU_COUNT 2 GPU_COST_GB 2 LIBRARIES shelf_qwen4 shelf_gpu_mcu shelf_runtime shelf_kernels_fused shelf_gpu)
target_include_directories(test_gpu_mcu_p2p_tp2_qwen4_gpu PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_gpu_mcu_multireq_cpu SOURCE unit/test_gpu_mcu_multireq_cpu.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_gpu_mcu)
shelf_add_test(NAME test_rdna4_arch_and_wgp_guards SOURCE unit/test_rdna4_arch_and_wgp_guards.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen4 shelf_qwen35 shelf_inference_execution shelf_kernels_fused shelf_gpu_mcu shelf_gpu)
target_include_directories(test_rdna4_arch_and_wgp_guards PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_gpu_mcu_fsm_fault_injection_cpu SOURCE unit/test_gpu_mcu_fsm_fault_injection_cpu.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_gpu_mcu)
shelf_add_test(NAME test_gpu_mcu_bounds_fuzz_cpu SOURCE unit/test_gpu_mcu_bounds_fuzz_cpu.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_gpu_mcu)
shelf_add_test(NAME test_gpu_mcu_policy_cpu SOURCE unit/test_gpu_mcu_policy_cpu.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_gpu_mcu shelf_gpu)
shelf_add_test(NAME test_gpu_mcu_shared_wgp_gpu SOURCE unit/test_gpu_mcu_shared_wgp_gpu.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_gpu_mcu shelf_gpu)
shelf_add_test(NAME test_gpu_mcu_multireq_gpu SOURCE unit/test_gpu_mcu_multireq_gpu.hip LABELS "gpu1;required" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 12 LIBRARIES shelf_gpu_mcu shelf_qwen4 shelf_qwen35 shelf_inference_execution shelf_inference_prefix shelf_kernels_fused shelf_kernels_optimized shelf_gpu)
target_sources(test_gpu_mcu_multireq_gpu PRIVATE
    unit/qwen4_megakernel/weights.hip
    unit/qwen4_megakernel/hybrid_weights.hip
    unit/qwen4_megakernel/batch.hip
)
if(SHELF_HIP_GRAPH)
    target_compile_definitions(test_gpu_mcu_multireq_gpu PRIVATE SHELF_HIP_GRAPH)
endif()
shelf_add_test(NAME test_program_workspace_lifetime SOURCE unit/test_program_workspace_lifetime.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_runtime)
shelf_add_test(NAME test_program_pass SOURCE unit/test_program_pass.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_runtime)
shelf_add_test(NAME test_memory_plan SOURCE unit/test_memory_plan.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_runtime shelf_inference_state)
shelf_add_test(NAME test_local_runtime_lifecycle SOURCE unit/test_local_runtime_lifecycle.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35_runtime)
shelf_add_test(NAME test_local_runtime_kv_failure SOURCE unit/test_local_runtime_kv_failure.cpp LABELS "gpu1;required" TIMEOUT 30 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_qwen35_runtime)
shelf_add_test(NAME test_model_definition_contract SOURCE unit/test_model_definition_contract.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35_runtime)
shelf_add_test(NAME test_grouped_row_shape SOURCE unit/test_grouped_row_shape.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_runtime)
shelf_add_test(NAME test_program_moe_plan SOURCE unit/test_program_moe_plan.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_runtime)
shelf_add_test(NAME test_program_activation_planes SOURCE unit/test_program_activation_planes.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_runtime)
shelf_add_test(NAME test_program_hyper_connection SOURCE unit/test_program_hyper_connection.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_runtime)
shelf_add_test(NAME test_qwen4exp_hyper_site SOURCE unit/test_qwen4exp_hyper_site.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen4 shelf_runtime)
shelf_add_test(NAME test_qwen4exp_gdn_gate SOURCE unit/test_qwen4exp_gdn_gate.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen4 shelf_runtime)
shelf_add_test(NAME test_qwen4exp_layer SOURCE unit/test_qwen4exp_layer.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen4 shelf_runtime)
shelf_add_test(NAME test_qwen4exp_ple_site SOURCE unit/test_qwen4exp_ple_site.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen4 shelf_runtime)
shelf_add_test(NAME test_qwen4exp_qsa_site SOURCE unit/test_qwen4exp_qsa_site.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen4 shelf_runtime)
shelf_add_test(NAME test_qwen4exp_qsa_layer SOURCE unit/test_qwen4exp_qsa_layer.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen4 shelf_runtime)
shelf_add_test(NAME test_qsa_indexer_lowering SOURCE unit/test_qsa_indexer_lowering.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen_hybrid shelf_runtime)
shelf_add_test(NAME test_qwen4exp_lower SOURCE unit/test_qwen4exp_lower.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen4 shelf_runtime)
shelf_add_test(NAME test_qwen4_ep_hybrid_plan SOURCE unit/test_qwen4_ep_hybrid_plan.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen4 shelf_runtime)
shelf_add_test(NAME test_qwen4_35b_config SOURCE unit/test_qwen4_35b_config.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_models shelf_qwen4 shelf_qwen_hybrid shelf_inference_execution shelf_inference_state shelf_runtime shelf_quant_bundle shelf_io shelf_core)
shelf_add_test(NAME test_ple_gate SOURCE unit/test_ple_gate.cpp LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_ple_conv SOURCE unit/test_ple_conv.cpp LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_qsa_key_path SOURCE unit/test_qsa_key_path.cpp LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_qsa_select SOURCE unit/test_qsa_select.cpp LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_qsa_state_pool SOURCE unit/test_qsa_state_pool.cpp LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_inference_state shelf_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_executor_state_reserve SOURCE unit/test_executor_state_reserve.cpp LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_inference_state shelf_gpu)
shelf_add_test(NAME test_qsa_attention_mask SOURCE unit/test_qsa_attention_mask.cpp LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_qsa_sparse_attention SOURCE unit/test_qsa_sparse_attention.cpp LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_fused shelf_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_lm_head_int8 SOURCE unit/test_lm_head_int8.cpp LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_optimized shelf_quant_reference shelf_gpu)
shelf_add_test(NAME test_qsa_spec_state_replay SOURCE unit/test_qsa_spec_state_replay.cpp LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_optimized shelf_inference_state shelf_gpu)
shelf_add_test(NAME test_qsa_decode_prep_program SOURCE unit/test_qsa_decode_prep_program.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_qwen4 shelf_inference_execution shelf_inference_state shelf_kernels_fused shelf_kernels_optimized shelf_runtime shelf_gpu shelf_core)
shelf_add_test(NAME test_moe_program_execute SOURCE unit/test_moe_program_execute.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_inference_execution shelf_kernels_optimized shelf_runtime shelf_gpu shelf_core)
shelf_add_test(NAME test_program_block_scaled_lowering SOURCE unit/test_program_block_scaled_lowering.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_runtime)
shelf_add_test(NAME test_linear_quant_contract SOURCE unit/test_linear_quant_contract.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_runtime)
shelf_add_test(NAME test_activation_workspace_layout SOURCE unit/test_activation_workspace_layout.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_runtime)
shelf_add_test(NAME test_program_quant_contract SOURCE unit/test_program_quant_contract.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_runtime)
shelf_add_test(NAME test_dispatch_staging_size SOURCE unit/test_dispatch_staging_size.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_runtime)
shelf_add_test(NAME test_parallel_topology SOURCE unit/test_parallel_topology.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_runtime)
shelf_add_test(NAME test_gpu_arena_vmm SOURCE unit/test_gpu_arena_vmm.hip LABELS "gpu1;required" TIMEOUT 60 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_gpu)
shelf_add_test(NAME test_gpu_memory_manager SOURCE unit/test_gpu_memory_manager.hip LABELS "gpu1;required" TIMEOUT 60 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_gpu)

shelf_add_test(NAME test_gemm_bf16_correctness SOURCE kernels/linear/test_gemm_bf16_correctness.hip LABELS "gpu1;required" TIMEOUT 60 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_correctness)
shelf_add_test(NAME test_gemm_bf16_exact_rows SOURCE kernels/linear/test_gemm_bf16_exact_rows.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 4 LIBRARIES shelf_kernels_correctness shelf_qwen35_kernels_optimized shelf_kernels_fused shelf_gpu)
shelf_add_test(NAME test_gemm_lt SOURCE unit/test_gemm_lt.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_inference_execution shelf_gpu)
shelf_add_test(NAME test_hipblaslt_abi SOURCE unit/test_hipblaslt_abi.cpp LABELS "cpu;required" LIBRARIES shelf_gpu ${CMAKE_DL_LIBS} DEFS SHELF_TEST_HIPBLASLT="${SHELF_HIPBLASLT_LIBRARY}")
set(_shelf_abi_fixture "${CMAKE_CURRENT_BINARY_DIR}/libtest_hipblaslt_abi_fixture.so")
add_custom_command(OUTPUT "${_shelf_abi_fixture}"
    COMMAND "${CMAKE_CXX_COMPILER}" -std=c++20 -stdlib=libstdc++ -fPIC -shared
        "${_SHELF_TESTS_ROOT}/unit/hipblaslt_abi_fixture.cpp" -o "${_shelf_abi_fixture}"
    DEPENDS "${_SHELF_TESTS_ROOT}/unit/hipblaslt_abi_fixture.cpp" VERBATIM)
add_custom_target(test_hipblaslt_abi_fixture DEPENDS "${_shelf_abi_fixture}")
add_dependencies(test_hipblaslt_abi test_hipblaslt_abi_fixture)
target_compile_definitions(test_hipblaslt_abi PRIVATE SHELF_TEST_ABI_FIXTURE="${_shelf_abi_fixture}")
if(EXISTS "${SHELF_ROCM_ROOT}/lib/libtensilelite-host.so.1")
    add_test(NAME test_hipblaslt_abi_preload COMMAND test_hipblaslt_abi reject)
    set_tests_properties(test_hipblaslt_abi_preload PROPERTIES LABELS "cpu;required" ENVIRONMENT "LD_PRELOAD=${SHELF_LIBCXX_LLVM_ROOT}/lib/libc++abi.so")
endif()
shelf_add_test(NAME test_activation_quantize_fp8_finegrained SOURCE kernels/optimized/test_activation_quantize_fp8_finegrained.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_kernels_correctness shelf_qwen35_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_fp8_activation_producer SOURCE kernels/optimized/test_fp8_activation_producer.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_inference_execution shelf_kernels_optimized shelf_runtime shelf_gpu)
shelf_add_test(NAME test_mxfp4_activation_producer SOURCE kernels/optimized/test_mxfp4_activation_producer.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_inference_execution shelf_kernels_optimized shelf_runtime shelf_gpu)
shelf_add_test(NAME test_activation_quantize_tp_split SOURCE kernels/optimized/test_activation_quantize_tp_split.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_kernels_correctness shelf_qwen35_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_gemm_fp8_optimized SOURCE kernels/linear/test_gemm_fp8_optimized.hip LABELS "gpu1;required" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_kernels_correctness shelf_qwen35_kernels_optimized shelf_quant_reference shelf_gpu)
shelf_add_test(NAME test_gemm_bf16_wmma SOURCE kernels/optimized/test_gemm_bf16_wmma.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_kernels_correctness shelf_qwen35_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_gemm_bf16_smallm SOURCE kernels/optimized/test_gemm_bf16_smallm.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_kernels_correctness shelf_qwen35_kernels_optimized shelf_inference_execution shelf_gpu)
shelf_add_test(NAME test_gemm_bf16_verify_exact SOURCE kernels/optimized/test_gemm_bf16_verify_exact.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_kernels_correctness shelf_qwen35_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_argmax_f32_top2 SOURCE kernels/optimized/test_argmax_f32_top2.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_kernels_correctness shelf_qwen35_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_rmsnorm SOURCE kernels/optimized/test_rmsnorm.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_kernels_correctness shelf_qwen35_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_l2_normalize SOURCE kernels/optimized/test_l2_normalize.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_kernels_correctness shelf_qwen35_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_output_gather SOURCE kernels/optimized/test_output_gather.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_kernels_correctness shelf_qwen35_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_kv_append SOURCE kernels/optimized/test_kv_append.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_kernels_correctness shelf_qwen35_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_kv_rotg4 SOURCE kernels/optimized/test_kv_rotg4.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_paged_attention SOURCE kernels/optimized/test_paged_attention.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_kernels_correctness shelf_qwen35_kernels_optimized shelf_gpu)
target_sources(test_paged_attention PRIVATE
    kernels/optimized/paged_attention/reference.hip
    kernels/optimized/paged_attention/basic.hip
    kernels/optimized/paged_attention/long_decode.hip
    kernels/optimized/paged_attention/qsa.hip
    kernels/optimized/paged_attention/prefill_tiles.hip
)
shelf_add_test(NAME test_rope SOURCE kernels/optimized/test_rope.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_kernels_correctness shelf_qwen35_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_rope_yarn SOURCE kernels/optimized/test_rope_yarn.hip LABELS "gpu1;required" TIMEOUT 60 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_correctness shelf_qwen35_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_gdn_recurrence SOURCE kernels/optimized/test_gdn_recurrence.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_kernels_correctness shelf_qwen35_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_gdn_recurrence_exact_history SOURCE kernels/optimized/test_gdn_recurrence_exact_history.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 4 LIBRARIES shelf_qwen35_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_gdn_conv1d SOURCE kernels/optimized/test_gdn_conv1d.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_kernels_correctness shelf_qwen35_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_elementwise SOURCE kernels/optimized/test_elementwise.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_kernels_correctness shelf_qwen35_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_hyper_connection SOURCE unit/test_hyper_connection.cpp LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_cvec_cpu SOURCE unit/test_cvec_cpu.cpp LABELS "cpu;required" LIBRARIES shelf_runtime)
shelf_add_test(NAME test_cvec SOURCE unit/test_cvec.hip LABELS "gpu1;required" TIMEOUT 60 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_inference_execution shelf_kernels_fused shelf_runtime shelf_kernels_optimized shelf_gpu)
target_include_directories(test_cvec PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_hyper_apply_rmsnorm_program SOURCE unit/test_hyper_apply_rmsnorm_program.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_inference_execution shelf_runtime shelf_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_embedding SOURCE kernels/optimized/test_embedding.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_kernels_correctness shelf_qwen35_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_argmax SOURCE kernels/optimized/test_argmax.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_kernels_correctness shelf_qwen35_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_qwen35_kernel_mode SOURCE unit/test_qwen35_kernel_mode.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35_runtime)
target_include_directories(test_qwen35_kernel_mode PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_qwen35_linear_selector SOURCE unit/test_qwen35_linear_selector.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35_runtime)
target_include_directories(test_qwen35_linear_selector PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_qwen35_rmsnorm_selector SOURCE unit/test_qwen35_rmsnorm_selector.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35_runtime)
target_include_directories(test_qwen35_rmsnorm_selector PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_qwen35_l2_normalize_selector SOURCE unit/test_qwen35_l2_normalize_selector.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35_runtime)
target_include_directories(test_qwen35_l2_normalize_selector PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_qwen35_kv_append_selector SOURCE unit/test_qwen35_kv_append_selector.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35_runtime)
target_include_directories(test_qwen35_kv_append_selector PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_qwen35_rope_selector SOURCE unit/test_qwen35_rope_selector.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35_runtime)
target_include_directories(test_qwen35_rope_selector PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_qwen35_rope_profile SOURCE unit/test_qwen35_rope_profile.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35)
shelf_add_test(NAME test_qwen35_paged_attention_selector SOURCE unit/test_qwen35_paged_attention_selector.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35_runtime)
shelf_add_test(NAME test_paged_attention_plan_splits SOURCE unit/test_paged_attention_plan_splits.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_inference_execution shelf_runtime shelf_core)
target_include_directories(test_qwen35_paged_attention_selector PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_paged_attention_split_reduce_exact SOURCE unit/test_paged_attention_split_reduce_exact.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_qwen35_kernels_optimized)
shelf_add_test(NAME test_qwen35_gdn_recurrence_selector SOURCE unit/test_qwen35_gdn_recurrence_selector.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35_runtime)
target_include_directories(test_qwen35_gdn_recurrence_selector PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_qwen35_gdn_conv_selector SOURCE unit/test_qwen35_gdn_conv_selector.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35_runtime)
target_include_directories(test_qwen35_gdn_conv_selector PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_qwen35_elementwise_selector SOURCE unit/test_qwen35_elementwise_selector.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35_runtime)
target_include_directories(test_qwen35_elementwise_selector PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_qwen35_embedding_selector SOURCE unit/test_qwen35_embedding_selector.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35_runtime)
target_include_directories(test_qwen35_embedding_selector PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_qwen35_sampling_selector SOURCE unit/test_qwen35_sampling_selector.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35_runtime)
target_include_directories(test_qwen35_sampling_selector PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_qwen35_sampling_params SOURCE unit/test_qwen35_sampling_params.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_qwen35_runtime)
target_include_directories(test_qwen35_sampling_params PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_qwen35_sampling_rng SOURCE unit/test_qwen35_sampling_rng.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_qwen35_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_ja_langmix_vocab SOURCE unit/test_ja_langmix_vocab.cpp LABELS "cpu;required" TIMEOUT 30 LIBRARIES shelf_runtime shelf_core)
target_include_directories(test_ja_langmix_vocab PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_ja_langmix_guard SOURCE unit/test_ja_langmix_guard.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_optimized shelf_runtime shelf_gpu)
shelf_add_test(NAME test_token_bitmask SOURCE kernels/optimized/test_token_bitmask.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_qwen35_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_presence_penalty_gpu SOURCE kernels/optimized/test_presence_penalty_gpu.hip LABELS "gpu1;required" TIMEOUT 30 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_qwen35_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_stochastic_sampling SOURCE kernels/optimized/test_stochastic_sampling.hip LABELS "gpu1;required" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_kernels_correctness shelf_qwen35_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_stochastic_topk SOURCE kernels/optimized/test_stochastic_topk.hip LABELS "gpu1;required" TIMEOUT 600 GPU_COUNT 1 GPU_COST_GB 3 LIBRARIES shelf_kernels_correctness shelf_qwen35_kernels_optimized shelf_gpu)
shelf_add_test(NAME test_stochastic_partitioned_topk SOURCE kernels/optimized/test_stochastic_partitioned_topk.hip LABELS "gpu1;required" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 3 LIBRARIES shelf_kernels_correctness shelf_qwen35_kernels_optimized shelf_gpu)

if(SHELF_BUILD_BENCHMARKS)
    add_dependencies(shelf-required-tests shelf-bench)
    add_test(NAME test_quality_prefill_rows
             COMMAND $<TARGET_FILE:shelf-gpu-test-runner>
                 --gpu-count 1 --cost-gb 1 --timeout 120
                 --state-dir "${CMAKE_BINARY_DIR}/gpu-test-state"
                 -- python3 "${_SHELF_TESTS_ROOT}/unit/test_quality_prefill_rows.py"
                    $<TARGET_FILE:shelf-bench>)
    set_tests_properties(test_quality_prefill_rows PROPERTIES LABELS "gpu1;required"
                         TIMEOUT 1080 SKIP_RETURN_CODE 77)
endif()

# ---------------------------------------------------------------------------
# shelf-compute decode backend contract (CPU-only: no GPU, no model).
# --decode-backend must be decided before any model load: `hip` alone is
# accepted and every other value is rejected with an explicit error.
# ---------------------------------------------------------------------------
add_test(NAME test_compute_decode_backend_hip
         COMMAND $<TARGET_FILE:shelf-compute> --decode-backend hip)
set_tests_properties(test_compute_decode_backend_hip PROPERTIES
                     LABELS "cpu;required"
                     PASS_REGULAR_EXPRESSION "model-dir required"
                     FAIL_REGULAR_EXPRESSION "bad --decode-backend")

add_test(NAME test_compute_decode_backend_reject_non_hip
         COMMAND $<TARGET_FILE:shelf-compute> --decode-backend gpu-mcu)
set_tests_properties(test_compute_decode_backend_reject_non_hip PROPERTIES
                     LABELS "cpu;required"
                     PASS_REGULAR_EXPRESSION "bad --decode-backend"
                     FAIL_REGULAR_EXPRESSION "model-dir required")

add_test(NAME test_compute_arena_gib_auto
         COMMAND $<TARGET_FILE:shelf-compute> --arena-gib auto)
set_tests_properties(test_compute_arena_gib_auto PROPERTIES
                     LABELS "cpu;required"
                     PASS_REGULAR_EXPRESSION "model-dir required"
                     FAIL_REGULAR_EXPRESSION "bad --arena-gib")

add_test(NAME test_compute_arena_gib_reject_zero
         COMMAND $<TARGET_FILE:shelf-compute> --arena-gib 0)
set_tests_properties(test_compute_arena_gib_reject_zero PROPERTIES
                     LABELS "cpu;required"
                     PASS_REGULAR_EXPRESSION "bad --arena-gib")

add_test(NAME test_compute_kv_l2_cache_mb_auto
         COMMAND $<TARGET_FILE:shelf-compute> --kv-l2-cache-mb auto)
set_tests_properties(test_compute_kv_l2_cache_mb_auto PROPERTIES
                     LABELS "cpu;required"
                     PASS_REGULAR_EXPRESSION "model-dir required"
                     FAIL_REGULAR_EXPRESSION "bad --kv-l2-cache-mb")

add_test(NAME test_compute_kv_l2_cache_mb_reject_invalid
         COMMAND $<TARGET_FILE:shelf-compute> --kv-l2-cache-mb invalid)
set_tests_properties(test_compute_kv_l2_cache_mb_reject_invalid PROPERTIES
                     LABELS "cpu;required"
                     PASS_REGULAR_EXPRESSION "bad --kv-l2-cache-mb")

foreach(value IN ITEMS 0.1 0.3)
    string(REPLACE "." "_" suffix "${value}")
    add_test(NAME test_compute_arena_gib_reject_${suffix}
             COMMAND $<TARGET_FILE:shelf-compute> --arena-gib ${value})
    set_tests_properties(test_compute_arena_gib_reject_${suffix} PROPERTIES
                         LABELS "cpu;required" PASS_REGULAR_EXPRESSION "bad --arena-gib")
endforeach()
foreach(value IN ITEMS 0.31 2 -2)
    string(REPLACE "." "_" suffix "${value}")
    string(REPLACE "-" "minus_" suffix "${suffix}")
    add_test(NAME test_compute_arena_gib_accept_${suffix}
             COMMAND $<TARGET_FILE:shelf-compute> --arena-gib ${value})
    set_tests_properties(test_compute_arena_gib_accept_${suffix} PROPERTIES
                         LABELS "cpu;required" PASS_REGULAR_EXPRESSION "model-dir required"
                         FAIL_REGULAR_EXPRESSION "bad --arena-gib")
endforeach()

# ---------------------------------------------------------------------------
# --rope-factor accepts auto | 1 | 2 | 4 and rejects anything else before any
# GPU query / model load.
# ---------------------------------------------------------------------------
add_test(NAME test_compute_rope_factor_accepts_modes
         COMMAND $<TARGET_FILE:shelf-compute> --rope-factor 2)
set_tests_properties(test_compute_rope_factor_accepts_modes PROPERTIES
                     LABELS "cpu;required"
                     PASS_REGULAR_EXPRESSION "model-dir required"
                     FAIL_REGULAR_EXPRESSION "bad --rope-factor")

add_test(NAME test_compute_rope_factor_reject_three
         COMMAND $<TARGET_FILE:shelf-compute> --rope-factor 3)
set_tests_properties(test_compute_rope_factor_reject_three PROPERTIES
                     LABELS "cpu;required"
                     PASS_REGULAR_EXPRESSION "bad --rope-factor")

add_test(NAME test_compute_rope_factor_reject_yarn_word
         COMMAND $<TARGET_FILE:shelf-compute> --rope-factor yarn)
set_tests_properties(test_compute_rope_factor_reject_yarn_word PROPERTIES
                     LABELS "cpu;required"
                     PASS_REGULAR_EXPRESSION "bad --rope-factor")

# ---------------------------------------------------------------------------
# --rope-factor caps --max-seq-len at min(original_len * factor, 1048576).
# Rejection happens before any GPU query / model load.
# ---------------------------------------------------------------------------
set(_shelf_rope_fixture "${CMAKE_SOURCE_DIR}/tests/fixtures/rope_cap")
# ---------------------------------------------------------------------------
# MTP drafter option contract. Every rejection happens before any model load.
# ---------------------------------------------------------------------------
add_test(NAME test_compute_mtp_rejects_dflash2
         COMMAND $<TARGET_FILE:shelf-compute>
             --model-dir placeholder --mtp --dflash2-model-dir placeholder)
set_tests_properties(test_compute_mtp_rejects_dflash2 PROPERTIES
                     LABELS "cpu;required"
                     PASS_REGULAR_EXPRESSION "mutually exclusive")

add_test(NAME test_compute_rejects_tp_abbreviation
         COMMAND $<TARGET_FILE:shelf-compute>
             --model-dir placeholder --tp 2 --device 0,1)
set_tests_properties(test_compute_rejects_tp_abbreviation PROPERTIES
                     LABELS "cpu;required"
                     PASS_REGULAR_EXPRESSION "unknown argument: --tp")

add_test(NAME test_compute_mtp_rejects_pp2
         COMMAND $<TARGET_FILE:shelf-compute>
             --model-dir placeholder --mtp --pipeline-parallel 2 --device 0,1)
set_tests_properties(test_compute_mtp_rejects_pp2 PROPERTIES
                     LABELS "cpu;required"
                     PASS_REGULAR_EXPRESSION "requires --pipeline-parallel 1")

add_test(NAME test_compute_mtp_drafts_reject_over_ceiling
         COMMAND $<TARGET_FILE:shelf-compute>
             --model-dir placeholder --mtp --mtp-drafts 32)
set_tests_properties(test_compute_mtp_drafts_reject_over_ceiling PROPERTIES
                     LABELS "cpu;required"
                     PASS_REGULAR_EXPRESSION "bad --mtp-drafts")

add_test(NAME test_compute_mtp_accepts_rotg4
         COMMAND $<TARGET_FILE:shelf-compute>
             --model-dir placeholder --mtp --mtp-drafts 4
             --kv-cache-dtype rotg4:k4v4)
set_tests_properties(test_compute_mtp_accepts_rotg4 PROPERTIES
                     LABELS "cpu;required"
                     PASS_REGULAR_EXPRESSION "cannot open config.json"
                     FAIL_REGULAR_EXPRESSION "RotG4 KV cache currently requires")

add_test(NAME test_compute_dflash2_accepts_rotg4
         COMMAND $<TARGET_FILE:shelf-compute>
             --model-dir placeholder --dflash2-model-dir placeholder
             --dflash2-drafts 7 --kv-cache-dtype rotg4:k4v4)
set_tests_properties(test_compute_dflash2_accepts_rotg4 PROPERTIES
                     LABELS "cpu;required"
                     PASS_REGULAR_EXPRESSION "cannot open config.json"
                     FAIL_REGULAR_EXPRESSION "RotG4 KV cache currently requires")

add_test(NAME test_compute_rope_cap_native_over
         COMMAND $<TARGET_FILE:shelf-compute>
             --model-dir "${_shelf_rope_fixture}" --rope-factor 1 --max-seq-len 262145)
set_tests_properties(test_compute_rope_cap_native_over PROPERTIES
                     LABELS "cpu;required"
                     PASS_REGULAR_EXPRESSION "exceeds the rope factor limit 262144")

add_test(NAME test_compute_rope_cap_2x_over
         COMMAND $<TARGET_FILE:shelf-compute>
             --model-dir "${_shelf_rope_fixture}" --rope-factor 2 --max-seq-len 524289)
set_tests_properties(test_compute_rope_cap_2x_over PROPERTIES
                     LABELS "cpu;required"
                     PASS_REGULAR_EXPRESSION "exceeds the rope factor limit 524288")

add_test(NAME test_compute_rope_cap_4x_over
         COMMAND $<TARGET_FILE:shelf-compute>
             --model-dir "${_shelf_rope_fixture}" --rope-factor 4 --max-seq-len 1048577)
set_tests_properties(test_compute_rope_cap_4x_over PROPERTIES
                     LABELS "cpu;required"
                     PASS_REGULAR_EXPRESSION "exceeds the rope factor limit 1048576")

add_test(NAME test_compute_ngram_rejects_pp2
         COMMAND $<TARGET_FILE:shelf-compute>
             --model-dir placeholder --ngram --pipeline-parallel 2 --device 0,1)
set_tests_properties(test_compute_ngram_rejects_pp2 PROPERTIES
                     LABELS "cpu;required"
                     PASS_REGULAR_EXPRESSION "requires --pipeline-parallel 1")

add_test(NAME test_compute_ngram_rejects_max_below_min
         COMMAND $<TARGET_FILE:shelf-compute>
             --model-dir placeholder --ngram --ngram-min-match 8 --ngram-max-match 4)
set_tests_properties(test_compute_ngram_rejects_max_below_min PROPERTIES
                     LABELS "cpu;required"
                     PASS_REGULAR_EXPRESSION "--ngram-max-match must be >= --ngram-min-match")

add_test(NAME test_compute_ngram_accepts_hybrid_dflash2
         COMMAND $<TARGET_FILE:shelf-compute>
             --model-dir placeholder --dflash2-model-dir placeholder
             --ngram --ngram-drafts 7 --ngram-min-match 4 --ngram-max-match 32 --ngram-stats 1)
set_tests_properties(test_compute_ngram_accepts_hybrid_dflash2 PROPERTIES
                     LABELS "cpu;required"
                     PASS_REGULAR_EXPRESSION "cannot open config.json")

add_test(NAME test_compute_ngram_accepts_hybrid_mtp
         COMMAND $<TARGET_FILE:shelf-compute>
             --model-dir placeholder --mtp --mtp-drafts 4 --ngram --ngram-stats)
set_tests_properties(test_compute_ngram_accepts_hybrid_mtp PROPERTIES
                     LABELS "cpu;required"
                     PASS_REGULAR_EXPRESSION "cannot open config.json")

add_test(NAME test_compute_no_ngram_accepts_mtp
         COMMAND $<TARGET_FILE:shelf-compute>
             --model-dir placeholder --mtp --mtp-drafts 2 --no-ngram)
set_tests_properties(test_compute_no_ngram_accepts_mtp PROPERTIES
                     LABELS "cpu;required"
                     PASS_REGULAR_EXPRESSION "cannot open config.json")


add_test(NAME test_compute_prefill_decode_interval_accept
         COMMAND $<TARGET_FILE:shelf-compute> --prefill-decode-interval 4)
set_tests_properties(test_compute_prefill_decode_interval_accept PROPERTIES
                     LABELS "cpu;required"
                     PASS_REGULAR_EXPRESSION "model-dir required"
                     FAIL_REGULAR_EXPRESSION "bad --prefill-decode-interval")

add_test(NAME test_compute_prefill_decode_interval_reject_negative
         COMMAND $<TARGET_FILE:shelf-compute> --prefill-decode-interval -1)
set_tests_properties(test_compute_prefill_decode_interval_reject_negative PROPERTIES
                     LABELS "cpu;required"
                     PASS_REGULAR_EXPRESSION "bad --prefill-decode-interval")

add_test(NAME test_compute_prefill_decode_interval_reject_large
         COMMAND $<TARGET_FILE:shelf-compute> --prefill-decode-interval 1025)
set_tests_properties(test_compute_prefill_decode_interval_reject_large PROPERTIES
                     LABELS "cpu;required"
                     PASS_REGULAR_EXPRESSION "bad --prefill-decode-interval")

add_test(NAME test_compute_c32_adaptive_accept
         COMMAND $<TARGET_FILE:shelf-compute>
             --model-dir placeholder --dflash2-model-dir placeholder
             --dflash2-drafts 5 --dflash2-adaptive --dflash2-max-sessions 32
             --max-concurrent-requests 32 --prefill-decode-interval 2)
set_tests_properties(test_compute_c32_adaptive_accept PROPERTIES
                     LABELS "cpu;required"
                     PASS_REGULAR_EXPRESSION "cannot open config.json"
                     FAIL_REGULAR_EXPRESSION "bad --|unknown argument")

add_test(NAME test_quality_gate_selftest
         COMMAND python3 "${CMAKE_SOURCE_DIR}/tools/quality_gate.py" selftest)
set_tests_properties(test_quality_gate_selftest PROPERTIES LABELS "cpu;required")

add_test(NAME test_kernel_spill_contract
         COMMAND python3 "${CMAKE_SOURCE_DIR}/tools/check_kernel_spills.py"
             --build-dir "${CMAKE_BINARY_DIR}")
set_tests_properties(test_kernel_spill_contract
                     PROPERTIES LABELS "cpu;required" TIMEOUT 900)

add_test(NAME test_mcu_hsaco_static_safety_unit
         COMMAND python3 "${CMAKE_SOURCE_DIR}/tests/python/test_check_mcu_hsaco_static_safety.py")
set_tests_properties(test_mcu_hsaco_static_safety_unit
                     PROPERTIES LABELS "cpu;required" TIMEOUT 60)

add_test(NAME test_vision_python
         COMMAND python3 "${CMAKE_SOURCE_DIR}/tests/python/test_vision.py")
set_tests_properties(test_vision_python
                     PROPERTIES LABELS "cpu;required" TIMEOUT 60)

add_test(NAME test_mcu_hsaco_static_safety
         COMMAND python3 "${CMAKE_SOURCE_DIR}/scripts/check_mcu_hsaco_static_safety.py"
             --build-dir "${CMAKE_BINARY_DIR}" --arch "${_shelf_mcu_arch}")
set_tests_properties(test_mcu_hsaco_static_safety
                     PROPERTIES LABELS "cpu;required" TIMEOUT 300)

# ---------------------------------------------------------------------------
# shelf-bench CLI help smoke (CPU-only: no GPU, no model).
# --help must exit 0 before any hipSetDevice / model load / file load.
# ---------------------------------------------------------------------------
if(SHELF_BUILD_BENCHMARKS)
    add_test(NAME test_bench_help COMMAND $<TARGET_FILE:shelf-bench> --help)
    set_tests_properties(test_bench_help PROPERTIES LABELS "cpu;required")

    foreach(_cmd
            pp
            tg
            quality
            batch
            suite
            kv-tier
            multi-turn
            activation-quantize
            gemm
            exl3-int8
            rmsnorm
            l2-normalize
            kv-append
            paged-attention
            rope
            gdn-recurrence
            gdn-conv1d
            elementwise
            embedding
            sampling
            tp-reduce
            gpu-memory)
        string(REPLACE "-" "_" _bench_name ${_cmd})
        add_test(NAME test_bench_help_${_bench_name}
                 COMMAND $<TARGET_FILE:shelf-bench> ${_cmd} --help)
        set_tests_properties(test_bench_help_${_bench_name} PROPERTIES LABELS "cpu;required")
    endforeach()

    foreach(_bad wmma direct all)
        add_test(NAME test_bench_gemm_reject_${_bad}
                 COMMAND $<TARGET_FILE:shelf-bench> gemm --variant ${_bad})
        set_tests_properties(test_bench_gemm_reject_${_bad} PROPERTIES
                             LABELS "cpu;required" WILL_FAIL TRUE)
    endforeach()

    add_test(NAME test_cli_docs_sync
             COMMAND python3 "${CMAKE_SOURCE_DIR}/tools/gen_cli_docs.py"
                 --check --sources cpp --build-dir "${CMAKE_BINARY_DIR}")
    set_tests_properties(test_cli_docs_sync PROPERTIES LABELS "cpu;required")

    if(SHELF_BUILD_OPTIONAL_TESTS)
        add_test(NAME test_cli_docs_sync_python
                 COMMAND "${Python3_EXECUTABLE}" "${_SHELF_TESTS_ROOT}/support/run_optional_python.py"
                     --module aiohttp.web "${CMAKE_SOURCE_DIR}/tools/gen_cli_docs.py"
                     --check --sources all --build-dir "${CMAKE_BINARY_DIR}")
        set_tests_properties(test_cli_docs_sync_python PROPERTIES LABELS "cpu;optional" SKIP_RETURN_CODE 77)
    endif()
endif()

if(SHELF_BUILD_OPTIONAL_TESTS)
    add_test(NAME test_inkling2_real_gpu COMMAND test_inkling2_gpu real SHELF_INKLING2_MODEL_DIR)
    set_tests_properties(test_inkling2_real_gpu PROPERTIES LABELS "gpu1;external_files;optional"
        TIMEOUT 900 SKIP_RETURN_CODE 77)
    add_test(NAME test_inkling2_real_full0_gpu COMMAND python3 "${_SHELF_TESTS_ROOT}/unit/inkling2_full0_fixture.py"
        $<TARGET_FILE:test_inkling2_gpu> SHELF_INKLING2_MODEL_DIR)
    set_tests_properties(test_inkling2_real_full0_gpu PROPERTIES LABELS "gpu1;external_files;optional"
        TIMEOUT 900 SKIP_RETURN_CODE 77)

    add_test(NAME test_inkling2_exl3_real_gpu COMMAND test_inkling2_gpu real SHELF_INKLING2_EXL3_DIR)
    set_tests_properties(test_inkling2_exl3_real_gpu PROPERTIES LABELS "gpu1;external_files;optional"
        TIMEOUT 900 SKIP_RETURN_CODE 77)

    if(SHELF_BUILD_BENCHMARKS)
        shelf_add_test(NAME bench_exl3_mul24_grouped SOURCE kernels/linear/bench_exl3_mul24_grouped.hip LABELS "gpu1;optional;external_files;perf" TIMEOUT 600 GPU_COUNT 1 GPU_COST_GB 4 LIBRARIES shelf_kernels_optimized shelf_gpu)
        target_include_directories(bench_exl3_mul24_grouped SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/vendor")
        shelf_add_test(NAME test_dflash2_radix_topn_perf SOURCE unit/test_dflash2_radix_topn_perf.hip LABELS "gpu1;perf;optional" TIMEOUT 1800 GPU_COUNT 1 GPU_COST_GB 6 LIBRARIES shelf_qwen35_kernels_optimized shelf_gpu)
        add_test(NAME test_online_ngram_perf COMMAND test_online_ngram --perf)
        set_tests_properties(test_online_ngram_perf PROPERTIES LABELS "cpu;optional;perf" RUN_SERIAL TRUE TIMEOUT 30)

        shelf_add_test(NAME test_dflash2_batch_perf SOURCE unit/test_dflash2_batch_perf.hip LABELS "gpu1;perf;optional;external_files" TIMEOUT 2400 GPU_COUNT 1 GPU_COST_GB 30 LIBRARIES shelf_weights shelf_qwen35 shelf_qwen35_runtime)

        add_test(NAME test_quality_fp8_kv
                 COMMAND $<TARGET_FILE:shelf-gpu-test-runner>
                     --gpu-count 1 --cost-gb 30 --timeout 3600
                     --state-dir "${CMAKE_BINARY_DIR}/gpu-test-state"
                     -- ${CMAKE_COMMAND} -E env "SHELF_BUILD_DIR=${CMAKE_BINARY_DIR}"
                        python3 "${CMAKE_SOURCE_DIR}/tests/quality/run_quality_gate.py")
        set_tests_properties(test_quality_fp8_kv PROPERTIES
                             LABELS "gpu1;quality;optional;external_files"
                             TIMEOUT 4560
                             SKIP_RETURN_CODE 77)
    endif()

    add_test(NAME test_staged_upload_two_devices COMMAND shelf-gpu-test-runner
        --gpu-count 2 --cost-gb 1 --timeout 120 --state-dir "${CMAKE_BINARY_DIR}/gpu-test-state"
        -- $<TARGET_FILE:test_staged_upload> --two-devices)
    set_tests_properties(test_staged_upload_two_devices PROPERTIES
        LABELS "gpu2;optional" TIMEOUT 1080 SKIP_RETURN_CODE 77)

    foreach(ranks IN ITEMS 2 4)
        add_test(NAME test_tp_argmax_physical_${ranks} COMMAND shelf-gpu-test-runner
            --gpu-count ${ranks} --cost-gb 1 --timeout 120
            --state-dir "${CMAKE_BINARY_DIR}/gpu-test-state"
            -- $<TARGET_FILE:test_tp_argmax_kernels> --physical-${ranks})
        set_tests_properties(test_tp_argmax_physical_${ranks} PROPERTIES
            LABELS "gpu${ranks};optional" TIMEOUT 1080 SKIP_RETURN_CODE 77)
    endforeach()

    shelf_add_test(NAME test_tp_transport SOURCE unit/test_tp_transport.cpp LABELS "gpu2;optional" TIMEOUT 120 GPU_COUNT 2 GPU_COST_GB 1 LIBRARIES shelf_runtime)
    add_test(NAME test_pillar_b_poison_p2p_gpu COMMAND shelf-gpu-test-runner
        --gpu-count 2 --cost-gb 2 --timeout 120
        --state-dir "${CMAKE_BINARY_DIR}/gpu-test-state"
        -- $<TARGET_FILE:test_pillar_b_poison_p2p_gpu>)
    set_tests_properties(test_pillar_b_poison_p2p_gpu PROPERTIES
        LABELS "gpu2;optional" TIMEOUT 1080 SKIP_RETURN_CODE 77)
    target_link_options(test_tp_transport PRIVATE "LINKER:--wrap=hipEventRecord"
        "LINKER:--wrap=hipStreamWaitEvent" "LINKER:--wrap=hipHostMalloc"
        "LINKER:--wrap=hipHostGetDevicePointer")

    shelf_add_test(NAME test_qwen35_tp_execution SOURCE unit/test_qwen35_tp_execution.cpp LABELS "gpu2;optional" TIMEOUT 600 GPU_COUNT 2 GPU_COST_GB 2 LIBRARIES shelf_qwen35_runtime)
    target_include_directories(test_qwen35_tp_execution PRIVATE "${CMAKE_SOURCE_DIR}/src")
    shelf_add_test(NAME test_qwen35moe_tp_layer_trace SOURCE unit/test_qwen35moe_tp_layer_trace.cpp LABELS "gpu2;optional;external_files" TIMEOUT 3600 GPU_COUNT 2 GPU_COST_GB 26 LIBRARIES shelf_models shelf_qwen35 shelf_qwen35_runtime shelf_qwen_hybrid shelf_inference_execution shelf_inference_state shelf_runtime shelf_kernels_optimized shelf_weights shelf_io shelf_quant_bundle shelf_gpu)
    shelf_add_test(NAME test_qwen35moe_tp_execution SOURCE unit/test_qwen35moe_tp_execution.cpp LABELS "gpu2;optional" TIMEOUT 900 GPU_COUNT 2 GPU_COST_GB 3 LIBRARIES shelf_qwen35 shelf_qwen35_runtime shelf_qwen_hybrid shelf_inference_execution shelf_inference_state shelf_runtime shelf_kernels_optimized shelf_weights shelf_io shelf_quant_bundle shelf_gpu)
    target_include_directories(test_qwen35moe_tp_execution PRIVATE "${CMAKE_SOURCE_DIR}/src" "${CMAKE_SOURCE_DIR}/tests/unit")
    shelf_add_test(NAME test_qwen35_tp_e2e SOURCE unit/test_qwen35_tp_e2e.cpp LABELS "gpu2;optional;external_files" TIMEOUT 2400 GPU_COUNT 2 GPU_COST_GB 20 LIBRARIES shelf_qwen35_runtime)
    target_include_directories(test_qwen35_tp_e2e PRIVATE "${CMAKE_SOURCE_DIR}/src")

    # Qwen3.8-Flash-Next (qwen4_exp) EXL3 load: TP=2 expert-axis split, body + PLE table.
    shelf_add_test(NAME test_qwen4exp_load SOURCE unit/test_qwen4exp_load.cpp LABELS "gpu2;optional;external_files" TIMEOUT 3600 GPU_COUNT 2 GPU_COST_GB 30 DEFS SHELF_REPO_DIR="${CMAKE_SOURCE_DIR}" LIBRARIES shelf_qwen4 shelf_qwen_hybrid shelf_inference_execution shelf_gpu shelf_io shelf_quant_bundle)
    target_include_directories(test_qwen4exp_load SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/vendor")

    shelf_add_test(NAME test_qwen4moe_load SOURCE unit/test_qwen4moe_load.cpp LABELS "gpu1;optional;external_files" TIMEOUT 7200 GPU_COUNT 1 GPU_COST_GB 30 DEFS SHELF_REPO_DIR="${CMAKE_SOURCE_DIR}" LIBRARIES shelf_qwen4 shelf_qwen_hybrid shelf_weights shelf_gpu shelf_io shelf_quant_bundle)
    target_include_directories(test_qwen4moe_load SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/vendor")

    # DFlash2 + TP: drafter は非分割、verify のみ TP2 で回す経路の E2E。
    shelf_add_test(NAME test_dflash2_tp_e2e SOURCE unit/test_dflash2_tp_e2e.cpp LABELS "gpu2;optional;external_files" TIMEOUT 3600 GPU_COUNT 2 GPU_COST_GB 20 LIBRARIES shelf_weights shelf_qwen35 shelf_qwen35_runtime)
    target_include_directories(test_dflash2_tp_e2e PRIVATE "${CMAKE_SOURCE_DIR}/src")

    shelf_add_test(NAME test_plamo3_load_real SOURCE unit/test_plamo3_load_real.hip LABELS "gpu1;optional;external_files" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 3 LIBRARIES shelf_models)
    shelf_add_test(NAME test_plamo3_checkpoint SOURCE unit/test_plamo3_checkpoint.cpp LABELS "cpu;optional;external_files" TIMEOUT 30 LIBRARIES shelf_models)

    shelf_add_test(NAME test_drafter_quant_linear SOURCE unit/test_drafter_quant_linear.hip LABELS "gpu1;optional;external_files" TIMEOUT 600 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_qwen35_runtime shelf_weights shelf_quant_bundle)

    if(SHELF_ENABLE_KV_TIER)
        shelf_add_test(NAME test_kv_tier_e2e SOURCE unit/test_kv_tier_e2e.hip LABELS "gpu1;optional;external_files" TIMEOUT 900 GPU_COUNT 1 GPU_COST_GB 24 LIBRARIES shelf_engine shelf_runtime shelf_inference_state shelf_gpu)
    endif()

    shelf_add_test(NAME test_qwen4exp_ple_prefetch SOURCE unit/test_qwen4exp_ple_prefetch.cpp LABELS "cpu;optional;external_files" TIMEOUT 900 LIBRARIES shelf_qwen4 shelf_inference_state)

    shelf_add_test(NAME test_gdn_compact_log_commit SOURCE kernels/optimized/test_gdn_compact_log_commit.hip LABELS "gpu1;optional" TIMEOUT 300 GPU_COUNT 1 GPU_COST_GB 4 LIBRARIES shelf_qwen35_kernels_optimized shelf_gpu)
    shelf_add_test(NAME test_gdn_compact_commit_poc SOURCE unit/test_gdn_compact_commit_poc.hip LABELS "gpu1;optional" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_gpu)

    shelf_add_test(NAME test_hy4_peer_transfer SOURCE unit/test_hy4_peer_transfer.cpp LABELS "gpu1;optional" GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_hy4_model)
    target_link_options(test_hy4_peer_transfer PRIVATE "LINKER:--wrap=hipEventRecord")
    set_property(TARGET test_hy4_peer_transfer APPEND PROPERTY BUILD_RPATH "${SHELF_LIBCXX_LLVM_ROOT}/lib")

    shelf_add_test(NAME test_hy4_reduce SOURCE unit/test_hy4_reduce.cpp LABELS "gpu1;optional" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_hy4_model)
    set_property(TARGET test_hy4_reduce APPEND PROPERTY BUILD_RPATH "${SHELF_LIBCXX_LLVM_ROOT}/lib")

    shelf_add_test(NAME test_hy4_moe_prefill SOURCE kernels/test_hy4_moe_prefill.cpp LABELS "gpu1;optional" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_hy4_model)
    set_property(TARGET test_hy4_moe_prefill APPEND PROPERTY BUILD_RPATH "${SHELF_LIBCXX_LLVM_ROOT}/lib")

    shelf_add_test(NAME test_hy4_mla_dense SOURCE kernels/test_hy4_mla_dense.cpp LABELS "gpu1;optional" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_hy4_model)
    set_property(TARGET test_hy4_mla_dense APPEND PROPERTY BUILD_RPATH "${SHELF_LIBCXX_LLVM_ROOT}/lib")

    set(torch_io torch safetensors.torch numpy)
    set(exl3_python ${torch_io} tokenizers pydantic rich.progress triton typing_extensions)
    shelf_optional_python(test_hy4_flash_cpu unit/test_hy4_flash MODULES ${torch_io})
    shelf_optional_python(test_hy4_flash_quantize unit/test_hy4_flash_quantize MODULES ${torch_io})
    shelf_optional_python(test_exl3_cuda_build unit/test_exl3_cuda_build MODULES ${torch_io})
    shelf_optional_python(test_exl3_distillation unit/test_exl3_distillation PYTEST MODULES ${torch_io})
    shelf_optional_python(test_exl3_hunyuan_v1_dense unit/test_exl3_hunyuan_v1_dense PYTEST
        MODULES ${torch_io} tokenizers ARGS -m "not gpu")
    shelf_optional_python(test_exl3_hunyuan_v1_dense_gpu unit/test_exl3_hunyuan_v1_dense GPU PYTEST
        MODULES ${torch_io} tokenizers transformers exllamav3_ext ARGS -m gpu)
    shelf_optional_python(test_exl3_quantizer_rates unit/test_exl3_quantizer_rates ARGS ExpertAllocationTest TargetRoleClassificationTest)
    shelf_optional_python(test_exl3_quantizer_rates_gpu unit/test_exl3_quantizer_rates GPU
        MODULES ${exl3_python} exllamav3_ext ARGS TileRoundtripTest)
    shelf_optional_python(test_exl3_inkling2_cli unit/test_exl3_inkling2_cli MODULES ${exl3_python})
    shelf_optional_python(test_exl3_low_disk unit/test_exl3_low_disk MODULES ${torch_io})
    shelf_optional_python(test_dflash2_codebook_int8 unit/test_dflash2_codebook_int8 MODULES ${torch_io})
    shelf_optional_python(test_inkling2_int8_w32 unit/test_inkling2_int8_w32 MODULES ${torch_io} tokenizers)
    shelf_optional_python(test_ngram_quantize_tool unit/test_ngram_quantize_tool NGRAM MODULES numpy)
    shelf_optional_python(test_quantize_embed unit/test_quantize_embed MODULES ${exl3_python})
    shelf_optional_python(test_quantize_gdn unit/test_quantize_gdn MODULES ${torch_io})
    shelf_optional_python(test_qwen4_hc_int8_w32 unit/test_qwen4_hc_int8_w32 MODULES ${torch_io})
    shelf_optional_python(test_multigpu_quantizer unit/test_multigpu_quantizer GPU_COUNT 2
        MODULES ${exl3_python} exllamav3_ext)
    shelf_optional_python(test_qwen4_moe_quantizer unit/test_qwen4_moe_quantizer MODULES ${torch_io} tokenizers)
    shelf_optional_python(test_speculative_grammar server/test_speculative_grammar MODULES xgrammar)
    shelf_optional_python(test_tool_structural_tag server/test_tool_structural_tag MODULES xgrammar)
    shelf_add_test(NAME test_qwen4moe_embedding SOURCE unit/test_qwen4moe_embedding.cpp LABELS "gpu1;optional;external_files" TIMEOUT 1200 GPU_COUNT 1 GPU_COST_GB 8 LIBRARIES shelf_qwen4 shelf_qwen35 shelf_kernels_optimized shelf_quant_bundle shelf_gpu)

    # -----------------------------------------------------------------------
    # optional: current regression / infrastructure acceptance（external model）
    # -----------------------------------------------------------------------

    # MTP weight contract against a real model directory.
    # Model dir via SHELF_MODEL_DIR_MTP (preferred) or SHELF_MODEL_DIR.
    # Skips (exit 77) when none is set.
    shelf_add_test(NAME test_qwen35_mtp_weight_real SOURCE unit/test_qwen35_mtp_weight_real.hip LABELS "gpu1;optional;external_files" TIMEOUT 900 GPU_COUNT 1 GPU_COST_GB 30 LIBRARIES shelf_weights shelf_qwen35)

    # Qwen4Exp MTP draft head against a real checkpoint. Model dir via
    # SHELF_MODEL_DIR_QWEN4EXP. Skips (exit 77) when unset.
    shelf_add_test(NAME test_qwen4exp_mtp SOURCE unit/test_qwen4exp_mtp.cpp LABELS "gpu1;optional;external_files" TIMEOUT 900 GPU_COUNT 1 GPU_COST_GB 8 LIBRARIES shelf_qwen4 shelf_qwen35 shelf_qwen35_runtime shelf_qwen_hybrid shelf_runtime shelf_inference_state shelf_inference_execution shelf_inference_scheduling shelf_kernels_correctness shelf_kernels_optimized shelf_qwen35_kernels_optimized shelf_weights shelf_io shelf_quant_bundle shelf_gpu)

    add_test(NAME test_online_ngram_batch
             COMMAND $<TARGET_FILE:shelf-gpu-test-runner>
                 --gpu-count 1 --cost-gb 12 --timeout 360
                 --state-dir "${CMAKE_BINARY_DIR}/gpu-test-state"
                 -- ${CMAKE_COMMAND} -E env "SHELF_BUILD_DIR=${CMAKE_BINARY_DIR}"
                    python3 "${CMAKE_SOURCE_DIR}/tests/server/test_online_ngram_batch.py")
    set_tests_properties(test_online_ngram_batch PROPERTIES
                         LABELS "gpu1;optional;external_files"
                         TIMEOUT 1320 SKIP_RETURN_CODE 77)

    add_test(NAME test_mtp_parity
             COMMAND $<TARGET_FILE:shelf-gpu-test-runner>
                 --gpu-count 1 --cost-gb 30 --timeout 1800
                 --state-dir "${CMAKE_BINARY_DIR}/gpu-test-state"
                 -- ${CMAKE_COMMAND} -E env
                    "SHELF_BUILD_DIR=${CMAKE_BINARY_DIR}"
                    python3 "${CMAKE_SOURCE_DIR}/tests/correctness/test_mtp_parity.py")
    set_tests_properties(test_mtp_parity PROPERTIES
                         LABELS "gpu1;optional;external_files"
                         TIMEOUT 1860
                         SKIP_RETURN_CODE 77)

    add_test(NAME test_mtp_parity_tp2
             COMMAND $<TARGET_FILE:shelf-gpu-test-runner>
                 --gpu-count 2 --cost-gb 30 --timeout 1800
                 --state-dir "${CMAKE_BINARY_DIR}/gpu-test-state"
                 -- ${CMAKE_COMMAND} -E env
                    "SHELF_BUILD_DIR=${CMAKE_BINARY_DIR}"
                    "SHELF_TP=2"
                    "SHELF_TEST_DEVICE=0,1"
                    python3 "${CMAKE_SOURCE_DIR}/tests/correctness/test_mtp_parity.py")
    set_tests_properties(test_mtp_parity_tp2 PROPERTIES
                         LABELS "gpu2;optional;external_files"
                         TIMEOUT 1860
                         SKIP_RETURN_CODE 77)

    # DFlash2 drafter weight contract against a real model directory.
    # Model dir via SHELF_MODEL_DIR_DFLASH2. Skips (exit 77) when unset.
    shelf_add_test(NAME test_dflash2_weight_real SOURCE unit/test_dflash2_weight_real.hip LABELS "gpu1;optional;external_files" TIMEOUT 600 GPU_COUNT 1 GPU_COST_GB 8 LIBRARIES shelf_weights shelf_qwen35)

    # CPU f64 fixture と correctness path の layer hidden / greedy token を比較する。
    # Model dir via SHELF_MODEL_DIR. Skips (exit 77) when unset.
    shelf_add_test(NAME test_qwen35moe_model_load_real SOURCE unit/test_qwen35moe_model_load_real.hip LABELS "gpu1;optional;external_files" TIMEOUT 2400 GPU_COUNT 1 GPU_COST_GB 24 LIBRARIES shelf_models shelf_qwen35 shelf_quant_bundle shelf_gpu)

    add_test(NAME test_qwen35_correctness_fixture
             COMMAND $<TARGET_FILE:shelf-gpu-test-runner>
                 --gpu-count 1 --cost-gb 30 --timeout 1800
                 --state-dir "${CMAKE_BINARY_DIR}/gpu-test-state"
                 -- ${CMAKE_COMMAND} -E env
                    "SHELF_BUILD_DIR=${CMAKE_BINARY_DIR}"
                    python3 "${CMAKE_SOURCE_DIR}/tests/correctness/test_qwen35_correctness_fixture.py")
    set_tests_properties(test_qwen35_correctness_fixture PROPERTIES
                         LABELS "gpu1;optional;external_files"
                         TIMEOUT 2760
                         SKIP_RETURN_CODE 77)

    # DFlash2 batched target verify: 2 requests in one verify batch must match the
    # per-request single path exactly.
    shelf_add_test(NAME test_dflash2_batch_e2e SOURCE unit/test_dflash2_batch_e2e.hip LABELS "gpu1;optional;external_files" TIMEOUT 2400 GPU_COUNT 1 GPU_COST_GB 30 LIBRARIES shelf_weights shelf_qwen35 shelf_qwen35_runtime)
    shelf_add_test(NAME test_dflash2_context_batch SOURCE unit/test_dflash2_context_batch.hip LABELS "gpu1;optional;external_files" TIMEOUT 600 GPU_COUNT 1 GPU_COST_GB 12 LIBRARIES shelf_weights shelf_qwen35 shelf_qwen35_runtime)

    # DFlash2 mixed batch: decode region + verify region in one ScheduledBatch must
    # match the per-region single-class batches exactly.
    shelf_add_test(NAME test_dflash2_mixed_batch SOURCE unit/test_dflash2_mixed_batch.hip LABELS "gpu1;optional;external_files" TIMEOUT 2400 GPU_COUNT 1 GPU_COST_GB 30 LIBRARIES shelf_weights shelf_qwen35 shelf_qwen35_runtime)

    # DFlash2 target hidden taps: external tap == internal layer output.
    # Target model dir via SHELF_MODEL_DIR_DFLASH2_TARGET (skips when unset);
    # tap layer ids come from SHELF_MODEL_DIR_DFLASH2 when available.
    shelf_add_test(NAME test_dflash2_target_taps SOURCE unit/test_dflash2_target_taps.hip LABELS "gpu1;optional;external_files" TIMEOUT 1800 GPU_COUNT 1 GPU_COST_GB 24 LIBRARIES shelf_weights shelf_qwen35 shelf_qwen35_runtime)
    target_include_directories(test_dflash2_target_taps PRIVATE "${CMAKE_SOURCE_DIR}/src")
endif()

shelf_add_test(NAME test_ignore_eos SOURCE unit/test_ignore_eos.cpp LABELS "cpu;required" LIBRARIES shelf_runtime shelf_inference_state shelf_inference_scheduling)
shelf_add_test(NAME test_prefill_decode_interval SOURCE unit/test_prefill_decode_interval.cpp LABELS "cpu;required" LIBRARIES shelf_runtime shelf_inference_scheduling)
shelf_add_test(NAME test_token_mask_scheduler SOURCE unit/test_token_mask_scheduler.cpp LABELS "cpu;required" LIBRARIES shelf_qwen35_runtime shelf_qwen35)

shelf_add_test(NAME test_ngram_quantization SOURCE unit/test_ngram_quantization.cpp LABELS "cpu;required" TIMEOUT 120 LIBRARIES shelf_quant_ngram)
shelf_add_test(NAME test_qwen4exp_ngram SOURCE unit/test_qwen4exp_ngram.cpp LABELS "cpu;required" TIMEOUT 120 LIBRARIES shelf_qwen4 shelf_quant_ngram)
shelf_add_test(NAME test_ple_batch_gather SOURCE unit/test_ple_batch_gather.cpp LABELS "cpu;required" TIMEOUT 120 LIBRARIES shelf_qwen4 shelf_quant_ngram)
shelf_add_test(NAME test_ple_gpu_gather SOURCE unit/test_ple_gpu_gather.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_qwen4 shelf_quant_ngram)
target_link_options(test_ple_gpu_gather PRIVATE
    "LINKER:--wrap=hipHostRegister" "LINKER:--wrap=hipHostUnregister"
    "LINKER:--wrap=hipHostGetDevicePointer" "LINKER:--wrap=hipHostMalloc"
    "LINKER:--wrap=hipHostFree" "LINKER:--wrap=madvise")
shelf_add_test(NAME test_hy4_session SOURCE unit/test_hy4_session.cpp LABELS "cpu;required" LIBRARIES shelf_hy4_model)
target_include_directories(test_hy4_session PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_hy4_dfly_head SOURCE unit/test_hy4_dfly_head.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_hy4_model shelf_quant_reference)
shelf_add_test(NAME test_hy4_backend SOURCE unit/test_hy4_backend.cpp LABELS "cpu;required" LIBRARIES shelf_models)
shelf_add_test(NAME test_hy4_routes SOURCE unit/test_hy4_routes.cpp LABELS "cpu;required" LIBRARIES shelf_core hip::host)
shelf_add_test(NAME test_hy4_5bit_load SOURCE unit/test_hy4_5bit_load.cpp LABELS "cpu;required" LIBRARIES shelf_hy4_model)
set_property(TARGET test_hy4_5bit_load APPEND PROPERTY BUILD_RPATH "${SHELF_LIBCXX_LLVM_ROOT}/lib")
shelf_add_test(NAME test_hy4_5bit_linear SOURCE kernels/test_hy4_5bit_linear.cpp LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_hy4_model shelf_quant_reference)
set_property(TARGET test_hy4_5bit_linear APPEND PROPERTY BUILD_RPATH "${SHELF_LIBCXX_LLVM_ROOT}/lib")

add_executable(test_hy4_flash_layer EXCLUDE_FROM_ALL ${CMAKE_SOURCE_DIR}/tests/kernels/test_hy4_flash_layer.cpp)
target_link_libraries(test_hy4_flash_layer PRIVATE shelf_hy4_model)
target_include_directories(test_hy4_flash_layer SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/vendor")
shelf_set_rocm_rpath(test_hy4_flash_layer)
set_property(TARGET test_hy4_flash_layer APPEND PROPERTY BUILD_RPATH "${SHELF_LIBCXX_LLVM_ROOT}/lib")

add_executable(test_hy4_graph EXCLUDE_FROM_ALL ${CMAKE_SOURCE_DIR}/tests/kernels/test_hy4_graph.cpp
    ${CMAKE_SOURCE_DIR}/tests/kernels/hy4_decode_bench.cpp)
target_sources(test_hy4_graph PRIVATE
    kernels/hy4_graph/residency.cpp
    kernels/hy4_graph/replay.cpp
    kernels/hy4_graph/draft.cpp
    kernels/hy4_graph/batch.cpp
    kernels/hy4_graph/transport.cpp
    kernels/hy4_graph/tp_replay.cpp
    kernels/hy4_graph/kv_logits.cpp
    kernels/hy4_graph/tp.cpp
)
target_link_libraries(test_hy4_graph PRIVATE shelf_hy4_model shelf_quant_reference)
target_link_options(test_hy4_graph PRIVATE "LINKER:--wrap=hipGraphInstantiate" "LINKER:--wrap=hipEventRecord")
shelf_set_rocm_rpath(test_hy4_graph)
set_property(TARGET test_hy4_graph APPEND PROPERTY BUILD_RPATH "${SHELF_LIBCXX_LLVM_ROOT}/lib")

add_executable(test_hy4_prefix_cache EXCLUDE_FROM_ALL ${CMAKE_SOURCE_DIR}/tests/unit/test_hy4_prefix_cache.cpp)
target_link_libraries(test_hy4_prefix_cache PRIVATE shelf_hy4_model)
shelf_set_rocm_rpath(test_hy4_prefix_cache)
set_property(TARGET test_hy4_prefix_cache APPEND PROPERTY BUILD_RPATH "${SHELF_LIBCXX_LLVM_ROOT}/lib")

shelf_add_test(NAME test_head_screen_bit2_draft_gpu SOURCE unit/test_head_screen_bit2_draft_gpu.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_optimized shelf_kernels_fused shelf_quant_reference shelf_core)
shelf_add_test(NAME test_qwen4_35b_qsa_wmma_indexer_gpu SOURCE unit/test_qwen4_35b_qsa_wmma_indexer_gpu.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_fused shelf_gpu)
target_include_directories(test_qwen4_35b_qsa_wmma_indexer_gpu PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_qwen4_35b_hc_parity_gpu SOURCE unit/test_qwen4_35b_hc_parity_gpu.hip LABELS "gpu1;required" TIMEOUT 120 GPU_COUNT 1 GPU_COST_GB 1 LIBRARIES shelf_kernels_fused shelf_gpu)
target_include_directories(test_qwen4_35b_hc_parity_gpu PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_serve_c1_mcu_mtp_bridge_gpu SOURCE unit/test_serve_c1_mcu_mtp_bridge_gpu.hip LABELS "gpu1;required;external_files" TIMEOUT 600 GPU_COUNT 1 GPU_COST_GB 24 LIBRARIES shelf_engine shelf_models shelf_qwen4 shelf_runtime shelf_inference_state shelf_gpu)
target_include_directories(test_serve_c1_mcu_mtp_bridge_gpu PRIVATE "${CMAKE_SOURCE_DIR}/src")
add_test(NAME test_serve_mcu_mtp_coexist_gpu COMMAND shelf-gpu-test-runner
    --gpu-count 1 --cost-gb 24 --timeout 600 --state-dir "${CMAKE_BINARY_DIR}/gpu-test-state"
    -- $<TARGET_FILE:test_serve_c1_mcu_mtp_bridge_gpu> --batch-mtp)
set_tests_properties(test_serve_mcu_mtp_coexist_gpu PROPERTIES
    LABELS "gpu1;required;external_files" TIMEOUT 1560 SKIP_RETURN_CODE 77)
shelf_add_test(NAME test_gpu_mcu_batch_mtp_cpu SOURCE unit/test_gpu_mcu_batch_mtp_cpu.cpp LABELS "cpu;required" TIMEOUT 60 LIBRARIES shelf_mtp shelf_gpu_mcu)
target_include_directories(test_gpu_mcu_batch_mtp_cpu PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_gpu_mcu_batch_mtp_gpu SOURCE unit/test_gpu_mcu_batch_mtp_gpu.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_qwen4 shelf_gpu_mcu)
target_include_directories(test_gpu_mcu_batch_mtp_gpu PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_qwen4_35b_mtp_draft_gpu SOURCE unit/test_qwen4_35b_mtp_draft_gpu.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_gpu_mcu)
target_include_directories(test_qwen4_35b_mtp_draft_gpu PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_qwen4_35b_mcu_mtp_gdn_rollback_gpu SOURCE unit/test_qwen4_35b_mcu_mtp_gdn_rollback_gpu.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_qwen4 shelf_qwen35_runtime shelf_qwen_hybrid shelf_gpu_mcu shelf_gpu)
shelf_add_test(NAME test_qwen4_35b_mcu_tree_m13_gpu SOURCE unit/test_qwen4_35b_mcu_tree_m13_gpu.hip LABELS "gpu1;required" TIMEOUT 240 GPU_COUNT 1 GPU_COST_GB 4 LIBRARIES shelf_qwen4 shelf_gpu_mcu shelf_gpu)
target_include_directories(test_qwen4_35b_mcu_tree_m13_gpu PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_include_directories(test_qwen4_35b_mcu_mtp_gdn_rollback_gpu PRIVATE "${CMAKE_SOURCE_DIR}/src")
shelf_add_test(NAME test_qwen4_35b_mcu_mtp_sampling_m16_gpu SOURCE unit/test_qwen4_35b_mcu_mtp_sampling_m16_gpu.hip LABELS "gpu1;required" TIMEOUT 180 GPU_COUNT 1 GPU_COST_GB 2 LIBRARIES shelf_gpu_mcu)
target_include_directories(test_qwen4_35b_mcu_mtp_sampling_m16_gpu PRIVATE "${CMAKE_SOURCE_DIR}/src")

set_tests_properties(
    test_mtp_prefill_1tok
    test_hunyuan_dense_megakernel
    test_plamo3_megakernel
    test_qwen4_35b_megakernel
    test_qwen4_flashnext_megakernel
    test_qwen4_verify_routes
    test_moe_persistent_m1
    test_gpu_mcu_in_wgp_sampling_gpu
    test_gpu_mcu_chained_launch
    test_gpu_mcu_doorbell_coalesce
    test_gpu_mcu_scalar_cache
    test_gpu_mcu_chained_perf
    test_gpu_mcu_moe_dynamic
    test_gpu_mcu_qwen4_moe_exl3_layer
    test_gpu_mcu_exl3_dotm
    test_gpu_mcu_qsa_split
    test_gpu_mcu_p2p_barrier_gpu
    test_gpu_mcu_p2p_tp2_qwen4_gpu
    test_gpu_mcu_shared_wgp_gpu
    test_gpu_mcu_multireq_gpu
    test_gpu_mcu_batch_mtp_gpu
    test_qwen4_35b_mtp_draft_gpu
    test_qwen4_35b_mcu_mtp_gdn_rollback_gpu
    test_qwen4_35b_mcu_mtp_sampling_m16_gpu
    test_qwen4_35b_qsa_wmma_indexer_gpu
    test_qwen4_35b_hc_parity_gpu
    test_serve_c1_mcu_mtp_bridge_gpu
    test_serve_mcu_mtp_coexist_gpu
    PROPERTIES RESOURCE_LOCK qwen4_megakernel)
