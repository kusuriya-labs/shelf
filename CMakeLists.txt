cmake_minimum_required(VERSION 3.24)

# Resolves the ROCm root and pins the default C++ compiler to the ROCm
# toolchain clang++ before project() selects a compiler.
include(cmake/rocm_root.cmake)

option(SHELF_HY4_ONLY "Hy4-flash 専用の shelf-compute を構築する" OFF)
if(SHELF_HY4_ONLY AND NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES gfx1201 CACHE STRING "Hy4-flash のホスト側 HIP ターゲット")
endif()

project(
    Shelf
    VERSION 0.1.0
    LANGUAGES CXX HIP
)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Build options and platform detection.
include(cmake/options.cmake)

# Production / library targets.
include(cmake/targets.cmake)

# User-facing application entrypoints.
include(cmake/apps.cmake)

# Test suite.
if(SHELF_BUILD_TESTS)
    enable_testing()
    if(SHELF_BUILD_OPTIONAL_TESTS)
        include(cmake/tests_python.cmake)
    endif()
    if(SHELF_HY4_ONLY)
        add_executable(test_hy4_routes tests/unit/test_hy4_routes.cpp)
        target_link_libraries(test_hy4_routes PRIVATE shelf_core hip::host)
        set_property(TARGET test_hy4_routes APPEND PROPERTY BUILD_RPATH "${SHELF_LIBCXX_LLVM_ROOT}/lib")
        add_test(NAME hy4_routes COMMAND test_hy4_routes)
        set_tests_properties(hy4_routes PROPERTIES LABELS "cpu;required")
        add_executable(test_hy4_reduce tests/unit/test_hy4_reduce.cpp)
        target_link_libraries(test_hy4_reduce PRIVATE shelf_hy4_model)
        shelf_set_rocm_rpath(test_hy4_reduce)
        set_property(TARGET test_hy4_reduce APPEND PROPERTY BUILD_RPATH "${SHELF_LIBCXX_LLVM_ROOT}/lib")
        add_test(NAME hy4_reduce COMMAND test_hy4_reduce)
        set_tests_properties(hy4_reduce PROPERTIES LABELS "gpu1;required")
        add_executable(test_hy4_peer_transfer tests/unit/test_hy4_peer_transfer.cpp)
        target_link_libraries(test_hy4_peer_transfer PRIVATE shelf_hy4_model)
        target_link_options(test_hy4_peer_transfer PRIVATE "LINKER:--wrap=hipEventRecord")
        shelf_set_rocm_rpath(test_hy4_peer_transfer)
        set_property(TARGET test_hy4_peer_transfer APPEND PROPERTY BUILD_RPATH "${SHELF_LIBCXX_LLVM_ROOT}/lib")
        add_test(NAME hy4_peer_transfer COMMAND test_hy4_peer_transfer)
        set_tests_properties(hy4_peer_transfer PROPERTIES LABELS "gpu1;required" TIMEOUT 120 SKIP_RETURN_CODE 77)
        add_executable(test_hy4_flash_layer EXCLUDE_FROM_ALL tests/kernels/test_hy4_flash_layer.cpp)
        target_link_libraries(test_hy4_flash_layer PRIVATE shelf_hy4_model)
        target_include_directories(test_hy4_flash_layer SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/vendor")
        shelf_set_rocm_rpath(test_hy4_flash_layer)
        set_property(TARGET test_hy4_flash_layer APPEND PROPERTY BUILD_RPATH "${SHELF_LIBCXX_LLVM_ROOT}/lib")
        add_executable(test_safetensors_population tests/unit/test_safetensors_population.cpp)
        target_link_libraries(test_safetensors_population PRIVATE shelf_io)
        set_property(TARGET test_safetensors_population APPEND PROPERTY BUILD_RPATH "${SHELF_LIBCXX_LLVM_ROOT}/lib")
        add_test(NAME safetensors_population COMMAND test_safetensors_population)
        set_tests_properties(safetensors_population PROPERTIES LABELS "cpu;required")
        if(SHELF_BUILD_OPTIONAL_TESTS)
            shelf_optional_python(hy4_flash_cpu unit/test_hy4_flash MODULES torch safetensors.torch)
        endif()
    else()
        add_subdirectory(tests)
    endif()
endif()
