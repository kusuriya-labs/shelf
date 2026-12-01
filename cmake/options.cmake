# Shelf build options and platform detection.
#
# Included from root CMakeLists.txt.

# ---------------------------------------------------------------------------
# Toolchain enforcement: GCC and libstdc++ headers are banned.
# All C++ / HIP translation units are compiled by the ROCm toolchain clang
# with the libc++ standard library (see overview.md "Toolchain").
# ---------------------------------------------------------------------------

if(NOT SHELF_ROCM_ROOT)
    message(
        FATAL_ERROR
        "SHELF_ROCM_ROOT is empty. Set -DSHELF_ROCM_ROOT=<path>, "
        "the ROCM_PATH environment variable, or provide the rocm-sdk CLI."
    )
endif()

string(REGEX REPLACE "/+$" "" _shelf_llvm_root "${SHELF_ROCM_ROOT}")
set(_shelf_llvm_prefix "${_shelf_llvm_root}/lib/llvm/")

if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    message(
        FATAL_ERROR
        "GCC compiler is banned. The C++ compiler must be the ROCm toolchain "
        "clang++ (got: ${CMAKE_CXX_COMPILER}). Remove -DCMAKE_CXX_COMPILER=g++."
    )
endif()

if(DEFINED CMAKE_HIP_COMPILER_ID AND NOT CMAKE_HIP_COMPILER_ID STREQUAL "Clang")
    message(
        FATAL_ERROR
        "The HIP compiler must be the ROCm toolchain clang++ (got: ${CMAKE_HIP_COMPILER})."
    )
endif()

string(FIND "${CMAKE_CXX_COMPILER}" "${_shelf_llvm_prefix}" _shelf_cxx_prefix_pos)
if(NOT _shelf_cxx_prefix_pos EQUAL 0)
    message(
        FATAL_ERROR
        "The C++ compiler must come from the ROCm toolchain ${_shelf_llvm_prefix} "
        "(got: ${CMAKE_CXX_COMPILER})."
    )
endif()

string(FIND "${CMAKE_HIP_COMPILER}" "${_shelf_llvm_prefix}" _shelf_hip_prefix_pos)
if(NOT _shelf_hip_prefix_pos EQUAL 0)
    message(
        FATAL_ERROR
        "The HIP compiler must come from the ROCm toolchain ${_shelf_llvm_prefix} "
        "(got: ${CMAKE_HIP_COMPILER})."
    )
endif()

set(
    SHELF_LIBCXX_LLVM_ROOT
    "/usr/lib/llvm-23"
    CACHE PATH
    "System LLVM root providing the host libc++ (libc++-23-dev / libc++abi-23-dev)"
)

if(NOT EXISTS "${SHELF_LIBCXX_LLVM_ROOT}/include/c++/v1")
    message(
        FATAL_ERROR
        "host libc++ headers were not found under ${SHELF_LIBCXX_LLVM_ROOT}. "
        "Install libc++-23-dev and libc++abi-23-dev (e.g. ./llvm.sh 23 all), "
        "or point SHELF_LIBCXX_LLVM_ROOT at a valid LLVM root."
    )
endif()

if(NOT EXISTS "${SHELF_LIBCXX_LLVM_ROOT}/lib/libc++.so")
    message(
        FATAL_ERROR
        "host libc++ library was not found under ${SHELF_LIBCXX_LLVM_ROOT}. "
        "Install libc++-23-dev and libc++abi-23-dev."
    )
endif()

# The space-separated form of -stdlib++-isystem is required: the AMD clang
# 23 driver ignores the = form. Applies to CXX and HIP (the only languages).
# The HIP pipeline forwards -stdlib=libc++ to a device-side compilation that
# does not consume it; silence that warning only.
add_compile_options(
    -stdlib=libc++
    -stdlib++-isystem
    "${SHELF_LIBCXX_LLVM_ROOT}/include/c++/v1"
    -Wno-unused-command-line-argument
)

# The host libc++ / libc++abi are linked by absolute path from the pinned
# LLVM root. Do NOT pass -stdlib=libc++ at link time: the driver's
# auto-link emits `-lc++`, which lld resolves by searching the toolchain
# -L directories in order. On this host /usr/lib/x86_64-linux-gnu/libc++.so
# is a 28-byte libtool linker script (not an ELF), and lld skips the
# non-ELF file (then dedups it against the absolute-path library), leaving
# every std::__* symbol undefined. Linking the pinned libraries directly,
# with no -lc++ on the line, makes resolution independent of -l search.
# shelf は clang と libc++ でコンパイルする。ROCm の C++ ライブラリが
# 実行時に libstdc++ を読み込むため、必要な版ではその依存順を制御する。
set(_shelf_stdcxx_default OFF)
set(_shelf_rocm_major "")
if(EXISTS "${SHELF_ROCM_ROOT}/.info/version")
    file(STRINGS "${SHELF_ROCM_ROOT}/.info/version" _shelf_rocm_version LIMIT_COUNT 1)
    if(_shelf_rocm_version MATCHES "^([0-9]+)\\.[0-9]+")
        set(_shelf_rocm_major "${CMAKE_MATCH_1}")
    endif()
endif()
if(_shelf_rocm_major STREQUAL "" AND EXISTS "${SHELF_ROCM_ROOT}/include/rocm-core/rocm_version.h")
    file(STRINGS "${SHELF_ROCM_ROOT}/include/rocm-core/rocm_version.h" _shelf_rocm_version_line
        REGEX "^#[ 	]*define[ 	]+ROCM_VERSION_MAJOR[ 	]+[0-9]+")
    if(_shelf_rocm_version_line MATCHES "ROCM_VERSION_MAJOR[ 	]+([0-9]+)")
        set(_shelf_rocm_major "${CMAKE_MATCH_1}")
    endif()
endif()
if(_shelf_rocm_major STREQUAL "")
    get_filename_component(_shelf_rocm_real_root "${SHELF_ROCM_ROOT}" REALPATH)
    if(_shelf_rocm_real_root MATCHES "/(rocm|core)-([0-9]+)\\.[0-9]+/?$")
        set(_shelf_rocm_major "${CMAKE_MATCH_2}")
    endif()
endif()
if(NOT _shelf_rocm_major STREQUAL "" AND _shelf_rocm_major GREATER_EQUAL 10)
    set(_shelf_stdcxx_default ON)
endif()
option(SHELF_LOAD_LIBSTDCXX_FIRST "Load libstdc++ before libc++abi for ROCm library compatibility" ${_shelf_stdcxx_default})
if(SHELF_LOAD_LIBSTDCXX_FIRST)
    find_file(SHELF_LIBSTDCXX_LIBRARY NAMES libstdc++.so.6
        PATHS /lib/x86_64-linux-gnu /usr/lib/x86_64-linux-gnu NO_DEFAULT_PATH REQUIRED)
    add_link_options("${SHELF_LIBSTDCXX_LIBRARY}")
endif()
add_link_options(
    "${SHELF_LIBCXX_LLVM_ROOT}/lib/libc++abi.so"
    "${SHELF_LIBCXX_LLVM_ROOT}/lib/libc++.so"
)

# ---------------------------------------------------------------------------
# GPU architecture: gfx1201 only (AMD Radeon AI PRO R9700).
# CMAKE_HIP_ARCHITECTURES may be auto-detected (the local GPU codename) or set
# explicitly. Any other architecture is rejected at configure time.
# ---------------------------------------------------------------------------

if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1201")
    message(FATAL_ERROR "Shelf の対象は gfx1201 です: ${CMAKE_HIP_ARCHITECTURES}")
endif()

message(STATUS "Shelf GPU architecture: ${CMAKE_HIP_ARCHITECTURES}")

list(PREPEND CMAKE_PREFIX_PATH "${SHELF_ROCM_ROOT}")

function(shelf_set_rocm_rpath target)
    if(TARGET "${target}" AND NOT "${SHELF_ROCM_ROOT}" STREQUAL "")
        set_target_properties(
            "${target}"
            PROPERTIES
                BUILD_RPATH "${SHELF_ROCM_ROOT}/lib"
                INSTALL_RPATH "${SHELF_ROCM_ROOT}/lib"
        )
    endif()
endfunction()

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ---------------------------------------------------------------------------
# HIP optimization policy
#
# CMAKE_HIP_FLAGS_<CONFIG> is empty in the current ROCm/CMake environment,
# so explicitly guarantee optimization for HIP translation units.
# Without this, HIP kernels compile with the compiler default (-O0) even for
# Release builds, invalidating every performance measurement.
# ---------------------------------------------------------------------------

add_compile_options(
    "$<$<AND:$<COMPILE_LANGUAGE:HIP>,$<CONFIG:Release>>:-O3>"

    "$<$<AND:$<COMPILE_LANGUAGE:HIP>,$<CONFIG:RelWithDebInfo>>:-O2>"
    "$<$<AND:$<COMPILE_LANGUAGE:HIP>,$<CONFIG:RelWithDebInfo>>:-g>"

    "$<$<AND:$<COMPILE_LANGUAGE:HIP>,$<CONFIG:Debug>>:-O0>"
    "$<$<AND:$<COMPILE_LANGUAGE:HIP>,$<CONFIG:Debug>>:-g>"

    "$<$<AND:$<COMPILE_LANGUAGE:HIP>,$<CONFIG:MinSizeRel>>:-Os>"
)

add_compile_definitions(
    "$<$<AND:$<COMPILE_LANGUAGE:HIP>,$<CONFIG:Release>>:NDEBUG>"
    "$<$<AND:$<COMPILE_LANGUAGE:HIP>,$<CONFIG:RelWithDebInfo>>:NDEBUG>"
    "$<$<AND:$<COMPILE_LANGUAGE:HIP>,$<CONFIG:MinSizeRel>>:NDEBUG>"
)

find_package(hip REQUIRED CONFIG)

# Applies the single selected GPU architecture to a HIP target. CMake
# already adds CMAKE_HIP_ARCHITECTURES to every HIP translation unit;
# this appends the explicit --offload-arch flag for determinism.
#
# Must use target_compile_options (append), never
# set_target_properties(... COMPILE_OPTIONS ...): replacing the target
# property makes the Ninja generator drop the directory-level
# add_compile_options flags (-stdlib=libc++), which would compile HIP
# translation units with the default libstdc++ and break the link
# against the libc++-compiled C++ objects.
function(shelf_set_hip_archs target)
    foreach(arch IN LISTS CMAKE_HIP_ARCHITECTURES)
        target_compile_options("${target}" PRIVATE "--offload-arch=${arch}")
    endforeach()
endfunction()

# ROCTx detection (optional). Used by benches only.
find_library(
    ROCTX_LIBRARY
    NAMES rocprofiler-sdk-roctx
    PATHS "${SHELF_ROCM_ROOT}/lib"
    NO_DEFAULT_PATH
)
find_path(
    ROCTX_INCLUDE_DIR
    NAMES rocprofiler-sdk-roctx/roctx.h
    PATHS "${SHELF_ROCM_ROOT}/include"
    NO_DEFAULT_PATH
)
if(ROCTX_LIBRARY AND ROCTX_INCLUDE_DIR)
    set(ROCTX_FOUND TRUE)
else()
    set(ROCTX_FOUND FALSE)
endif()
message(STATUS "ROCTx detection: ${ROCTX_FOUND}")

# Test suite toggle. Preserves existing CLI compatibility:
#   -DSHELF_BUILD_TESTS=ON
option(SHELF_BUILD_TESTS "Build Shelf tests" ON)

# Optional / external / heavy tests. OFF by default: optional test
# executables are not even created at configure time.
option(SHELF_BUILD_OPTIONAL_TESTS "Build optional / external / heavy tests" OFF)

option(SHELF_BUILD_BENCHMARKS "Build Shelf benchmark executables" ON)

# HIP graph execution mode for the Qwen3.5 runtime (capture/replay of the
# per-submission kernel sequence). Enabled by default.
option(SHELF_HIP_GRAPH "Enable HIP graph execution mode" ON)

option(SHELF_ENABLE_KV_TIER "Enable Rust kv-tier L2/L3 KV & hybrid state offload" OFF)
set(SHELF_KV_TIER_DIR "" CACHE PATH "Path to kv-tier repository root")


