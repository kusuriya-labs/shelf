find_package(Python3 REQUIRED COMPONENTS Interpreter)

function(shelf_optional_python name script)
    cmake_parse_arguments(PY "GPU;PYTEST;NGRAM" "" "MODULES;ARGS" ${ARGN})
    set(options)
    set(runner)
    set(resource cpu)
    if(PY_GPU)
        set(resource gpu1)
        set(runner $<TARGET_FILE:shelf-gpu-test-runner>
            --gpu-count 1 --cost-gb 4 --timeout 600 --state-dir "${CMAKE_BINARY_DIR}/gpu-test-state" --)
        list(APPEND options --torch-gpu)
    endif()
    if(PY_PYTEST)
        list(APPEND options --pytest --module pytest)
    endif()
    if(PY_NGRAM)
        list(APPEND options --ngram-library $<TARGET_FILE:shelf_ngram_quant_c>)
    endif()
    foreach(module IN LISTS PY_MODULES)
        list(APPEND options --module "${module}")
    endforeach()
    add_test(NAME ${name} COMMAND ${runner} "${Python3_EXECUTABLE}"
        "${CMAKE_SOURCE_DIR}/tests/support/run_optional_python.py"
        ${options} "${CMAKE_SOURCE_DIR}/tests/${script}.py" ${PY_ARGS})
    set_tests_properties(${name} PROPERTIES LABELS "${resource};optional" SKIP_RETURN_CODE 77
        TIMEOUT 1200 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
endfunction()
