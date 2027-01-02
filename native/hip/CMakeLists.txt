cmake_minimum_required(VERSION 3.20)
project(bloodengine_hip LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

option(BE_HIP_BUILD_GPU "Build HIP GPU kernel benchmarks/tests" ON)
set(BE_HIP_ARCHS "gfx90a" CACHE STRING "HIP offload architectures (semicolon separated)")

set(BE_HIP_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(BE_HIP_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../include")

# Look for hipcc up front: it decides whether libbloodengine_hip gets the GPU model.
set(BE_HIP_GPU_OBJS "")
set(BE_HIP_HAS_GPU 0)
if(BE_HIP_BUILD_GPU)
    find_program(BE_HIPCC hipcc HINTS /opt/rocm/bin ENV ROCM_PATH PATH_SUFFIXES bin)
    if(BE_HIPCC)
        get_filename_component(BE_HIPCC_REAL "${BE_HIPCC}" REALPATH)
        get_filename_component(BE_ROCM_BIN_DIR "${BE_HIPCC_REAL}" DIRECTORY)
        get_filename_component(BE_ROCM_ROOT "${BE_ROCM_BIN_DIR}" DIRECTORY)
        find_library(BE_AMDHIP64 amdhip64 HINTS "${BE_ROCM_ROOT}/lib" /opt/rocm/lib ENV ROCM_PATH PATH_SUFFIXES lib)
        if(NOT BE_AMDHIP64)
            message(STATUS "hipcc found but libamdhip64 missing: building the CPU-only HIP library")
        endif()
    else()
        message(STATUS "hipcc not found: building the CPU-only HIP library")
    endif()
endif()

if(BE_HIP_BUILD_GPU AND BE_HIPCC)
    set(BE_HIP_OFFLOAD_FLAGS "")
    foreach(arch IN LISTS BE_HIP_ARCHS)
        list(APPEND BE_HIP_OFFLOAD_FLAGS "--offload-arch=${arch}")
    endforeach()
endif()

if(BE_HIP_BUILD_GPU AND BE_HIPCC AND BE_AMDHIP64)
    get_filename_component(BE_ROCM_LIB_DIR "${BE_AMDHIP64}" DIRECTORY)
    set(BE_HIP_COMMON_HEADERS
        "${BE_HIP_SRC_DIR}/kernels/q8_0_gemv.h"
        "${BE_HIP_SRC_DIR}/kernels/dense_ops.h"
        "${BE_HIP_SRC_DIR}/kernels/qwen4_ops.h"
        "${BE_HIP_SRC_DIR}/kernels/qwen4_model_ops.h"
        "${BE_HIP_SRC_DIR}/gguf_q8_reader.h"
        "${BE_HIP_SRC_DIR}/gguf_split_reader.h"
        "${BE_HIP_SRC_DIR}/hip_model_base.h"
        "${BE_HIP_SRC_DIR}/hip_dense_model.h"
        "${BE_HIP_SRC_DIR}/hip_qwen4_ple.h"
        "${BE_HIP_SRC_DIR}/hip_qwen4_model.h")
    foreach(src kernels/q8_0_gemv.hip kernels/dense_ops.hip kernels/qwen4_ops.hip
                kernels/qwen4_model_ops.hip hip_dense_model.hip hip_qwen4_model.hip)
        get_filename_component(stem "${src}" NAME_WE)
        set(obj "${CMAKE_CURRENT_BINARY_DIR}/be_hip_${stem}.o")
        add_custom_command(
            OUTPUT "${obj}"
            COMMAND "${BE_HIPCC}" -x hip -std=c++17 -O3 -fPIC -fvisibility=hidden -Wall -Wextra -Werror
                    ${BE_HIP_OFFLOAD_FLAGS}
                    -I "${BE_HIP_SRC_DIR}" -I "${BE_HIP_SRC_DIR}/kernels" -I "${BE_HIP_INCLUDE_DIR}"
                    -c "${BE_HIP_SRC_DIR}/${src}" -o "${obj}"
            DEPENDS "${BE_HIP_SRC_DIR}/${src}" ${BE_HIP_COMMON_HEADERS}
            COMMENT "Compiling ${src} with hipcc (${BE_HIP_ARCHS})"
            VERBATIM)
        list(APPEND BE_HIP_GPU_OBJS "${obj}")
    endforeach()
    set_source_files_properties(${BE_HIP_GPU_OBJS} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
    set(BE_HIP_HAS_GPU 1)
endif()

add_library(bloodengine_hip SHARED hip_engine_abi_v2.cpp ${BE_HIP_GPU_OBJS})
target_include_directories(bloodengine_hip PUBLIC "${BE_HIP_INCLUDE_DIR}" PRIVATE "${BE_HIP_SRC_DIR}")
target_compile_options(bloodengine_hip PRIVATE -O3 -Wall -Wextra -Werror -fvisibility=hidden)
target_compile_definitions(bloodengine_hip PRIVATE BE_HIP_HAS_GPU=${BE_HIP_HAS_GPU})
if(BE_HIP_HAS_GPU)
    target_link_libraries(bloodengine_hip PRIVATE "${BE_AMDHIP64}")
    set_target_properties(bloodengine_hip PROPERTIES
        BUILD_RPATH "${BE_ROCM_LIB_DIR}"
        INSTALL_RPATH "${BE_ROCM_LIB_DIR}")
    message(STATUS "libbloodengine_hip: GPU dense Q8_0 + Qwen4 MoE/GDN/PLE models enabled (${BE_HIP_ARCHS}, ${BE_AMDHIP64})")
endif()

# The real ABI layer against a CPU fake of DenseModel (defined in the test): never touches a GPU.
add_executable(be_hip_config_test tests/hip_config_test.cpp hip_engine_abi_v2.cpp)
target_include_directories(be_hip_config_test PRIVATE "${BE_HIP_INCLUDE_DIR}" "${BE_HIP_SRC_DIR}")
target_compile_definitions(be_hip_config_test PRIVATE BE_HIP_CONFIG_TEST_DOUBLE=1)
target_compile_options(be_hip_config_test PRIVATE -Wall -Wextra -Werror)

enable_testing()
add_test(NAME be_hip_config_test COMMAND be_hip_config_test)

add_executable(be_hip_q8_0_host_test tests/hip_q8_0_host_test.cpp)
target_include_directories(be_hip_q8_0_host_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/kernels")
target_compile_options(be_hip_q8_0_host_test PRIVATE -Wall -Wextra -Werror)
add_test(NAME be_hip_q8_0_host_test COMMAND be_hip_q8_0_host_test)

add_executable(be_hip_gguf_reader_test tests/hip_gguf_reader_test.cpp)
target_include_directories(be_hip_gguf_reader_test PRIVATE "${BE_HIP_SRC_DIR}" "${BE_HIP_SRC_DIR}/kernels")
target_compile_options(be_hip_gguf_reader_test PRIVATE -Wall -Wextra -Werror)
add_test(NAME be_hip_gguf_reader_test COMMAND be_hip_gguf_reader_test)

add_executable(be_hip_gguf_split_test tests/hip_gguf_split_test.cpp)
target_include_directories(be_hip_gguf_split_test PRIVATE "${BE_HIP_SRC_DIR}" "${BE_HIP_SRC_DIR}/kernels")
target_compile_options(be_hip_gguf_split_test PRIVATE -Wall -Wextra -Werror)
add_test(NAME be_hip_gguf_split_test COMMAND be_hip_gguf_split_test)

add_executable(be_hip_qwen4_ple_test tests/hip_qwen4_ple_test.cpp)
target_include_directories(be_hip_qwen4_ple_test PRIVATE "${BE_HIP_SRC_DIR}" "${BE_HIP_SRC_DIR}/kernels")
target_compile_options(be_hip_qwen4_ple_test PRIVATE -Wall -Wextra -Werror)
add_test(NAME be_hip_qwen4_ple_test COMMAND be_hip_qwen4_ple_test)

find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME be_hip_zero_spill_self_test
             COMMAND "${Python3_EXECUTABLE}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_zero_spill.py"
                     --self-test)
endif()

if(BE_HIP_BUILD_GPU)
    if(BE_HIPCC)
        set(BE_HIP_BENCH_OUT "${CMAKE_CURRENT_BINARY_DIR}/be_hip_stream_bench")
        add_custom_command(
            OUTPUT "${BE_HIP_BENCH_OUT}"
            COMMAND "${BE_HIPCC}" -x hip -O3 -Wall -Wextra -Werror ${BE_HIP_OFFLOAD_FLAGS}
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip_stream_bench.hip" -o "${BE_HIP_BENCH_OUT}"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip_stream_bench.hip"
            COMMENT "Building HIP STREAM benchmark (${BE_HIP_ARCHS})"
            VERBATIM)
        add_custom_target(be_hip_stream_bench_build ALL DEPENDS "${BE_HIP_BENCH_OUT}")

        # Q8_0 GEMV correctness/benchmark binary (GPU; not registered as a ctest).
        set(BE_HIP_Q8_SRC "${CMAKE_CURRENT_SOURCE_DIR}/kernels/q8_0_gemv.hip")
        set(BE_HIP_Q8_TEST_SRC "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip_q8_0_gemv_test.hip")
        set(BE_HIP_Q8_OUT "${CMAKE_CURRENT_BINARY_DIR}/be_hip_q8_0_gemv_test")
        add_custom_command(
            OUTPUT "${BE_HIP_Q8_OUT}"
            COMMAND "${BE_HIPCC}" -x hip -O3 -Wall -Wextra -Werror ${BE_HIP_OFFLOAD_FLAGS}
                    -I "${CMAKE_CURRENT_SOURCE_DIR}/kernels"
                    "${BE_HIP_Q8_SRC}" "${BE_HIP_Q8_TEST_SRC}" -o "${BE_HIP_Q8_OUT}"
            DEPENDS "${BE_HIP_Q8_SRC}" "${BE_HIP_Q8_TEST_SRC}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/q8_0_gemv.h"
            COMMENT "Building HIP Q8_0 GEMV test (${BE_HIP_ARCHS})"
            VERBATIM)
        add_custom_target(be_hip_q8_0_gemv_test_build ALL DEPENDS "${BE_HIP_Q8_OUT}")

        if(Python3_Interpreter_FOUND)
            list(GET BE_HIP_ARCHS 0 BE_HIP_FIRST_ARCH)
            add_test(NAME be_hip_zero_spill_check
                     COMMAND "${Python3_EXECUTABLE}"
                             "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_zero_spill.py"
                             --hipcc "${BE_HIPCC}" --arch "${BE_HIP_FIRST_ARCH}" --max-lds 0
                             -I "${CMAKE_CURRENT_SOURCE_DIR}"
                             -I "${CMAKE_CURRENT_SOURCE_DIR}/../include"
                             "${BE_HIP_Q8_SRC}")
            # Dense operators use a small fixed LDS footprint (reductions, SDPA merge): no LDS cap.
            add_test(NAME be_hip_dense_ops_zero_spill_check
                     COMMAND "${Python3_EXECUTABLE}"
                             "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_zero_spill.py"
                             --hipcc "${BE_HIPCC}" --arch "${BE_HIP_FIRST_ARCH}"
                             -I "${CMAKE_CURRENT_SOURCE_DIR}/kernels"
                             -I "${CMAKE_CURRENT_SOURCE_DIR}/../include"
                             "${CMAKE_CURRENT_SOURCE_DIR}/kernels/dense_ops.hip")
            # Qwen4 / MoE / GDN / mHC operators: 0 scratch, 0 SGPR/VGPR spills across all 25 kernels.
            add_test(NAME be_hip_qwen4_ops_zero_spill_check
                     COMMAND "${Python3_EXECUTABLE}"
                             "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_zero_spill.py"
                             --hipcc "${BE_HIPCC}" --arch "${BE_HIP_FIRST_ARCH}"
                             -I "${CMAKE_CURRENT_SOURCE_DIR}/kernels"
                             -I "${CMAKE_CURRENT_SOURCE_DIR}/../include"
                             "${CMAKE_CURRENT_SOURCE_DIR}/kernels/qwen4_ops.hip")
            # Qwen4 model glue operators (tile_embed, split_q_gate, ple_apply): 0 spills / 0 scratch.
            add_test(NAME be_hip_qwen4_model_ops_zero_spill_check
                     COMMAND "${Python3_EXECUTABLE}"
                             "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_zero_spill.py"
                             --hipcc "${BE_HIPCC}" --arch "${BE_HIP_FIRST_ARCH}"
                             -I "${CMAKE_CURRENT_SOURCE_DIR}/kernels"
                             -I "${CMAKE_CURRENT_SOURCE_DIR}/../include"
                             "${CMAKE_CURRENT_SOURCE_DIR}/kernels/qwen4_model_ops.hip")
        endif()

        # Dense operator correctness suite (GPU; not registered as a ctest).
        set(BE_HIP_DENSE_SRC "${CMAKE_CURRENT_SOURCE_DIR}/kernels/dense_ops.hip")
        set(BE_HIP_DENSE_TEST_SRC "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip_dense_ops_test.hip")
        set(BE_HIP_DENSE_OUT "${CMAKE_CURRENT_BINARY_DIR}/be_hip_dense_ops_test")
        add_custom_command(
            OUTPUT "${BE_HIP_DENSE_OUT}"
            COMMAND "${BE_HIPCC}" -x hip -O3 -Wall -Wextra -Werror ${BE_HIP_OFFLOAD_FLAGS}
                    -I "${CMAKE_CURRENT_SOURCE_DIR}/kernels"
                    "${BE_HIP_DENSE_SRC}" "${BE_HIP_DENSE_TEST_SRC}" -o "${BE_HIP_DENSE_OUT}"
            DEPENDS "${BE_HIP_DENSE_SRC}" "${BE_HIP_DENSE_TEST_SRC}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/dense_ops.h"
            COMMENT "Building HIP dense ops test (${BE_HIP_ARCHS})"
            VERBATIM)
        add_custom_target(be_hip_dense_ops_test_build ALL DEPENDS "${BE_HIP_DENSE_OUT}")

        # Qwen4 / MoE / GDN / mHC operator correctness & roofline suite (GPU; not registered as a ctest).
        set(BE_HIP_Q4_SRC "${CMAKE_CURRENT_SOURCE_DIR}/kernels/qwen4_ops.hip")
        set(BE_HIP_Q4_TEST_SRC "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip_qwen4_ops_test.hip")
        set(BE_HIP_Q4_OUT "${CMAKE_CURRENT_BINARY_DIR}/be_hip_qwen4_ops_test")
        add_custom_command(
            OUTPUT "${BE_HIP_Q4_OUT}"
            COMMAND "${BE_HIPCC}" -x hip -O3 -Wall -Wextra -Werror ${BE_HIP_OFFLOAD_FLAGS}
                    -I "${CMAKE_CURRENT_SOURCE_DIR}/kernels"
                    "${BE_HIP_Q4_SRC}" "${BE_HIP_Q4_TEST_SRC}" -o "${BE_HIP_Q4_OUT}"
            DEPENDS "${BE_HIP_Q4_SRC}" "${BE_HIP_Q4_TEST_SRC}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/qwen4_ops.h"
                    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/q8_0_gemv.h"
            COMMENT "Building HIP Qwen4 MoE/GDN/mHC ops test (${BE_HIP_ARCHS})"
            VERBATIM)
        add_custom_target(be_hip_qwen4_ops_test_build ALL DEPENDS "${BE_HIP_Q4_OUT}")
    else()
        message(STATUS "hipcc not found: skipping be_hip_stream_bench")
    endif()
endif()

if(BE_HIP_HAS_GPU)
    # End-to-end C ABI parity against a CPU FP64 model (GPU; not registered as a ctest).
    add_executable(be_hip_e2e_parity_test tests/hip_e2e_parity_test.cpp)
    target_include_directories(be_hip_e2e_parity_test PRIVATE "${BE_HIP_SRC_DIR}" "${BE_HIP_INCLUDE_DIR}")
    target_compile_options(be_hip_e2e_parity_test PRIVATE -O2 -Wall -Wextra -Werror)
    target_link_libraries(be_hip_e2e_parity_test PRIVATE bloodengine_hip)

    # End-to-end 3-shard Qwen4 (MoE/GDN/mHC/PLE/QSA) C ABI parity test (GPU; not a ctest).
    add_executable(be_hip_qwen4_e2e_test tests/hip_qwen4_e2e_test.cpp)
    target_include_directories(be_hip_qwen4_e2e_test PRIVATE "${BE_HIP_SRC_DIR}" "${BE_HIP_INCLUDE_DIR}")
    target_compile_options(be_hip_qwen4_e2e_test PRIVATE -O2 -Wall -Wextra -Werror)
    target_link_libraries(be_hip_qwen4_e2e_test PRIVATE bloodengine_hip)
endif()
