cmake_minimum_required(VERSION 3.20)
project(bloodengine_hip LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

option(BE_HIP_BUILD_GPU "Build HIP GPU kernel benchmarks/tests" ON)
set(BE_HIP_ARCHS "gfx90a" CACHE STRING "HIP offload architectures (semicolon separated)")

add_library(bloodengine_hip SHARED hip_engine_abi_v2.cpp)
target_include_directories(bloodengine_hip PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/../include")
target_compile_options(bloodengine_hip PRIVATE -O3 -Wall -Wextra -Werror -fvisibility=hidden)

add_executable(be_hip_config_test tests/hip_config_test.cpp hip_engine_abi_v2.cpp)
target_include_directories(be_hip_config_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../include")
target_compile_options(be_hip_config_test PRIVATE -Wall -Wextra -Werror)

enable_testing()
add_test(NAME be_hip_config_test COMMAND be_hip_config_test)

if(BE_HIP_BUILD_GPU)
    find_program(BE_HIPCC hipcc HINTS /opt/rocm/bin ENV ROCM_PATH PATH_SUFFIXES bin)
    if(BE_HIPCC)
        set(BE_HIP_OFFLOAD_FLAGS "")
        foreach(arch IN LISTS BE_HIP_ARCHS)
            list(APPEND BE_HIP_OFFLOAD_FLAGS "--offload-arch=${arch}")
        endforeach()
        set(BE_HIP_BENCH_OUT "${CMAKE_CURRENT_BINARY_DIR}/be_hip_stream_bench")
        add_custom_command(
            OUTPUT "${BE_HIP_BENCH_OUT}"
            COMMAND "${BE_HIPCC}" -x hip -O3 -Wall -Wextra -Werror ${BE_HIP_OFFLOAD_FLAGS}
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip_stream_bench.hip" -o "${BE_HIP_BENCH_OUT}"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip_stream_bench.hip"
            COMMENT "Building HIP STREAM benchmark (${BE_HIP_ARCHS})"
            VERBATIM)
        add_custom_target(be_hip_stream_bench_build ALL DEPENDS "${BE_HIP_BENCH_OUT}")
    else()
        message(STATUS "hipcc not found: skipping be_hip_stream_bench")
    endif()
endif()
