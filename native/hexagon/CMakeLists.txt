# The Hexagon NPU engine for Snapdragon phones. Build it on the phone, in Termux: docs/HEXAGON.md.
cmake_minimum_required(VERSION 3.20)
project(bloodengine_hexagon LANGUAGES CXX)

if(NOT ANDROID)
    message(FATAL_ERROR "The Hexagon engine runs on Android phones only. Build it there, in Termux: see docs/HEXAGON.md.")
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# The program that runs on the NPU, built with plain Clang and LLD. No Hexagon SDK.
find_program(BE_NPU_CLANG clang REQUIRED)
find_program(BE_NPU_LLD ld.lld REQUIRED)
set(BE_NPU_FLAGS --target=hexagon-unknown-elf -mv73 -mhvx -mhvx-length=128B -O3 -G0 -fPIC -fvisibility=hidden -ffreestanding -nostdlibinc -Wall -Wextra -Werror)
set(BE_NPU_PROGRAM "${CMAKE_CURRENT_BINARY_DIR}/libbe_hexagon_npu.so")
set(BE_NPU_OBJECTS "")
file(GLOB BE_NPU_HEADERS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/npu/*.h" "${CMAKE_CURRENT_SOURCE_DIR}/matmul_format.h")
foreach(source matmul division)
    set(object "${CMAKE_CURRENT_BINARY_DIR}/npu_${source}.o")
    add_custom_command(OUTPUT "${object}"
        COMMAND "${BE_NPU_CLANG}" ${BE_NPU_FLAGS} -c "${CMAKE_CURRENT_SOURCE_DIR}/npu/${source}.c" -o "${object}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/npu/${source}.c" ${BE_NPU_HEADERS} COMMENT "Compiling ${source}.c for the NPU" VERBATIM)
    list(APPEND BE_NPU_OBJECTS "${object}")
endforeach()
add_custom_command(OUTPUT "${BE_NPU_PROGRAM}"
    COMMAND "${BE_NPU_LLD}" -m hexagonelf -shared -soname libbe_hexagon_npu.so -T "${CMAKE_CURRENT_SOURCE_DIR}/npu/npu.ld" -z max-page-size=4096 -z norelro
        --hash-style=sysv ${BE_NPU_OBJECTS} -o "${BE_NPU_PROGRAM}"
    DEPENDS ${BE_NPU_OBJECTS} "${CMAKE_CURRENT_SOURCE_DIR}/npu/npu.ld" COMMENT "Linking the NPU program" VERBATIM)
add_custom_target(be_hexagon_npu ALL DEPENDS "${BE_NPU_PROGRAM}")

# Compares the NPU's results with integer arithmetic on the processor.
add_executable(be_hexagon_matmul_test tests/hexagon_matmul_test.cpp)
add_dependencies(be_hexagon_matmul_test be_hexagon_npu)
target_compile_options(be_hexagon_matmul_test PRIVATE -O3 -Wall -Wextra -Werror)
target_link_libraries(be_hexagon_matmul_test PRIVATE dl)
