cmake_minimum_required(VERSION 3.20)
project(bloodengine_vulkan LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

find_program(GLSLANG_VALIDATOR NAMES glslangValidator glslang REQUIRED)
find_program(SPIRV_VAL spirv-val REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)

file(GLOB BE_VK_SHADERS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.comp")
file(GLOB BE_VK_SHADER_INCLUDES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.glsl")
set(BE_VK_SPV_DIR "${CMAKE_CURRENT_BINARY_DIR}/spv")
set(BE_VK_SPV_HEADER "${CMAKE_CURRENT_BINARY_DIR}/generated/embedded_shaders.h")

add_custom_command(
    OUTPUT "${BE_VK_SPV_HEADER}"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/pack_spv.py"
        --shaders-dir "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        --spv-dir "${BE_VK_SPV_DIR}"
        --out-header "${BE_VK_SPV_HEADER}"
        --glslang "${GLSLANG_VALIDATOR}"
        --spirv-val "${SPIRV_VAL}"
    DEPENDS ${BE_VK_SHADERS} ${BE_VK_SHADER_INCLUDES} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/pack_spv.py"
    COMMENT "Compiling and validating Vulkan SPIR-V compute shaders"
    VERBATIM
)
add_custom_target(be_vulkan_shaders DEPENDS "${BE_VK_SPV_HEADER}")

add_library(bloodengine_vulkan SHARED
    dense_model.cpp
    qwen4_model.cpp
    vision_siglip.cpp
    weights.cpp
    vulkan_engine_abi_v2.cpp
)
add_dependencies(bloodengine_vulkan be_vulkan_shaders)
target_include_directories(bloodengine_vulkan PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../include"
    "${CMAKE_CURRENT_BINARY_DIR}/generated"
)
if(MSVC)
    target_compile_options(bloodengine_vulkan PRIVATE /O2 /W3 /utf-8)
    target_compile_definitions(bloodengine_vulkan PRIVATE _CRT_SECURE_NO_WARNINGS)
    set_target_properties(bloodengine_vulkan PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
else()
    target_compile_options(bloodengine_vulkan PRIVATE -O3 -Wall -Wextra -Werror)
    if(NOT WIN32) # hidden symbols don't get into a MinGW DLL's export table
        target_compile_options(bloodengine_vulkan PRIVATE -fvisibility=hidden)
    endif()
endif()
if(UNIX AND NOT APPLE)
    target_link_libraries(bloodengine_vulkan PRIVATE dl m pthread)
elseif(WIN32)
    target_link_libraries(bloodengine_vulkan PRIVATE psapi)
endif()

# Runs every shader on its own against FP64 arithmetic.
add_executable(be_vulkan_ops_test tests/vulkan_ops_test.cpp dense_model.cpp vision_siglip.cpp weights.cpp)
add_dependencies(be_vulkan_ops_test be_vulkan_shaders)
target_include_directories(be_vulkan_ops_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../include"
    "${CMAKE_CURRENT_BINARY_DIR}/generated"
)
if(MSVC)
    target_compile_options(be_vulkan_ops_test PRIVATE /O2 /W3 /utf-8)
    target_compile_definitions(be_vulkan_ops_test PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(be_vulkan_ops_test PRIVATE -O2 -Wall -Wextra -Werror)
endif()
if(UNIX AND NOT APPLE)
    target_link_libraries(be_vulkan_ops_test PRIVATE dl m)
endif()

# Configuration validation must run even on machines without a Vulkan driver.
# Link the production ABI to a constructor double, never the live model.
add_executable(be_vulkan_config_test tests/vulkan_config_test.cpp vulkan_engine_abi_v2.cpp)
add_dependencies(be_vulkan_config_test be_vulkan_shaders)
target_include_directories(be_vulkan_config_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../include"
    "${CMAKE_CURRENT_BINARY_DIR}/generated"
)
if(MSVC)
    target_compile_options(be_vulkan_config_test PRIVATE /W3 /utf-8)
    target_compile_definitions(be_vulkan_config_test PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(be_vulkan_config_test PRIVATE -Wall -Wextra -Werror)
endif()
if(UNIX AND NOT APPLE)
    target_link_libraries(be_vulkan_config_test PRIVATE dl m pthread)
elseif(WIN32)
    target_link_libraries(be_vulkan_config_test PRIVATE psapi)
endif()
# Qwen4 GDN shaders (conv1d/SiLU, Gated DeltaNet recurrence, gated RMSNorm) against FP64 references.
add_executable(be_vulkan_qwen4_gdn_test tests/vulkan_qwen4_gdn_test.cpp)
add_dependencies(be_vulkan_qwen4_gdn_test be_vulkan_shaders)
target_include_directories(be_vulkan_qwen4_gdn_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../include"
    "${CMAKE_CURRENT_BINARY_DIR}/generated"
)
if(MSVC)
    target_compile_options(be_vulkan_qwen4_gdn_test PRIVATE /O2 /W3 /utf-8)
    target_compile_definitions(be_vulkan_qwen4_gdn_test PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(be_vulkan_qwen4_gdn_test PRIVATE -O2 -Wall -Wextra -Werror)
endif()
if(UNIX AND NOT APPLE)
    target_link_libraries(be_vulkan_qwen4_gdn_test PRIVATE dl m)
endif()

# Vision shaders (LayerNorm, GELU-tanh, bidirectional SDPA, 2D avg-pool, embedding scatter) against FP64 references.
add_executable(be_vulkan_vision_ops_test tests/vulkan_vision_ops_test.cpp)
add_dependencies(be_vulkan_vision_ops_test be_vulkan_shaders)
target_include_directories(be_vulkan_vision_ops_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../include"
    "${CMAKE_CURRENT_BINARY_DIR}/generated"
)
if(MSVC)
    target_compile_options(be_vulkan_vision_ops_test PRIVATE /O2 /W3 /utf-8)
    target_compile_definitions(be_vulkan_vision_ops_test PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(be_vulkan_vision_ops_test PRIVATE -O2 -Wall -Wextra -Werror)
endif()
if(UNIX AND NOT APPLE)
    target_link_libraries(be_vulkan_vision_ops_test PRIVATE dl m)
endif()

enable_testing()
add_test(NAME be_vulkan_config_test COMMAND be_vulkan_config_test)

# The GGUF index and Q8_0 block repacking can be checked without a Vulkan device.
add_executable(be_vulkan_gguf_q8_test tests/vulkan_gguf_q8_test.cpp)
target_include_directories(be_vulkan_gguf_q8_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
if(MSVC)
    target_compile_options(be_vulkan_gguf_q8_test PRIVATE /W3 /utf-8)
    target_compile_definitions(be_vulkan_gguf_q8_test PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(be_vulkan_gguf_q8_test PRIVATE -Wall -Wextra -Werror)
endif()
add_test(NAME be_vulkan_gguf_q8_test COMMAND be_vulkan_gguf_q8_test "${CMAKE_CURRENT_BINARY_DIR}/q8_test_fixture.gguf")
