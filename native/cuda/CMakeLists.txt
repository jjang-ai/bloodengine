cmake_minimum_required(VERSION 3.24)
project(bloodengine_cuda LANGUAGES C CXX CUDA)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Engine 2: NVIDIA DGX Spark GB10 (sm_121a / sm_121f)
set(BE_SPARK_ARCHS "121a" CACHE STRING "CUDA architectures for DGX Spark GB10")
# Engine 3: DGX Station GB300 / B300 (sm_103a), B200 (sm_100a), RTX PRO 6000 Blackwell (sm_120a)
set(BE_BLACKWELL_ARCHS "100a;103a;120a" CACHE STRING "CUDA architectures for Blackwell Datacenter & Workstation")

option(BE_BUILD_SPARK "Build libbloodengine_cuda_spark.so (GB10 sm_121a)" ON)
option(BE_BUILD_BLACKWELL "Build libbloodengine_cuda_blackwell.so (sm_100a/103a/120a)" ON)

find_library(LIBURING_LIBRARY uring)
find_library(IBVERBS_LIBRARY ibverbs)
# Discover the toolkit selected by CMAKE_CUDA_COMPILER, rather than assuming
# /usr/local/cuda (for example, Arch Linux installs it under /opt/cuda).
find_package(CUDAToolkit REQUIRED)
# Keep the existing explicit CUBLASLT_LIBRARY override (including OFF), but
# retry discovery if an older configure left a NOTFOUND cache value.
if(DEFINED CUBLASLT_LIBRARY AND NOT "${CUBLASLT_LIBRARY}" MATCHES "(^|-)NOTFOUND$")
    set(BE_CUBLASLT_LINK "${CUBLASLT_LIBRARY}")
elseif(TARGET CUDA::cublasLt)
    set(BE_CUBLASLT_LINK CUDA::cublasLt)
endif()

set(BE_CUDA_COMMON_FLAGS
    -O3
    -Xptxas=-v
    -Werror=all-warnings
)

# Warnings for the plain C and C++ files.
set(BE_HOST_WARNING_FLAGS -O3 -Wall -Wextra)

if(WIN32)
    # MSVC host compiler: POSIX calls come from native/include/win32. RoCE and io_uring are Linux only,
    # so spark_roce.cpp and spark_io_uring.c build their own "unavailable" branches.
    set(BE_HOST_WARNING_FLAGS /W3)
    set(BE_WIN32_POSIX_SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/../include/win32/be_win32_posix.c)
    include_directories(BEFORE ${CMAKE_CURRENT_SOURCE_DIR}/../include/win32)
    include_directories(SYSTEM ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    add_compile_definitions(_CRT_DECLARE_NONSTDC_NAMES=0 _CRT_SECURE_NO_WARNINGS _USE_MATH_DEFINES NOMINMAX)
    # nvcc 13.4 reports variables that only some template branches use (177-D, 550-D).
    add_compile_options(
        "$<$<COMPILE_LANGUAGE:C,CXX>:/utf-8;/bigobj;/FI${CMAKE_CURRENT_SOURCE_DIR}/../include/win32/be_win32_posix.h>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-diag-suppress=177,550;-Xcompiler=/utf-8,/bigobj;-include;${CMAKE_CURRENT_SOURCE_DIR}/../include/win32/be_win32_posix.h>"
    )
    set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()

if(BE_BUILD_BLACKWELL AND NOT BE_BUILD_SPARK)
    message(WARNING "BE_BUILD_SPARK=OFF builds the Blackwell kernels without the engine: 'run' and 'serve' "
                    "need libbloodengine_cuda_spark.so on every CUDA card. Leave it ON and set BE_SPARK_ARCHS.")
endif()

set(BE_ALL_BLACKWELL_ARCHS "${BE_BLACKWELL_ARCHS}")
if(BE_BUILD_SPARK)
    list(APPEND BE_ALL_BLACKWELL_ARCHS ${BE_SPARK_ARCHS})
endif()
list(REMOVE_DUPLICATES BE_ALL_BLACKWELL_ARCHS)

if(BE_BUILD_BLACKWELL)
    add_library(bloodengine_cuda_blackwell SHARED
        blackwell/blackwell_backend.cu
        ${BE_WIN32_POSIX_SOURCE}
    )
    target_include_directories(bloodengine_cuda_blackwell PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_CURRENT_SOURCE_DIR}/common
        ${CMAKE_CURRENT_SOURCE_DIR}/blackwell
    )
    set_target_properties(bloodengine_cuda_blackwell PROPERTIES
        CUDA_ARCHITECTURES "${BE_ALL_BLACKWELL_ARCHS}"
    )
    target_compile_options(bloodengine_cuda_blackwell PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:${BE_CUDA_COMMON_FLAGS}>
    )
    target_link_libraries(bloodengine_cuda_blackwell PRIVATE ${CMAKE_DL_LIBS})

    add_executable(be_blackwell_verify blackwell/blackwell_verify.cu ${BE_WIN32_POSIX_SOURCE})
    target_include_directories(be_blackwell_verify PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_CURRENT_SOURCE_DIR}/common
        ${CMAKE_CURRENT_SOURCE_DIR}/blackwell
    )
    set_target_properties(be_blackwell_verify PROPERTIES
        CUDA_ARCHITECTURES "${BE_ALL_BLACKWELL_ARCHS}"
    )
    target_compile_options(be_blackwell_verify PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:${BE_CUDA_COMMON_FLAGS}>
    )
    target_link_libraries(be_blackwell_verify PRIVATE ${CMAKE_DL_LIBS})
elseif(BE_BUILD_SPARK)
    add_executable(be_blackwell_verify blackwell/blackwell_verify.cu ${BE_WIN32_POSIX_SOURCE})
    target_include_directories(be_blackwell_verify PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_CURRENT_SOURCE_DIR}/common
        ${CMAKE_CURRENT_SOURCE_DIR}/blackwell
    )
    set_target_properties(be_blackwell_verify PROPERTIES
        CUDA_ARCHITECTURES "${BE_SPARK_ARCHS}"
    )
    target_compile_options(be_blackwell_verify PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:${BE_CUDA_COMMON_FLAGS}>
    )
    target_link_libraries(be_blackwell_verify PRIVATE ${CMAKE_DL_LIBS})
endif()

if(BE_BUILD_SPARK)
    if(BE_BUILD_BLACKWELL)
        set(BE_SPARK_TARGET_ARCHS "${BE_ALL_BLACKWELL_ARCHS}")
    else()
        set(BE_SPARK_TARGET_ARCHS "${BE_SPARK_ARCHS}")
    endif()

    add_library(bloodengine_cuda_spark SHARED
        spark/spark_backend.cu
        spark/spark_engine.cu
        spark/spark_engine_abi_v2.cpp
        spark/spark_io_uring.c
        spark/spark_roce.cpp
        spark/spark_roce_kernels.cu
        ${BE_WIN32_POSIX_SOURCE}
    )
    target_include_directories(bloodengine_cuda_spark PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_CURRENT_SOURCE_DIR}/../common
        ${CMAKE_CURRENT_SOURCE_DIR}/common
        ${CMAKE_CURRENT_SOURCE_DIR}/spark
        ${CUDAToolkit_INCLUDE_DIRS}
    )
    set_target_properties(bloodengine_cuda_spark PROPERTIES
        CUDA_ARCHITECTURES "${BE_SPARK_TARGET_ARCHS}"
    )
    target_compile_options(bloodengine_cuda_spark PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:${BE_CUDA_COMMON_FLAGS}>
        "$<$<COMPILE_LANGUAGE:C,CXX>:${BE_HOST_WARNING_FLAGS}>"
    )
    if(BE_BUILD_BLACKWELL)
        target_include_directories(bloodengine_cuda_spark PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/blackwell)
        target_link_libraries(bloodengine_cuda_spark PRIVATE bloodengine_cuda_blackwell)
        target_compile_definitions(bloodengine_cuda_spark PRIVATE BE_HAS_BLACKWELL=1)
    endif()
    if(LIBURING_LIBRARY)
        target_link_libraries(bloodengine_cuda_spark PRIVATE ${LIBURING_LIBRARY})
        target_compile_definitions(bloodengine_cuda_spark PRIVATE BE_HAS_LIBURING=1)
    endif()
    if(IBVERBS_LIBRARY)
        target_link_libraries(bloodengine_cuda_spark PRIVATE ${IBVERBS_LIBRARY})
        target_compile_definitions(bloodengine_cuda_spark PRIVATE BE_HAS_IBVERBS=1)
    endif()
    if(BE_CUBLASLT_LINK)
        target_link_libraries(bloodengine_cuda_spark PRIVATE ${BE_CUBLASLT_LINK})
        target_compile_definitions(bloodengine_cuda_spark PRIVATE BE_HAS_CUBLASLT=1)
    endif()

    if(NOT WIN32)
        add_executable(be_roce_bench spark/spark_roce_bench.cpp)
        target_link_libraries(be_roce_bench PRIVATE bloodengine_cuda_spark)
        target_include_directories(be_roce_bench PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/../include
            ${CMAKE_CURRENT_SOURCE_DIR}/spark
        )
    endif()

    add_executable(be_infer_cli spark/be_infer_cli.cpp)
    target_link_libraries(be_infer_cli PRIVATE bloodengine_cuda_spark)
    target_include_directories(be_infer_cli PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_CURRENT_SOURCE_DIR}/spark
    )

    if(WIN32)
        message(STATUS "Not ported to Windows yet: be_roce_bench, be_diffusion_cli, be_audio_cli")
        return()
    endif()

    add_executable(be_diffusion_cli
        spark/spark_diffusion.cu
        spark/spark_io_uring.c
        spark/spark_roce.cpp
        spark/spark_roce_kernels.cu
    )
    target_include_directories(be_diffusion_cli PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_CURRENT_SOURCE_DIR}/common
        ${CMAKE_CURRENT_SOURCE_DIR}/spark
        ${CUDAToolkit_INCLUDE_DIRS}
    )
    set_target_properties(be_diffusion_cli PROPERTIES
        CUDA_ARCHITECTURES "${BE_SPARK_ARCHS}"
    )
    target_compile_options(be_diffusion_cli PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:${BE_CUDA_COMMON_FLAGS}>
        "$<$<COMPILE_LANGUAGE:C,CXX>:${BE_HOST_WARNING_FLAGS}>"
    )
    target_link_libraries(be_diffusion_cli PRIVATE ${CMAKE_DL_LIBS})
    if(LIBURING_LIBRARY)
        target_link_libraries(be_diffusion_cli PRIVATE ${LIBURING_LIBRARY})
        target_compile_definitions(be_diffusion_cli PRIVATE BE_HAS_LIBURING=1)
    endif()
    if(IBVERBS_LIBRARY)
        target_link_libraries(be_diffusion_cli PRIVATE ${IBVERBS_LIBRARY})
        target_compile_definitions(be_diffusion_cli PRIVATE BE_HAS_IBVERBS=1)
    endif()
    if(BE_CUBLASLT_LINK)
        target_link_libraries(be_diffusion_cli PRIVATE ${BE_CUBLASLT_LINK})
        target_compile_definitions(be_diffusion_cli PRIVATE BE_HAS_CUBLASLT=1)
    endif()

    add_executable(be_audio_cli spark/spark_audio.cu)
    target_include_directories(be_audio_cli PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_CURRENT_SOURCE_DIR}/../common
        ${CMAKE_CURRENT_SOURCE_DIR}/common
        ${CMAKE_CURRENT_SOURCE_DIR}/spark
        ${CUDAToolkit_INCLUDE_DIRS}
    )
    set_target_properties(be_audio_cli PROPERTIES
        CUDA_ARCHITECTURES "${BE_SPARK_ARCHS}"
    )
    target_compile_options(be_audio_cli PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:${BE_CUDA_COMMON_FLAGS}>
    )
endif()
