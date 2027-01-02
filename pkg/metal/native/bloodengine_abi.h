/*
 * bloodengine_abi.h — Unified Clean-Room C11 Backend ABI for BloodEngine.
 *
 * Shared across all three native GPU backends:
 *   1. Apple Silicon Metal (M1–M5 Max/Ultra, Metal 3 & Metal 4 NAX/MPP)
 *   2. NVIDIA DGX Spark (GB10 sm_121a/sm_121f UMA + ConnectX-7 RoCEv2 + io_uring)
 *   3. NVIDIA Blackwell Datacenter & Workstation (DGX Station GB300 / B300 sm_103a/sm_100a + RTX PRO 6000 sm_120a)
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_ABI_H
#define BLOODENGINE_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BLOODENGINE_ABI_VERSION 1u

/* Backend engine identifiers */
typedef enum be_backend_kind_t {
    BE_BACKEND_METAL          = 1,
    BE_BACKEND_CUDA_SPARK     = 2,
    BE_BACKEND_CUDA_BLACKWELL = 3,
    BE_BACKEND_VULKAN         = 4,
    BE_BACKEND_HEXAGON        = 5,
    BE_BACKEND_HIP            = 6,
} be_backend_kind_t;

/* Uniform return codes across all FFI entry points */
typedef enum be_status_t {
    BE_OK                  =  0,
    BE_ERR_UNAVAILABLE     = -1,
    BE_ERR_INVALID_ARG     = -2,
    BE_ERR_ABI_MISMATCH    = -3,
    BE_ERR_ALLOC_FAILED    = -4,
    BE_ERR_COMPILE_FAILED  = -5,
    BE_ERR_DISPATCH_FAILED = -6,
    BE_ERR_COMM_FAILED     = -7,
    BE_ERR_IO_FAILED       = -8,
    BE_ERR_INTERNAL        = -9,
} be_status_t;

/* Feature bitmask reported by backend probes */
#define BE_FEAT_UNIFIED_MEMORY  (1ULL << 0)
#define BE_FEAT_METAL3_SG_MMA   (1ULL << 1)
#define BE_FEAT_METAL4_NAX      (1ULL << 2)
#define BE_FEAT_BLACKWELL_FP4   (1ULL << 3)
#define BE_FEAT_BLACKWELL_MXFP8 (1ULL << 4)
#define BE_FEAT_TCGEN05_TMEM    (1ULL << 5)
#define BE_FEAT_CUDA_GRAPHS     (1ULL << 6)
#define BE_FEAT_ROCEV2_RDMA     (1ULL << 7)
#define BE_FEAT_NVLINK_P2P      (1ULL << 8)
#define BE_FEAT_NVLINK_C2C      (1ULL << 9)
#define BE_FEAT_PCIE_P2P        (1ULL << 10)
#define BE_FEAT_IO_URING_DIRECT (1ULL << 11)
#define BE_FEAT_HOST_MAPPED_OVF (1ULL << 12)

/* Hardware device probe snapshot (flat C layout matching Blood @repr(C)) */
typedef struct be_device_info_t {
    uint32_t abi_version;
    uint32_t backend_kind;        /* be_backend_kind_t */
    uint32_t available;           /* 1 if native GPU backend initialized */
    uint32_t device_count;        /* number of GPUs visible on this host */
    uint32_t compute_major;       /* CUDA SM major (e.g. 12, 10) or Apple GPU gen (13..18) */
    uint32_t compute_minor;       /* CUDA SM minor (e.g. 1 for sm_121, 3 for sm_103) or macOS minor */
    uint32_t sm_or_core_count;    /* CUDA SM count or Apple GPU core count */
    uint32_t unified_memory;      /* 1 for Apple UMA / GB10 UMA / Grace-Blackwell coherent */
    uint32_t has_nax;             /* 1 for verified Apple Metal 4 NAX (excluding g17p) */
    uint32_t current_clock_mhz;   /* live SM/GPU clock when readable, else 0 */
    uint64_t vram_bytes;          /* GPU HBM/GDDR or Metal recommendedMaxWorkingSetSize */
    uint64_t host_ram_bytes;      /* host coherent/system RAM in bytes */
    uint64_t feature_flags;       /* bitmask of BE_FEAT_* */
    uint32_t name_len;            /* valid UTF-8 byte length in name[] */
    uint32_t arch_len;            /* valid UTF-8 byte length in arch[] */
    uint8_t  name[128];           /* ASCII/UTF-8 device name */
    uint8_t  arch[64];            /* e.g. "applegpu_g17s", "sm_121a", "sm_103a", "sm_120a" */
} be_device_info_t;

/* Compute kernel verification result for built-in backend self-tests */
typedef struct be_kernel_probe_t {
    int32_t  status;              /* be_status_t */
    uint32_t elements;            /* elements evaluated */
    double   max_abs_err;         /* max |gpu - cpu_f64_ref| */
    double   elapsed_us;          /* measured GPU execution time in microseconds */
} be_kernel_probe_t;

#ifdef __cplusplus
}
#endif

#endif /* BLOODENGINE_ABI_H */
