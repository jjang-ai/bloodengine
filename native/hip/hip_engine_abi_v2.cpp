/*
 * hip_engine_abi_v2.cpp — the be_engine_v2_* C ABI skeleton for the HIP (AMD ROCm) backend.
 *
 * PR 1: validates the runtime configuration and reports that model execution is not available yet.
 * Needs no ROCm headers and no GPU.
 *
 * Licensed under the MIT License.
 */
#include "bloodengine_engine_abi.h"

#include <cstdint>
#include <cstdio>
#if defined(__linux__)
#include <unistd.h>
#endif

#define BE_HIP_EXPORT extern "C" __attribute__((visibility("default")))

BE_HIP_EXPORT uint32_t be_engine_v2_abi_version(void) { return BLOODENGINE_ABI_V2; }

BE_HIP_EXPORT int32_t be_engine_v2_create_configured(uint32_t backend_kind, const be_runtime_config_v2_t* cfg,
                                                     be_engine_v2_t** out_engine) {
    if (!out_engine) return BE_ERR_INVALID_ARG;
    *out_engine = nullptr;
    if (!cfg || cfg->abi_version != BLOODENGINE_ABI_V2 || backend_kind != BE_BACKEND_HIP) return BE_ERR_INVALID_ARG;
    const char* dir = reinterpret_cast<const char*>(static_cast<uintptr_t>(cfg->model_dir_ptr));
    if (!dir || !dir[0]) return BE_ERR_INVALID_ARG;
    switch (cfg->prefix_cache_mode) {
    case BE_PREFIX_CACHE_AUTO:
    case BE_PREFIX_CACHE_OFF:
    case BE_PREFIX_CACHE_RAM:
        break;
    case BE_PREFIX_CACHE_SSD:
        std::fprintf(stderr, "BloodEngine HIP: SSD prefix cache is not supported\n");
        return BE_ERR_UNSUPPORTED;
    default:
        return BE_ERR_INVALID_ARG;
    }
    std::fprintf(stderr, "BloodEngine HIP: model execution is not implemented yet (PR 1 skeleton; decode arrives in PR 3)\n");
    return BE_ERR_UNSUPPORTED;
}

BE_HIP_EXPORT int32_t be_engine_v2_create(uint32_t backend_kind, const char* model_dir, uint32_t max_context,
                                          uint32_t max_batch, be_engine_v2_t** out_engine) {
    be_runtime_config_v2_t cfg{};
    cfg.abi_version = BLOODENGINE_ABI_V2;
    cfg.max_context = max_context;
    cfg.max_batch = max_batch;
    cfg.model_dir_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(model_dir));
    return be_engine_v2_create_configured(backend_kind, &cfg, out_engine);
}

BE_HIP_EXPORT void be_engine_v2_destroy(be_engine_v2_t* engine) { (void)engine; }

BE_HIP_EXPORT uint64_t be_process_phys_footprint_bytes(void) {
#if defined(__linux__)
    unsigned long long total = 0, resident = 0;
    if (FILE* f = std::fopen("/proc/self/statm", "r")) {
        const int n = std::fscanf(f, "%llu %llu", &total, &resident);
        std::fclose(f);
        if (n == 2) {
            const long page = sysconf(_SC_PAGESIZE);
            if (page > 0) return static_cast<uint64_t>(resident) * static_cast<uint64_t>(page);
        }
    }
#endif
    return 0;
}
