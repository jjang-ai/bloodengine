/*
 * hip_config_test.cpp — ABI configuration preflight for the HIP backend; no GPU and no ROCm needed.
 *
 * Licensed under the MIT License.
 */
#include "bloodengine_engine_abi.h"
#include <cstdint>
#include <cstdio>

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); ++failures; } } while (0)

static be_runtime_config_v2_t make_cfg(const char* dir, uint32_t mode) {
    be_runtime_config_v2_t cfg{};
    cfg.abi_version = BLOODENGINE_ABI_V2;
    cfg.max_context = 32;
    cfg.max_batch = 1;
    cfg.prefix_cache_mode = mode;
    cfg.model_dir_ptr = reinterpret_cast<uintptr_t>(dir);
    return cfg;
}

static int32_t run(uint32_t kind, const be_runtime_config_v2_t* cfg, bool* cleared) {
    be_engine_v2_t* e = reinterpret_cast<be_engine_v2_t*>(static_cast<uintptr_t>(0x1));
    const int32_t rc = be_engine_v2_create_configured(kind, cfg, &e);
    *cleared = (e == nullptr);
    return rc;
}

int main() {
    CHECK(be_engine_v2_abi_version() == BLOODENGINE_ABI_V2);
    const char model[] = "no-model-path-needed";
    bool cleared = false;

    be_runtime_config_v2_t ok = make_cfg(model, BE_PREFIX_CACHE_AUTO);
    CHECK(be_engine_v2_create_configured(BE_BACKEND_HIP, &ok, nullptr) == BE_ERR_INVALID_ARG);
    CHECK(run(BE_BACKEND_VULKAN, &ok, &cleared) == BE_ERR_INVALID_ARG && cleared);
    be_runtime_config_v2_t bad = ok;
    bad.abi_version = 1;
    CHECK(run(BE_BACKEND_HIP, &bad, &cleared) == BE_ERR_INVALID_ARG && cleared);
    CHECK(run(BE_BACKEND_HIP, nullptr, &cleared) == BE_ERR_INVALID_ARG && cleared);
    bad = make_cfg(nullptr, BE_PREFIX_CACHE_AUTO);
    CHECK(run(BE_BACKEND_HIP, &bad, &cleared) == BE_ERR_INVALID_ARG && cleared);
    bad = make_cfg("", BE_PREFIX_CACHE_AUTO);
    CHECK(run(BE_BACKEND_HIP, &bad, &cleared) == BE_ERR_INVALID_ARG && cleared);

    const uint32_t bad_modes[] = {999u, UINT32_MAX};
    for (uint32_t m : bad_modes) {
        bad = make_cfg(model, m);
        CHECK(run(BE_BACKEND_HIP, &bad, &cleared) == BE_ERR_INVALID_ARG && cleared);
    }
    bad = make_cfg(model, BE_PREFIX_CACHE_SSD);
    CHECK(run(BE_BACKEND_HIP, &bad, &cleared) == BE_ERR_UNSUPPORTED && cleared);

    const uint32_t good_modes[] = {BE_PREFIX_CACHE_AUTO, BE_PREFIX_CACHE_OFF, BE_PREFIX_CACHE_RAM};
    for (uint32_t m : good_modes) {
        be_runtime_config_v2_t c = make_cfg(model, m);
        CHECK(run(BE_BACKEND_HIP, &c, &cleared) == BE_ERR_UNSUPPORTED && cleared);
    }
    be_engine_v2_t* e = reinterpret_cast<be_engine_v2_t*>(static_cast<uintptr_t>(0x1));
    CHECK(be_engine_v2_create(BE_BACKEND_HIP, model, 32, 1, &e) == BE_ERR_UNSUPPORTED && e == nullptr);

    be_engine_v2_destroy(nullptr);
#if defined(__linux__)
    CHECK(be_process_phys_footprint_bytes() > 0);
#endif
    if (failures) return 1;
    std::printf("hip_config_test: OK\n");
    return 0;
}
