// The few functions this program uses from the NPU's own operating system, declared here so that it builds without an SDK.
//
// Public sources with the same calls and the same request layout:
// - Radxa's video driver (MIT): https://github.com/radxa-pkg/qcom-va-driver, src/cdsp/qurt_abi.h
// - for the matrix unit, rife.cpp (Apache-2.0): https://github.com/playeriv65/rife.cpp, src/engine/vulkan/hexagon/dsp/firmware.h
#pragma once
#include <stddef.h>
#include <stdint.h>

void *memcpy(void *, const void *, size_t);
void *memset(void *, int, size_t);

int HAP_power_set(void *client, void *request);
int compute_resource_attr_init(void *attributes);
int compute_resource_attr_set_vtcm_param(void *attributes, unsigned bytes, unsigned char one_page);
int compute_resource_attr_set_hmx_param(void *attributes, unsigned char on);
void *compute_resource_attr_get_vtcm_ptr(void *attributes);
unsigned compute_resource_acquire(void *attributes, unsigned timeout_us);
int compute_resource_release(unsigned id);
int compute_resource_hmx_lock(unsigned id);
int compute_resource_hmx_unlock(unsigned id);

// A power request: what it is about, then its settings from byte 8.
enum { NPU_POWER_BYTES = 120, NPU_POWER_HVX = 2, NPU_POWER_CLOCKS = 12, NPU_POWER_HMX = 13 };

static inline int npu_switch_on(void *client, uint8_t unit) {
    uint64_t request[NPU_POWER_BYTES / 8];
    uint8_t *byte = (uint8_t *)request;
    memset(request, 0, sizeof request);
    byte[0] = unit;
    byte[8] = 1;
    return HAP_power_set(client, request);
}

// Highest clocks while this program is open, and both the vector units and the matrix unit on.
static inline int npu_full_speed(void *client) {
    uint64_t request[NPU_POWER_BYTES / 8];
    uint8_t *byte = (uint8_t *)request;
    memset(request, 0, sizeof request);
    byte[0] = NPU_POWER_CLOCKS;
    byte[8] = 1;                          // set whether the system may change the clocks: it may not
    byte[10] = 16;                        // performance mode
    byte[16] = 1;                         // core clock: wanted, lowest, highest
    byte[20] = byte[21] = byte[22] = 255; // 255 is the top
    byte[36] = 1;                         // memory clock
    byte[40] = byte[41] = byte[42] = 255;
    byte[84] = byte[85] = 1;              // no sleep states
    int error = HAP_power_set(client, request);
    error |= npu_switch_on(client, NPU_POWER_HVX);
    return error | npu_switch_on(client, NPU_POWER_HMX);
}

// Reserves on-chip memory and the matrix unit. Returns an id, or 0 when another program has them.
static inline unsigned npu_reserve(unsigned bytes, void **memory) {
    uint64_t attributes[20];
    compute_resource_attr_init(attributes);
    compute_resource_attr_set_vtcm_param(attributes, bytes, 1);
    compute_resource_attr_set_hmx_param(attributes, 1);
    const unsigned id = compute_resource_acquire(attributes, 1000000);
    if (id) *memory = compute_resource_attr_get_vtcm_ptr(attributes);
    return id;
}
