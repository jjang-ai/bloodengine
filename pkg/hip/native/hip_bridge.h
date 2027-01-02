/*
 * hip_bridge.h — read-only AMD HIP device discovery.
 *
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_HIP_BRIDGE_H
#define BLOODENGINE_HIP_BRIDGE_H

#include "../../../native/include/bloodengine_abi.h"

/* Describe device index using the system HIP runtime. */
int32_t be_hip_probe_index(uint32_t index, be_device_info_t *out_info);

#endif /* BLOODENGINE_HIP_BRIDGE_H */
