/*
 * hexagon_bridge.h — asks the phone's own NPU library what the NPU is.
 *
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_HEXAGON_BRIDGE_H
#define BLOODENGINE_HEXAGON_BRIDGE_H

#include "../../../native/include/bloodengine_abi.h"

/* Describe the NPU. compute_major holds the Hexagon version (73 for v73), sm_or_core_count the number of
 * 128-byte vector units and vram_bytes the on-chip memory.
 * BE_ERR_UNAVAILABLE with device_count 1: the NPU library is on this phone, but this process can't load or use it. */
int32_t be_hexagon_probe(be_device_info_t *out_info);

#endif /* BLOODENGINE_HEXAGON_BRIDGE_H */
