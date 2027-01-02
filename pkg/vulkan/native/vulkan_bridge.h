/*
 * vulkan_bridge.h — asks the system's Vulkan loader which devices there are.
 *
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_VULKAN_BRIDGE_H
#define BLOODENGINE_VULKAN_BRIDGE_H

#include "../../../native/include/bloodengine_abi.h"

/* Describe Vulkan device `index`. `device_count` is filled in even when this one can't run the engine.
 * sm_or_core_count holds the VkPhysicalDeviceType. BE_ERR_UNAVAILABLE: no loader, no driver, no such device,
 * or a device without Vulkan 1.1 compute. */
int32_t be_vulkan_probe_index(uint32_t index, be_device_info_t *out_info);

#endif /* BLOODENGINE_VULKAN_BRIDGE_H */
