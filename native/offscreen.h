#pragma once
#include <vulkan/vulkan.h>

namespace ndv { class Cloud; class GaussianRenderer; class Drive; }
void verifyOffscreen(VkPhysicalDevice gpu, VkDevice device, VkQueue queue, uint32_t family,
                     const ndv::Cloud* points, bool gaussian, ndv::GaussianRenderer* imported,
                     const char* preview, bool withVehicle, ndv::Drive* drive, const char* rgba);
