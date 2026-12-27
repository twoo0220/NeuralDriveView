#pragma once
#include <vulkan/vulkan.hpp>

namespace ndv {
inline constexpr float halfWheelbase = 1.38f;
class Vehicle {
public:
    void create(vk::PhysicalDevice gpu, vk::Device device, vk::RenderPass pass,
                vk::PipelineLayout layout, vk::Extent2D extent, bool layer = false);
    // Uses the camera push constants already set for the environment.
    void draw(vk::CommandBuffer cmd) const;
private:
    vk::UniqueDeviceMemory memory;
    vk::UniqueBuffer buffer;
    vk::UniquePipeline pipeline;
    uint32_t count = 0;
};
} // namespace ndv
