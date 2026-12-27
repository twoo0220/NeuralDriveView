#pragma once
#include <vulkan/vulkan.hpp>

namespace ndv {
// The immutable vertex buffer outlives swapchain-dependent pipelines.
class Cloud {
public:
    Cloud(const char* path, vk::PhysicalDevice gpu, vk::Device device, vk::Queue queue, uint32_t family);
    vk::UniquePipeline pipeline(vk::Device device, vk::RenderPass pass,
                                vk::PipelineLayout layout, vk::Extent2D size) const;
    void draw(vk::CommandBuffer cmd) const;
private:
    vk::UniqueDeviceMemory memory;
    vk::UniqueBuffer buffer;
    uint32_t count = 0;
};
}
