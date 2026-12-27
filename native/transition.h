#pragma once
#include "drive.h"
#include "vehicle.h"

namespace ndv {
// One frame in flight, rebuilt with the swapchain. Both camera layers
// stay on the device for the full-screen composite.
class Transition {
public:
    Transition(PhysicalDevice gpu, Device device, RenderPass output, Extent2D extent,
               PipelineLayout cameraLayout, const GaussianRenderer& renderer);
    void render(CommandBuffer cmd, const Camera& camera, const Drive::View& view) const;
    void resolve(CommandBuffer cmd, float weight) const;
private:
    struct Target {
        Attachment color, surface, depth;
        UniqueFramebuffer frame;
        Target(PhysicalDevice gpu, Device device, RenderPass pass, Extent2D size);
    };
    Extent2D size;
    PipelineLayout cameraLayout;
    UniqueRenderPass pass;
    Target primary, secondary;
    Vehicle car;
    UniquePipeline splats;
    UniqueSampler sampler;
    UniqueDescriptorSetLayout textures;
    UniqueDescriptorPool pool;
    DescriptorSet set;
    UniquePipelineLayout layout;
    UniquePipeline composite;
};
} // namespace ndv
