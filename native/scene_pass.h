#pragma once
#include "cloud.h"
#include "transition.h"
#include <optional>

namespace ndv {
struct SceneConfig {
    const Cloud* points;
    GaussianRenderer* splats;
    bool withVehicle;
    bool smooth;
};

// Both targets record the same vehicle, Gaussian and transition commands.
// The caller owns the compatible render pass and target framebuffer.
class ScenePass {
public:
    enum class Target { Window, Offscreen };
    enum class Car { Hidden, Only, First, Last };
    ScenePass(PhysicalDevice gpu, Device device, RenderPass pass, Extent2D extent,
              const SceneConfig& config, Target target);
    void record(CommandBuffer cmd, Framebuffer frame, const Camera& camera, const Drive::View& view,
                ClearColorValue background, Car car, uint32_t firstPlane=0) const;
private:
    RenderPass pass;
    Extent2D size;
    const Cloud* points;
    Target target;
    UniquePipelineLayout layout;
    UniquePipeline pipeline;
    Vehicle vehicle;
    std::optional<Transition> transition;
};
} // namespace ndv
