#pragma once
#include <vulkan/vulkan.h>
#include <memory>
namespace ndv { class Cloud; class GaussianRenderer; class Drive; struct Live; }

class OrbitWindow {
public:
    explicit OrbitWindow(VkInstance instance);
    ~OrbitWindow();
    VkSurfaceKHR surface() const;
    void run(VkPhysicalDevice gpu, VkDevice device, VkQueue queue, uint32_t family, bool test,
             const ndv::Cloud* points, bool benchmark, ndv::GaussianRenderer* splats,
             bool withVehicle, ndv::Drive* drive, ndv::Live* live = nullptr);
private:
    struct State;
    std::unique_ptr<State> state;
};
