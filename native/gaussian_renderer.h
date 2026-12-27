#pragma once
#include "gaussian.h"
#include "raster.h"
#include <vector>

namespace ndv {
std::vector<Gaussian> gaussianScene();
struct GaussianFile {
    std::vector<Gaussian> records;
    uint32_t groundCount = 0;
};
GaussianFile loadGaussians(const char* path);

class GaussianRenderer {
public:
    GaussianRenderer(PhysicalDevice gpu, Device device, Queue queue, uint32_t family,
                     const std::vector<Gaussian>& data, uint32_t groundCount = 0,
                     std::vector<uint8_t> motion = {});
    // Preordered, GPU-produced records. The caller owns the storage and
    // must keep it alive through the last submitted draw.
    GaussianRenderer(PhysicalDevice gpu, Device device, Buffer ordered, uint32_t count);
    void setOrderedCount(uint32_t count);
    UniquePipeline pipeline(RenderPass pass, Extent2D size, bool layer = false) const;
    // Single submission in flight. Call after the previous frame's fence.
    void draw(CommandBuffer cmd, const Camera& camera, Extent2D size, Vec vehicle = {});
    size_t submittedCount() const { return prefixCount + order.size(); }
private:
    struct Key { float z; uint32_t index; };
    struct View { Camera camera; Vec viewport, vehicle; };
    static_assert(sizeof(View)==112);
    Device device;
    uint32_t prefixCount;
    uint32_t orderedCapacity = 0;
    void bindStorage(PhysicalDevice gpu, Buffer buffer, size_t count);
    std::vector<uint8_t> motion;
    UniqueDeviceMemory sceneMemory, indexMemory;
    UniqueBuffer sceneBuffer, indices;
    UniqueDescriptorSetLayout setLayout;
    UniqueDescriptorPool pool;
    DescriptorSet set;
    UniquePipelineLayout layout;
    std::vector<Vec> centers;
    std::vector<Key> order, scratch;
    void sortVisible();
    Camera previous{};
};
} // namespace ndv
