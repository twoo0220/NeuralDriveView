#pragma once
#include "interop.h"
#include "live.h"
#include "live_cuda.h"

namespace ndv {
// Two slots survive swapchain recreation. The current one stays with Vulkan
// until a submission replaces it, even when a scene reset clears its count.
class LiveExchange {
public:
    LiveExchange(PhysicalDevice gpu, Device device, Queue queue, uint32_t family);
    GaussianRenderer& renderer() { return current ? current->renderer : a.renderer; }
    Gaussian* beginWrite(LiveCuda& cuda);
    LiveFrame publish(CommandBuffer cmd, LiveCuda& cuda, unsigned visible, LiveTiming& timing);
    void prefetch(LiveCuda& cuda, LiveTiming& timing);
private:
    struct Slot {
        SharedGaussians storage;
        GaussianRenderer renderer;
        Slot(PhysicalDevice gpu, Device device, uint32_t family)
            : storage(gpu,device,family,LiveCuda::capacity),
              renderer(gpu,device,storage.buffer(),LiveCuda::capacity) {
            renderer.setOrderedCount(0);
        }
    };
    Slot a,b;
    Slot* current=nullptr;
    Gaussian* writable=nullptr;
    Slot& nextSlot() { return current==&a ? b : a; }
};
} // namespace ndv
