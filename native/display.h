#pragma once
#include "live.h"
#include "orbit.h"
#include "scene_pass.h"
#include "snapshot.h"

namespace ndv {
class DrivePacer;

// One graphics submission in flight. Recreate all target-dependent resources
// together on resize, without resetting the scene or the live buffer exchange.
class Display {
public:
    Display(PhysicalDevice gpu, Device device, Queue graphics, uint32_t family, SurfaceKHR surface,
            const SurfaceCapabilitiesKHR& caps, SceneConfig config, bool timed, bool capture);
    ~Display();
    // False asks the window to recreate the swapchain.
    bool draw(const Orbit& orbit, Drive* drive, double seconds, Live* live, DrivePacer& pacer, HANDLE depthReady);

    unsigned source=0;
    double gpuMs=0, splatCpuMs=0;
private:
    struct Target {
        Image image;
        UniqueImageView view;
        UniqueFramebuffer frame;
        UniqueSemaphore rendered; // Presentation completes per image, not per submission.
    };
    Result acquire(uint32_t& index, LiveTiming* timing);
    void submit(const Target& target, const LiveFrame& frame, LiveTiming* timing);
    bool present(uint32_t index, Live* live, DrivePacer& pacer, bool prefetch);

    Device device;
    Queue queue;
    SceneConfig config;
    Extent2D size;
    UniqueQueryPool timestamps;
    uint32_t timestampBits = 0;
    double tickMs = 0;
    bool submitted = false;
    UniqueSwapchainKHR swapchain;
    std::unique_ptr<Snapshot> snapshot;
    UniqueRenderPass pass;
    std::optional<ScenePass> scene;
    Attachment depth;
    std::vector<Target> targets;
    UniqueSemaphore acquired;
    UniqueFence done;
    UniqueCommandPool pool;
    CommandBuffer cmd;
};
} // namespace ndv
