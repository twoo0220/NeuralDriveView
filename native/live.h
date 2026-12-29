#pragma once
#include "live_input.h"
#include "gaussian_renderer.h"
#include <chrono>
#include <memory>

namespace ndv {
struct LiveTiming {
    using Clock = std::chrono::steady_clock;
    static double since(Clock::time_point start) {
        return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    }
    double gap{}, pacing{}, fence{}, acquire{}, poll{}, cudaHost{}, submit{}, present{}, previousGpu{}, signal{};
    double reuseHost{}, generationLead{}, depthToPresent{};
    unsigned visible{};
    float generate{}, handoff{}, sort{};
    unsigned source{};
};
// Semaphores belong to this submission only. A repeated draw of the
// current buffer needs neither an external wait nor a release signal.
struct LiveFrame {
    GaussianRenderer* renderer{};
    Semaphore ready{}, reusable{};
};

// Remains alive across swapchain recreations. The current storage stays
// Vulkan-owned until the submission which switches to the next slot.
struct Live {
    explicit Live(LiveSource& input) : source(input) {}
    LiveSource& source;
    virtual ~Live() = default;
    virtual GaussianRenderer* first() = 0;
    // Exactly once after swapchain acquisition, paired with prepare().
    virtual void stage() = 0;
    virtual LiveFrame prepare(CommandBuffer cmd, const Camera& camera, Extent2D extent) = 0;
    virtual bool presented() = 0;
    unsigned index = 0;
    unsigned captureIndex = 0;
    decltype(LiveCallbacks::capture) capture = nullptr;
    bool rotate = false;
    bool profile = false;
    bool showMotion = false;
    LiveTiming timing{};
};

std::unique_ptr<Live> createLive(PhysicalDevice gpu, Device device, Queue queue, uint32_t family,
                                 LiveSource& source);
} // namespace ndv
