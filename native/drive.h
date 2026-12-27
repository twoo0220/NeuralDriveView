#pragma once
#include "gaussian_renderer.h"
#include <memory>

namespace ndv {
// Short, preloaded replay. All renderers use the same compatible pipeline layout.
class Drive {
public:
    Drive(const char* path, PhysicalDevice gpu, Device device, Queue queue, uint32_t family);
    double duration() const { return frames.back().time; }
    bool smooth() const { return transitions; }
    GaussianRenderer* first() const { return frames.front().renderer.get(); }
    struct Layer {
        GaussianRenderer* renderer;
        Camera camera;
        unsigned number;
        Vec vehicle;  // axle midpoint and heading in the selected keyframe
    };
    struct View : Layer {
        Layer other{};
        float weight = 0.f;
    };
    View sample(double time, const Camera& egoCamera) const;
private:
    struct Frame {
        double time, x, y, yaw;
        std::unique_ptr<GaussianRenderer> renderer;
    };
    unsigned firstNumber = 0;
    bool transitions = false;
    std::vector<Frame> frames;
};
} // namespace ndv
