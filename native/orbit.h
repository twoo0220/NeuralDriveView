#pragma once
#include "raster.h"
#include <algorithm>
#include <cmath>

namespace ndv {
struct Orbit {
    float yaw = 0, pitch = 32, radius = 9;
    void drag(int dx, int dy) {
        yaw = std::remainder(yaw + dx * .35f, 360.f);
        pitch = std::clamp(pitch + dy * .3f, 10.f, 85.f);
    }
    void zoom(float ticks) {
        radius = std::clamp(radius * std::pow(.88f, ticks), 3.f, 15.f);
    }
    Camera camera(Extent2D extent) const {
        constexpr float rad = 3.14159265f / 180;
        const float c = std::cos(yaw*rad), s = std::sin(yaw*rad);
        const float h = std::cos(pitch*rad), v = std::sin(pitch*rad);
        return {{-radius*h*c, -radius*h*s, .5f+radius*v, 0},
                {s, -c, 0, 0}, {-v*c, -v*s, -h, 0}, {h*c, h*s, -v, 0},
                {1.8f*extent.height/extent.width, 1.8f, .1f, 130.f}};
    }
};

} // namespace ndv
