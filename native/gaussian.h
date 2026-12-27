#pragma once

#include <cmath>
#include <cstddef>
#include <type_traits>

namespace ndv {
// Four vec4 lanes, mirrored in gaussian.vert (std430). Origin: midpoint of axles.
struct alignas(16) Gaussian {
    float x, y, z, opacity;       // metres: +X forward, +Y left, +Z up
    float qx, qy, qz, qw;         // local principal axes -> vehicle, unit quaternion
    float sx, sy, sz, confidence; // one sigma in metres, reliability in [0,1]
    float r, g, b, seconds;       // linear RGB, time relative to scene start

    bool valid() const {
        const auto unit = [](float v) { return v >= 0 && v <= 1; };
        const auto scale = [](float v) { return std::isfinite(v) && v > 0; };
        return std::isfinite(x) && std::isfinite(y) && std::isfinite(z) && unit(opacity)
            && std::abs(qx*qx + qy*qy + qz*qz + qw*qw - 1.f) <= 1e-4f
            && scale(sx) && scale(sy) && scale(sz) && unit(confidence)
            && unit(r) && unit(g) && unit(b) && std::isfinite(seconds) && seconds >= 0;
    }
};

static_assert(std::is_standard_layout_v<Gaussian> && std::is_trivially_copyable_v<Gaussian>);
static_assert(sizeof(float) == 4 && sizeof(Gaussian) == 64 && alignof(Gaussian) == 16);
static_assert(offsetof(Gaussian, x) == 0 && offsetof(Gaussian, opacity) == 12);
static_assert(offsetof(Gaussian, qx) == 16 && offsetof(Gaussian, qw) == 28);
static_assert(offsetof(Gaussian, sx) == 32 && offsetof(Gaussian, confidence) == 44);
static_assert(offsetof(Gaussian, r) == 48 && offsetof(Gaussian, seconds) == 60);
} // namespace ndv
