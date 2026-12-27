#pragma once
#include "gaussian.h"
#include "raster.h"
#include <vector>

namespace ndv {
std::vector<Gaussian> gaussianFixture();
void checkGaussianImage(const std::vector<Gaussian>& data, const Camera& cam, Extent2D size,
                        const std::array<uint8_t,4>* pixels, const float* depth, int yaw);
}
