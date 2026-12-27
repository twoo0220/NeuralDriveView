#pragma once
#include <cuda_runtime_api.h>
#include <filesystem>
#include <memory>

namespace ndv::depth {
constexpr int views = 6, width = 336, height = 196, pixels = views * height * width;

// Contiguous, FP32, CUDA memory. Each implementation runs on the supplied
// non-default stream. All addresses remain valid until stream completion.
struct Bindings {
    float* image;    // [1,6,3,196,336] normalized RGB
    float* pose;     // [1,6,9] translation, xyzw quaternion, vertical/horizontal FOV
    float* depth;    // [6,196,336] model units
    float* centers;  // [6,3] camera-to-world translations in model units
};
struct IDepthEstimator {
    virtual ~IDepthEstimator() = default;
    virtual void enqueue(const Bindings& io, cudaStream_t stream) = 0;
};
std::unique_ptr<IDepthEstimator> load(const std::filesystem::path& path, int device);
} // namespace ndv::depth
