#pragma once
#include "live_cuda.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace ndv::cuda_detail {
constexpr int threads = 256;
constexpr unsigned blocks(unsigned n) { return (n+threads-1)/threads; }

inline void check(cudaError_t err, const char* where) {
    if (err != cudaSuccess) throw std::runtime_error(std::string(where)+": "+cudaGetErrorString(err));
}

using V = float3;
__device__ inline V operator*(V a,float b) { return {a.x*b,a.y*b,a.z*b}; }
__device__ inline float dot(V a,V b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
} // namespace ndv::cuda_detail

namespace ndv::temporal {
__device__ inline float3 normal(const Gaussian& g) {
    return {2*(g.qx*g.qz+g.qw*g.qy),2*(g.qy*g.qz-g.qw*g.qx),1-2*(g.qx*g.qx+g.qy*g.qy)};
}
} // namespace ndv::temporal
