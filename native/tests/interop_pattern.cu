#include "gaussian.h"
#include <cuda_runtime.h>

namespace ndv {
namespace {
// One splat per 2x2 tile. Distinct centre samples carry both frame and
// spatial IDs, so a stale frame or a misaligned buffer changes the result.
__global__ void pattern(Gaussian* scene, unsigned frame) {
    const unsigned x = threadIdx.x, y = blockIdx.x;
    scene[256*y+x] = Gaussian{
        (2*x+.5f)/256.f-1.f, (2*y+.5f)/256.f-1.f, 1.f, 1.f,
        0.f, 0.f, 0.f, 1.f, .001f, .001f, .001f, 1.f,
        frame/255.f, ((frame+x)&255u)/255.f, (frame^y)/255.f, frame/30.f};
}
} // namespace

cudaError_t writePattern(Gaussian* scene, unsigned frame, cudaStream_t stream) {
    pattern<<<256,256,0,stream>>>(scene,frame);
    return cudaGetLastError();
}
} // namespace ndv
