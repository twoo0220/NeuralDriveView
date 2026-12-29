#include "live_buffers.cuh"
#include <algorithm>

namespace ndv {
using cuda_detail::check;

LiveCuda::LiveCuda(bool profile) {
    try {
        int least, greatest;
        check(cudaDeviceGetStreamPriorityRange(&least,&greatest),"priority");
        check(cudaStreamCreateWithPriority(&stream,cudaStreamNonBlocking,greatest),"stream");
        if (profile)
            for (auto event : {&start,&generated,&ordering,&ordered,&waiting,&acquired})
                check(cudaEventCreate(event),"profile event");
        check(cudaMalloc(&buffers,sizeof(SceneBuffers)),"persistent scene buffers");
        check(cudaMallocHost(&readback,sizeof(stats)),"pinned scene counters");
        check(cudaEventCreateWithFlags(&countReady,cudaEventDisableTiming),"count event");
        check(cudaMemsetAsync(&buffers->counters,0,sizeof(stats),stream),"initialize counters");
        const auto orderSize=cuda_detail::orderBytes(&buffers->counters.visible,stream,sortScratchBytes);
        const auto size=std::max(cuda_detail::generationBytes(),orderSize);
        check(cudaMalloc(&workspace,size),"live workspace");
    } catch (...) { reset(); throw; }
}

void LiveCuda::reset() noexcept {
    if (stream) cudaStreamSynchronize(stream);
    for (auto event : {start,generated,ordering,ordered,waiting,acquired})
        if (event) cudaEventDestroy(event);
    cudaFree(workspace);
    if (countReady) cudaEventDestroy(countReady);
    if (readback) cudaFreeHost(readback);
    cudaFree(buffers);
    if (stream) cudaStreamDestroy(stream);
}

LiveCuda::~LiveCuda() { reset(); }
} // namespace ndv
