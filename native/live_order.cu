#include "live_visibility.cuh"
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>
#include <algorithm>

namespace ndv {
using cuda_detail::blocks;
using cuda_detail::threads;
using cuda_detail::check;
using visibility::SortItem;

namespace {
struct Visible {
    __host__ __device__ bool operator()(SortItem item) const { return (item>>32)!=0; }
};

// CUB temporary storage follows the arrays at a cudaMalloc-aligned offset.
struct alignas(256) OrderWork {
    SortItem pairs[LiveCuda::capacity], compact[LiveCuda::capacity];
};
} // namespace

size_t cuda_detail::orderBytes(unsigned* visible, cudaStream_t stream, size_t& scratchBytes) {
    SortItem* empty=nullptr;
    size_t selectBytes=0, sortBytes=0;
    check(cub::DeviceSelect::If(nullptr,selectBytes,empty,empty,visible,
                                LiveCuda::capacity,Visible{},stream),"selection size");
    check(cub::DeviceRadixSort::SortKeysDescending(nullptr,sortBytes,empty,empty,
                                                   LiveCuda::capacity,32,64,stream),"sort size");
    scratchBytes=std::max(sortBytes,selectBytes);
    return sizeof(OrderWork)+scratchBytes;
}

// Classify once per observation. Orbit changes reuse the same tile decisions.
void LiveCuda::classifyLod(bool continuous) {
    const auto* now=&buffers->frames[slot];
    visibility::classifyLod<<<blocks(visibility::tiles),threads,0,stream>>>(
        now->scene,now->mask,continuous ? buffers->links : nullptr,buffers->frames[slot^1].mask,buffers->coarse);
    check(cudaGetLastError(),"LOD tiles");
}

unsigned LiveCuda::order(const LiveView& view, Gaussian* out, bool showMotion, float elapsed) {
    const unsigned visible=orderForVulkan(view,out,showMotion,elapsed);
    check(cudaStreamSynchronize(stream),"ordered Gaussians");
    return visible;
}

unsigned LiveCuda::orderForVulkan(const LiveView& view, Gaussian* out, bool showMotion, float elapsed) {
    if (ordering) check(cudaEventRecord(ordering,stream),"ordering start");
    const auto pose=transition.sample(elapsed);
    interpolating=pose.weight>0;
    const auto* now=&buffers->frames[slot];
    const auto* prior=&buffers->frames[slot^1];
    auto* counters=&buffers->counters;
    const visibility::RenderView render{now->scene,prior->scene,buffers->ground,buffers->links,
                                        now->streak,now->mask,prior->mask,buffers->shifts,
                                        useHandoff ? buffers->owners : nullptr,pose};
    auto* work=static_cast<OrderWork*>(workspace);
    auto* scratch=static_cast<unsigned char*>(workspace)+sizeof(OrderWork);
    const unsigned total=active+(useBackground ? backgroundSlots : 0);
    visibility::keyScene<<<blocks(total),threads,0,stream>>>(
        render,view,work->pairs,useLod ? buffers->coarse : nullptr,active,buffers->background,total);
    check(cudaGetLastError(),"depth keys");
    // Stable compaction and a stable high-word sort preserve source order
    // at equal depth. Reuse the existing host draw-count wait for sort size.
    auto available=sortScratchBytes;
    check(cub::DeviceSelect::If(scratch,available,work->pairs,work->compact,&counters->visible,
                                total,Visible{},stream),"visible selection");
    check(cudaMemcpyAsync(readback,counters,sizeof(stats),cudaMemcpyDeviceToHost,stream),"scene counters");
    check(cudaEventRecord(countReady,stream),"count ready");
    check(cudaEventSynchronize(countReady),"visible count");
    stats=*readback;
    if (stats.visible) {
        available=sortScratchBytes;
        check(cub::DeviceRadixSort::SortKeysDescending(scratch,available,work->compact,work->pairs,
                                                       stats.visible,32,64,stream),"depth sort");
        visibility::gather<<<blocks(stats.visible),threads,0,stream>>>(
            render,work->pairs,out,stats.visible,showMotion ? now->mask : nullptr,view,options.refineDistance);
        check(cudaGetLastError(),"gather");
    }
    if (ordered) check(cudaEventRecord(ordered,stream),"ordering end");
    return stats.visible;
}
} // namespace ndv
