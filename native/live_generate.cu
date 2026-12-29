#include "live_buffers.cuh"
#include "live_gaussian.cuh"
#include "live_road.cuh"
#include "live_surface.cuh"
#include "live_background.cuh"
#include "live_ground_fill.cuh"
#include "live_overlap.cuh"
#include "live_temporal.cuh"
#include "live_stability.cuh"
#include "live_motion.cuh"
#include "live_handoff.cuh"
#include <algorithm>
#include <cmath>
#include <utility>

namespace ndv {
using cuda_detail::blocks;
using cuda_detail::threads;
using cuda_detail::check;

namespace {
struct GenerationWork {
    overlap::Match matches[LiveCuda::cameraCount];
    float depth[2][LiveCuda::cameraCount];
    unsigned char rgb[3*LiveCuda::cameraCount];
    signed char strips[LiveCuda::cameraCount];
    motion::Flow flows[motion::count];
    stability::Region regions[6*stability::tiles];
    float roadScales[6*maxRoadHistory], bands[12], cameraScales[6], scaleVotes[6];
};
} // namespace

size_t cuda_detail::generationBytes() noexcept {
    return sizeof(GenerationWork);
}

void LiveCuda::generate(const LiveInput& input, bool groundFill, bool edgeFill, bool motionShape) {
    if (input.historyCount>maxRoadHistory) throw std::invalid_argument("Too many road observations");
    slot^=1;
    auto* now=&buffers->frames[slot];
    const auto* prior=&buffers->frames[slot^1];
    auto* counters=&buffers->counters;
    check(cudaMemsetAsync(counters,0,sizeof(stats),stream),"clear fusion counters");
    // Work on private buffers. Road history keeps the original inference tensors.
    auto* work=static_cast<GenerationWork*>(workspace);
    float* surfaceDepth=work->depth[0];
    float* backgroundDepth=work->depth[1];

    const bool continuous=lastIndex && input.previousIndex==lastIndex && input.index>lastIndex;
    const float gap=input.cameras[1].seconds-rig.cameras[1].seconds;
    transition=continuous ? LiveTransition::between(gap,input.toPrevious,options.stabilizeBackground) : LiveTransition{};
    interpolating=false;
    CameraRig current{};
    for (int c=0;c<6;++c) current.cameras[c]=input.cameras[c];
    LiveInput refined=input;
    alignCameras(refined,current,continuous);
    if (options.repairSurface) {
        surface::repair<<<blocks(cameraCount),threads,0,stream>>>(refined,counters,backgroundDepth);
        check(cudaGetLastError(),"repair narrow surface recesses");
        std::swap(surfaceDepth,backgroundDepth);
        refined.depth=surfaceDepth;
    }
    active=cameraCount;
    splat::generateScene<<<blocks(cameraCount),threads,0,stream>>>(now->scene,refined,counters,nullptr,nullptr);
    check(cudaGetLastError(),"generate");
    motion::grayscale<<<blocks(cameraCount),threads,0,stream>>>(input.rgb,now->luma);
    check(cudaGetLastError(),"motion luminance");
    if (continuous) {
        motion::measure<<<blocks(motion::count*32),threads,0,stream>>>(
            now->scene,prior->scene,now->luma,prior->luma,rig,refined,work->flows);
        check(cudaGetLastError(),"motion search");
        motion::associate<<<blocks(motion::count),threads,0,stream>>>(
            work->flows,prior->tracks,now->tracks,rig,refined,counters);
        check(cudaGetLastError(),"motion association");
        motion::classify<<<blocks(cameraCount),threads,0,stream>>>(
            now->tracks,work->flows,refined,now->mask,now->scene,prior->scene,prior->mask,rig,counters,motionShape);
        check(cudaGetLastError(),"motion mask and shape");
    } else {
        check(cudaMemsetAsync(now->streak,0,cameraCount,stream),"reset temporal matches");
        check(cudaMemsetAsync(now->mask,0,cameraCount,stream),"reset motion mask");
        check(cudaMemsetAsync(now->tracks,0,motion::count*sizeof(motion::Track),stream),"reset tracks");
    }
    if (options.refineDistance) {
        background::regularize<<<blocks(cameraCount),threads,0,stream>>>(
            refined,counters,now->mask,backgroundDepth,work->strips);
        check(cudaGetLastError(),"background inverse depth");
        std::swap(surfaceDepth,backgroundDepth);
        refined.depth=surfaceDepth;
        splat::generateScene<<<blocks(cameraCount),threads,0,stream>>>(
            now->scene,refined,counters,backgroundDepth,work->strips);
        check(cudaGetLastError(),"background surface axes");
    }
    if (continuous && options.stabilizeBackground && transition.duration>0) {
        stability::estimate<<<6*stability::tiles,stability::side*stability::side,0,stream>>>(
            now->scene,prior->scene,rig,refined,now->mask,prior->mask,buffers->links,work->regions);
        check(cudaGetLastError(),"static depth consensus");
        stability::correct<<<blocks(cameraCount),threads,0,stream>>>(
            now->scene,surfaceDepth,buffers->links,work->regions,current,rig,now->luma,prior->luma);
        check(cudaGetLastError(),"static geometry stabilization");
    }
    if (options.joinSeams) {
        // The second depth plane is now free, including with far refinement off.
        auto* seamShifts=backgroundDepth;
        overlap::estimateSeam<<<blocks(cameraCount),threads,0,stream>>>(
            refined,work->matches,now->scene,now->mask,seamShifts);
        check(cudaGetLastError(),"camera seam geometry");
        overlap::applySeam<<<blocks(cameraCount),threads,0,stream>>>(
            now->scene,surfaceDepth,current,seamShifts,counters);
        check(cudaGetLastError(),"camera seam correction");
    }
    if (continuous) {
        temporal::match<<<blocks(cameraCount),threads,0,stream>>>(now->scene,prior->scene,buffers->links,rig,input);
        check(cudaGetLastError(),"temporal matching");
        temporal::fuse<<<blocks(cameraCount),threads,0,stream>>>(
            now->scene,prior->scene,buffers->links,now->streak,prior->streak,counters,now->mask,prior->mask);
        check(cudaGetLastError(),"temporal fusion");
    }
    useHandoff=continuous && options.motionHandoff;
    if (useHandoff) {
        motion::pairTracks<<<blocks(motion::count),threads,0,stream>>>(
            refined,rig,work->flows,now->tracks,now->scene,prior->scene,now->mask,buffers->shifts);
        check(cudaGetLastError(),"pair moving surfaces");
        motion::assignShift<<<blocks(cameraCount),threads,0,stream>>>(
            refined,now->scene,now->tracks,now->mask,buffers->shifts,buffers->owners,counters);
        check(cudaGetLastError(),"motion handoff");
    }
    useLod=options.lod;
    if (useLod) classifyLod(continuous);
    useBackground=edgeFill;
    if (edgeFill) {
        overlap::backgroundTiles<<<blocks(cameraCount),threads,0,stream>>>(
            refined,now->scene,work->matches,now->mask,counters,buffers->background);
        check(cudaGetLastError(),"occluded background");
    }
    lastIndex=input.index;
    rig=current;
    generateGround(input,groundFill,gap);
}

void LiveCuda::alignCameras(LiveInput& refined, const CameraRig& current, bool continuous) {
    auto* work=static_cast<GenerationWork*>(workspace);
    auto* counters=&buffers->counters;
    auto* edgeBalance=&buffers->edgeBalance;
    auto* surfaceDepth=work->depth[0];
    const auto* rgb=refined.rgb;
    surface::roadBands<<<12,threads,0,stream>>>(refined,work->bands);
    check(cudaGetLastError(),"ground reference");
    surface::cameraScales<<<1,1,0,stream>>>(work->bands,work->cameraScales);
    check(cudaGetLastError(),"camera scale");
    surface::refine<<<blocks(cameraCount),threads,0,stream>>>(refined,work->cameraScales,surfaceDepth);
    check(cudaGetLastError(),"refine depth");
    refined.depth=surfaceDepth;
    if (continuous) {
        temporal::scaleVotes<<<6,threads,0,stream>>>(buffers->frames[slot^1].scene,rig,refined,work->scaleVotes);
        check(cudaGetLastError(),"camera scale estimates");
        temporal::commonScale<<<1,1,0,stream>>>(work->scaleVotes,&counters->scaleChange);
        check(cudaGetLastError(),"depth scale stabilization");
    }
    // First establish the common metric scale. Both directions of every
    // overlap must use that scale and the same unmodified surface estimates.
    check(cudaMemsetAsync(edgeBalance->histogram,0,sizeof(edgeBalance->histogram),stream),"clear overlap histograms");
    overlap::match<true><<<blocks(cameraCount),threads,0,stream>>>(refined,counters,nullptr,edgeBalance);
    check(cudaGetLastError(),"overlap survey");
    overlap::solve<<<overlap::edges,4,0,stream>>>(edgeBalance,current,continuous);
    check(cudaGetLastError(),"camera balance");
    overlap::balanceEdges<<<blocks(cameraCount),threads,0,stream>>>(edgeBalance,surfaceDepth,rgb,work->rgb);
    check(cudaGetLastError(),"edge balancing");
    refined.rgb=work->rgb;
    overlap::match<false><<<blocks(cameraCount),threads,0,stream>>>(refined,counters,work->matches,nullptr);
    check(cudaGetLastError(),"camera reprojection");
    overlap::apply<<<blocks(cameraCount),threads,0,stream>>>(work->matches,surfaceDepth,rgb,work->rgb);
    check(cudaGetLastError(),"camera overlap correction");
}

void LiveCuda::generateGround(const LiveInput& input, bool groundFill, float gap) {
    auto* work=static_cast<GenerationWork*>(workspace);
    const bool hasHistory=input.historyCount>=2;
    const bool reuseFloor=floorReady && transition.duration>0;
    floorReady=groundFill;
    if (!hasHistory && !groundFill) return;
    if (hasHistory) {
        road::estimateRatios<<<6*input.historyCount,threads,0,stream>>>(input,work->roadScales);
        check(cudaGetLastError(),"ground ratios");
        road::restore<<<blocks(roadSide*roadSide),threads,0,stream>>>(buffers->ground,input,work->roadScales);
        check(cudaGetLastError(),"ground reprojection");
    }
    if (groundFill) {
        auto* floorCells=buffers->floorCells[0];
        auto* guides=buffers->floorCells[1];
        auto* oldField=buffers->floorCells[2+floorSlot];
        floorSlot^=1;
        auto* field=buffers->floorCells[2+floorSlot];
        LiveInput floorInput=input;
        floorInput.rgb=work->rgb; // match the displayed colours, keep raw depth for band tests
        road::sampleFloor<<<blocks(road::cells),threads,0,stream>>>(
            floorInput,work->bands,buffers->frames[slot].mask,floorCells,guides,hasHistory ? buffers->ground : nullptr);
        check(cudaGetLastError(),"current ground samples");
        road::estimateFloor<<<blocks(road::cells),threads,0,stream>>>(floorCells,guides,field);
        check(cudaGetLastError(),"ground colour estimate");
        if (reuseFloor) {
            const float* t=input.toPrevious;
            const float yaw=std::atan2(t[4],t[0]);
            const road::Anchor relative{std::cos(yaw),std::sin(yaw),t[3],t[7]};
            const auto a=floorAnchor;
            floorAnchor={a.c*relative.c-a.s*relative.s,a.s*relative.c+a.c*relative.s,
                         a.x+a.c*t[3]-a.s*t[7],a.y+a.s*t[3]+a.c*t[7]};
            const float retention=std::min(.72f,std::exp(-gap/.16f));
            road::stabilizeFloor<<<blocks(road::cells),threads,0,stream>>>(field,oldField,relative,retention);
            check(cudaGetLastError(),"ground colour stabilization");
        } else {
            floorAnchor={};
        }
        road::fillFloor<<<blocks(roadSide*roadSide),threads,0,stream>>>(
            buffers->ground,field,input.cameras[1].seconds,
                                                                     hasHistory,floorAnchor);
        check(cudaGetLastError(),"ground fill");
    }
    active=sceneCapacity;
}
} // namespace ndv
