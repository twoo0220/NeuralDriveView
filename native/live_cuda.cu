#include "live_cuda.h"
#include "live_road.cuh"
#include "live_surface.cuh"
#include "live_background.cuh"
#include "live_ground_fill.cuh"
#include "live_overlap.cuh"
#include "live_temporal.cuh"
#include "live_stability.cuh"
#include "live_motion.cuh"
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <stdexcept>
#include <string>
#include <utility>

namespace ndv {
namespace {
constexpr int width = 336, height = 196, pixels = width*height;
constexpr int threads = 256;
constexpr unsigned blocks(unsigned n) { return (n+threads-1)/threads; }

// Only temporary values live here. Every generation, sort and gather is
// enqueued on the same stream. A later phase may overwrite the entire block.
struct GenerationWork {
    overlap::Match matches[LiveCuda::cameraCount];
    float depth[2][LiveCuda::cameraCount];
    unsigned char rgb[3*LiveCuda::cameraCount];
    motion::Flow flows[motion::count];
    stability::Region regions[6*stability::tiles];
    float roadScales[6*maxRoadHistory], bands[12], cameraScales[6], scaleVotes[6];
};

// CUB temporary storage follows the four arrays at a cudaMalloc-aligned offset.
struct alignas(256) OrderWork {
    unsigned keys[LiveCuda::capacity], sortedKeys[LiveCuda::capacity];
    unsigned ids[LiveCuda::capacity], sortedIds[LiveCuda::capacity];
};

void check(cudaError_t err, const char* where) {
    if (err != cudaSuccess) throw std::runtime_error(std::string(where)+": "+cudaGetErrorString(err));
}

using V = float3;
__device__ V operator+(V a,V b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
__device__ V operator*(V a,float b) { return {a.x*b,a.y*b,a.z*b}; }
__device__ float dot(V a,V b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
__device__ V cross(V a,V b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
__device__ V rotate(const float* r,V p) {
    return {r[0]*p.x+r[1]*p.y+r[2]*p.z, r[4]*p.x+r[5]*p.y+r[6]*p.z, r[8]*p.x+r[9]*p.y+r[10]*p.z};
}

__device__ float4 quaternion(V x,V y,V z) {
    float4 q;
    if (x.x+y.y+z.z>0) q={y.z-z.y,z.x-x.z,x.y-y.x,1+x.x+y.y+z.z};
    else if (x.x>y.y && x.x>z.z) q={1+x.x-y.y-z.z,y.x+x.y,z.x+x.z,y.z-z.y};
    else if (y.y>z.z) q={x.y+y.x,1-x.x+y.y-z.z,z.y+y.z,z.x-x.z};
    else q={x.z+z.x,y.z+z.y,1-x.x-y.y+z.z,x.y-y.x};
    const float k=rsqrtf(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w);
    return {q.x*k,q.y*k,q.z*k,q.w*k};
}

__device__ float linear(unsigned char c) {
    float x=c/255.f;
    return x<=.04045f ? x/12.92f : powf((x+.055f)/1.055f,2.4f);
}

struct Tangent {
    float dz;
    bool edge, behind;
};

// Inverse depth is affine along an image row or column on a plane. Estimate
// dz per pixel from either side, rejecting stencils that straddle two faces.
__device__ Tangent tangent(const float* p,const unsigned char* rgb,int i,int stride,int n) {
    const float d=*p;
    const float left=i>0 ? p[-stride] : 0.f, right=i+1<n ? p[stride] : 0.f;
    const bool l=fabsf(d-left)<.07f*d, r=fabsf(d-right)<.07f*d;
    const float a=l ? d/left-1.f : 0.f, b=r ? 1.f-d/right : 0.f;
    const float steep=fmaxf(fabsf(a),fabsf(b));
    const bool consistent=l && r && fabsf(a-b)<=.003f+.18f*steep;
    if (consistent && steep<.012f)
        return {.5f*d*(a+b),false,false};

    const float ll=i>=2 ? p[-2*stride] : 0.f, rr=i+2<n ? p[2*stride] : 0.f;
    const bool okL=l && (fabsf(a)<.004f ||
        (ll>.3f && fabsf(d/ll-1.f-2*a)<.004f+.25f*fabsf(a)));
    const bool okR=r && (fabsf(b)<.004f ||
        (rr>.3f && fabsf(1.f-d/rr-2*b)<.004f+.25f*fabsf(b)));
    if (consistent && okL && okR) return {.5f*d*(a+b),false,false};
    float dz=0;
    if (okL && okR) {
        const int ca=surface::contrast(rgb,rgb-3*stride), cb=surface::contrast(rgb,rgb+3*stride);
        if (abs(ca-cb)>20) dz=ca<cb ? a : b;
        else if (a*b>0) dz=fabsf(a)<fabsf(b) ? a : b;
    } else if (okL || okR) dz=okL ? a : b;
    const bool edge=!l || !r || steep>=.012f;
    const bool behind=(left>.3f && left<.93f*d) || (right>.3f && right<.93f*d);
    return {d*dz,edge,behind};
}

__global__ void generateScene(Gaussian* scene, const __grid_constant__ LiveInput input,const SceneStats* stats,
                              const float* original) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=LiveCuda::cameraCount) return;
    // A second pass rebuilds only the corrected background. Preserve motion
    // adjustments and the original surface axes everywhere else.
    if (original && original[i]==input.depth[i]) return;
    const int channel=i/pixels, u=i%width, v=(i%pixels)/width;
    const auto& cam=input.cameras[channel];
    const float* r=cam.pose;
    const float scale=1.f+stats->scaleChange;
    const float d=input.depth[i]*scale;
    scene[i].opacity=0;
    if (!(d>.3f && d<100.f)) return;
    const V ray{(u-cam.cx)/cam.fx,(v-cam.cy)/cam.fy,1.f};
    const V p=rotate(r,ray*d)+V{r[3],r[7],r[11]};
    if (fabsf(p.y)<1.15f && p.x>-1.3f && p.x<4.f && p.z>.1f && p.z<2.2f) return;
    const auto rgb=input.rgb+3*i;
    const auto du=tangent(input.depth+i,rgb,u,1,width);
    const auto dv=tangent(input.depth+i,rgb,v,width,channel==4 ? surface::rearRows : height);
    const bool edge=du.edge || dv.edge;
    V a=rotate(r,ray*(scale*du.dz)+V{d/cam.fx,0,0});
    V b=rotate(r,ray*(scale*dv.dz)+V{0,d/cam.fy,0});
    // Fill a small disocclusion across the silhouette on its far side only.
    // Increase the corresponding tangent before computing the principal axes.
    const float support=fminf(.20f,2.f*d/fmaxf(cam.fx,cam.fy));
    if (du.behind) a=a*fmaxf(1.f,support*rsqrtf(dot(a,a))/.85f);
    if (dv.behind) b=b*fmaxf(1.f,support*rsqrtf(dot(b,b))/.85f);
    const V normal=cross(a,b);
    const float area=sqrtf(dot(normal,normal));
    if (!(area>1.e-10f)) return;
    // Principal axes of the surface Jacobian, matching the offline geometry.
    float s,c;
    sincosf(.5f*atan2f(2*dot(a,b),dot(a,a)-dot(b,b)),&s,&c);
    const V major=a*c+b*s;
    const float length=sqrtf(dot(major,major));
    const V x=major*(1/length), z=normal*(1/area);
    const float4 q=quaternion(x,cross(z,x),z);
    const float sy=fminf(.45f,fmaxf(.003f,.85f*area/length));
    const float limit=(du.behind || dv.behind) ? 2.4f : edge ? 1.75f : d>45.f ? 3.f : 6.f;
    const float sx=fminf(fminf(limit*sy,.6f),fmaxf(sy,.85f*length));
    scene[i]={p.x-1.38f,p.y,p.z,.96f, q.x,q.y,q.z,q.w,
              sx,sy,.45f*sy,edge ? .78f : 1.f,
              linear(rgb[0]),linear(rgb[1]),linear(rgb[2]),cam.seconds};
}

// Culling and gathering must see exactly the same intermediate pose.
// Compute it in registers, keeping both observations immutable. Only
// camera samples have temporal links, so one ground grid is sufficient.
struct RenderView {
    const Gaussian *scene, *previous, *ground;
    const TemporalLink* links;
    const unsigned char *streak, *mask, *priorMask;
    TransitionPose pose;

    __device__ const Gaussian& at(unsigned i) const {
        return i<LiveCuda::cameraCount ? scene[i] : ground[i-LiveCuda::cameraCount];
    }
    __device__ __forceinline__ Gaussian compose(unsigned i) const;
};

__device__ __forceinline__ Gaussian RenderView::compose(unsigned i) const {
    auto g=at(i);
    if (pose.weight<=0) return g;
    if (i<LiveCuda::cameraCount) {
        const auto link=links[i];
        if (mask[i] || (link.prior>=0 && priorMask[link.prior])) return g;
        // Only the static correspondences accepted by temporal fusion may
        // borrow appearance. Never copy an old silhouette into a new frame.
        if (streak[i]) {
            const auto& old=previous[link.prior];
            g.r+=pose.weight*(old.r-g.r);
            g.g+=pose.weight*(old.g-g.g);
            g.b+=pose.weight*(old.b-g.b);
            const V shift=temporal::normal(g)*(pose.weight*link.offset);
            g.x+=shift.x; g.y+=shift.y; g.z+=shift.z;
        }
    }
    // Move current surfaces and restored pavement in the same planar frame.
    // Rotating both the centre and the axes preserves each Gaussian's shape.
    const float s=pose.sinHalf, c=pose.cosHalf;
    const float sn=2*s*c, cs=1-2*s*s;
    const float x=g.x, y=g.y;
    // Use the same rounding order for the sort key and the final centre.
    g.x=fmaf(cs,x,-sn*y)+pose.x;
    g.y=fmaf(cs,y,sn*x)+pose.y;
    const float qx=g.qx, qz=g.qz;
    g.qx=c*qx-s*g.qy; g.qy=c*g.qy+s*qx;
    g.qz=c*qz+s*g.qw; g.qw=c*g.qw-s*qz;
    return g;
}

__device__ float project(V p,const float* axis) {
    return p.x*axis[0]+p.y*axis[1]+p.z*axis[2];
}

constexpr unsigned backgroundBit=0x80000000u;
__global__ void keyScene(RenderView scene,LiveView view,unsigned* keys,unsigned* ids,unsigned* count,
                         unsigned active,const unsigned* background,unsigned total) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=total) return;
    const bool extra=i>=active;
    unsigned id=i;
    if (extra) id=i-active<LiveCuda::cameraCount/16 ? background[i-active] : 0xffffffffu;
    unsigned key=0;
    if (id!=0xffffffffu && scene.at(id).opacity>0) {
        const auto g=scene.compose(id);
        V p{g.x-view.eye[0],g.y-view.eye[1],g.z-view.eye[2]};
        const float z=project(p,view.forward);
        const float* k=view.projection;
        if (z>k[2] && z<k[3] && fabsf(project(p,view.right)*k[0])<=1.351f*z &&
            fabsf(project(p,view.down)*k[1])<=1.351f*z) {
            // Back to front: road, supplemental background, original surfaces.
            // Preserve depth ordering within each camera layer.
            key=id>=LiveCuda::cameraCount ? 0xffffffffu :
                __float_as_uint(z) | (extra ? backgroundBit : 0u);
        }
    }
    keys[i]=key;
    ids[i]=id | (extra ? backgroundBit : 0u);
    // Positive float bits sort in depth order. Culled entries go last.
    static_assert(LiveCuda::capacity%32==0 && LiveCuda::cameraCount%32==0 && threads%32==0);
    const unsigned mask=__ballot_sync(0xffffffffu,key!=0);
    if ((threadIdx.x&31)==0 && mask) atomicAdd(count,__popc(mask));
}

// A patch seen nearly edge-on by its source camera can become a long streak
// from another Orbit angle. Tighten the screen-space limit gradually for
// distant surfaces. Keep a minimum aspect ratio to avoid opening cracks.
__device__ void limitProjectedAxis(Gaussian& g,const LiveView& view,bool refineDistance) {
    if (g.sx<=1.5f*g.sy) return;
    const float farWeight=refineDistance ?
        __saturatef((g.x*g.x+g.y*g.y+g.z*g.z-100.f)/384.f) : 0.f;
    const float floor=(2-.5f*farWeight)*g.sy;
    if (g.sx<=floor) return;
    const V p{g.x-view.eye[0],g.y-view.eye[1],g.z-view.eye[2]};
    const float z=project(p,view.forward);
    const V axis{1-2*(g.qy*g.qy+g.qz*g.qz),
                 2*(g.qx*g.qy+g.qw*g.qz),2*(g.qx*g.qz-g.qw*g.qy)};
    const float dz=project(axis,view.forward)/z;
    const float u=project(axis,view.right)-project(p,view.right)*dz;
    const float v=project(axis,view.down)-project(p,view.down)*dz;
    const float stretch=view.projection[1]*sqrtf(u*u+v*v);
    const float limit=(.028f-.014f*farWeight)*z;
    if (stretch*g.sx>limit) g.sx=fmaxf(floor,limit/stretch);
}

__global__ void gather(RenderView scene,const unsigned* ids,Gaussian* out,const unsigned* count,
                       const unsigned char* highlight,LiveView view,bool refineDistance) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=*count) return;
    const bool extra=(ids[i]&backgroundBit)!=0;
    const unsigned id=ids[i]&~backgroundBit;
    auto g=scene.compose(id);
    if (extra) {
        // A soft underlay covers a few source pixels without lengthening
        // already stretched axes or changing the measured centre and colour.
        const float radius=fminf(.30f,3.5f*g.sy);
        g.sx=fmaxf(g.sx,radius);
        g.sy=fmaxf(g.sy,radius);
        g.opacity*=.60f;
    }
    if (id<LiveCuda::cameraCount) limitProjectedAxis(g,view,refineDistance);
    if (highlight && id<LiveCuda::cameraCount && highlight[id]) {
        g.r=1.f;
        g.g=highlight[id]==2 ? .04f : .65f;
        g.b=.01f;
    }
    out[i]=g;
}
} // namespace

LiveCuda::LiveCuda(bool profile) {
    try {
        int least, greatest;
        check(cudaDeviceGetStreamPriorityRange(&least,&greatest),"priority");
        check(cudaStreamCreateWithPriority(&stream,cudaStreamNonBlocking,greatest),"stream");
        if (profile)
            for (auto event : {&start,&generated,&ordering,&ordered,&waiting,&acquired})
                check(cudaEventCreate(event),"profile event");
        check(cudaMalloc(&scene,cameraCount*sizeof(Gaussian)),"camera scene");
        check(cudaMalloc(&previous,cameraCount*sizeof(Gaussian)),"previous camera scene");
        check(cudaMalloc(&ground,roadSide*roadSide*sizeof(Gaussian)),"ground grid");
        check(cudaMalloc(&background,backgroundSlots*sizeof(unsigned)),"background tiles");
        check(cudaMalloc(&links,cameraCount*sizeof(TemporalLink)),"temporal links");
        check(cudaMalloc(&streak,cameraCount),"matched pixels");
        check(cudaMalloc(&priorStreak,cameraCount),"previous matches");
        for (auto dst : {&luma,&priorLuma,&mask,&priorMask})
            check(cudaMalloc(dst,cameraCount),"motion images");
        for (auto dst : {&tracks,&priorTracks})
            check(cudaMalloc(dst,motion::count*sizeof(motion::Track)),"motion tracks");
        check(cudaMalloc(&floorCells,4*road::cells*sizeof(road::Cell)),"ground colour fields");
        check(cudaMalloc(&edgeBalance,sizeof(overlap::Balance)),"overlap histograms");
        check(cudaMalloc(&counters,sizeof(stats)),"scene counters");
        check(cudaMallocHost(&readback,sizeof(stats)),"pinned scene counters");
        check(cudaEventCreateWithFlags(&countReady,cudaEventDisableTiming),"count event");
        check(cudaMemsetAsync(counters,0,sizeof(stats),stream),"initialize counters");
        unsigned* empty=nullptr;
        check(cub::DeviceRadixSort::SortPairsDescending(nullptr,bytes,empty,empty,empty,empty,
                                                         capacity,0,32,stream),"sort size");
        check(cudaMalloc(&workspace,std::max(sizeof(GenerationWork),sizeof(OrderWork)+bytes)),"live workspace");
    } catch (...) { reset(); throw; }
}

void LiveCuda::reset() noexcept {
    if (stream) cudaStreamSynchronize(stream);
    for (auto event : {start,generated,ordering,ordered,waiting,acquired})
        if (event) cudaEventDestroy(event);
    cudaFree(workspace);
    if (countReady) cudaEventDestroy(countReady);
    if (readback) cudaFreeHost(readback);
    cudaFree(counters);
    cudaFree(scene);
    cudaFree(previous);
    cudaFree(ground);
    cudaFree(background);
    cudaFree(links);
    cudaFree(streak);
    cudaFree(priorStreak);
    cudaFree(mask);
    cudaFree(priorMask);
    cudaFree(luma);
    cudaFree(priorLuma);
    cudaFree(tracks);
    cudaFree(priorTracks);
    cudaFree(floorCells);
    cudaFree(edgeBalance);
    if (stream) cudaStreamDestroy(stream);
}

LiveCuda::~LiveCuda() { reset(); }

void LiveCuda::generate(const LiveInput& input, bool groundFill, bool edgeFill, bool motionShape) {
    if (input.historyCount>maxRoadHistory) throw std::invalid_argument("Too many road observations");
    std::swap(previous,scene);
    std::swap(priorStreak,streak);
    std::swap(priorLuma,luma);
    std::swap(priorMask,mask);
    std::swap(priorTracks,tracks);
    check(cudaMemsetAsync(counters,0,sizeof(stats),stream),"clear fusion counters");
    // Work on private buffers. Road history keeps the original inference tensors.
    auto* work=static_cast<GenerationWork*>(workspace);
    float* surfaceDepth=work->depth[0];
    float* backgroundDepth=work->depth[1];
    auto* bands=work->bands;
    auto* cameraScales=work->cameraScales;
    auto* scaleVotes=work->scaleVotes;
    auto* alignedRgb=work->rgb;
    auto* overlapMatches=work->matches;
    auto* flows=work->flows;
    auto* regions=work->regions;
    auto* roadScales=work->roadScales;
    surface::roadBands<<<12,threads,0,stream>>>(input,bands);
    check(cudaGetLastError(),"ground reference");
    surface::cameraScales<<<1,1,0,stream>>>(bands,cameraScales);
    check(cudaGetLastError(),"camera scale");
    surface::refine<<<blocks(cameraCount),threads,0,stream>>>(input,cameraScales,surfaceDepth);
    check(cudaGetLastError(),"refine depth");
    LiveInput refined=input;
    refined.depth=surfaceDepth;
    const bool continuous=lastIndex && input.previousIndex==lastIndex && input.index>lastIndex;
    const float gap=input.cameras[1].seconds-rig.cameras[1].seconds;
    transition=continuous ? LiveTransition::between(gap,input.toPrevious,stabilizeBackground) : LiveTransition{};
    interpolating=false;
    if (continuous) {
        temporal::scaleVotes<<<6,threads,0,stream>>>(previous,rig,refined,scaleVotes);
        check(cudaGetLastError(),"camera scale estimates");
        temporal::commonScale<<<1,1,0,stream>>>(scaleVotes,&counters->scaleChange);
        check(cudaGetLastError(),"depth scale stabilization");
    }
    // First establish the common metric scale. Both directions of every
    // overlap must use that scale and the same unmodified surface estimates.
    CameraRig current{};
    for (int c=0;c<6;++c) current.cameras[c]=input.cameras[c];
    check(cudaMemsetAsync(edgeBalance->histogram,0,sizeof(edgeBalance->histogram),stream),"clear overlap histograms");
    overlap::match<true><<<blocks(cameraCount),threads,0,stream>>>(refined,counters,nullptr,edgeBalance);
    check(cudaGetLastError(),"overlap survey");
    overlap::solve<<<overlap::edges,4,0,stream>>>(edgeBalance,current,continuous);
    check(cudaGetLastError(),"camera balance");
    overlap::balanceEdges<<<blocks(cameraCount),threads,0,stream>>>(edgeBalance,surfaceDepth,input.rgb,alignedRgb);
    check(cudaGetLastError(),"edge balancing");
    refined.rgb=alignedRgb;
    overlap::match<false><<<blocks(cameraCount),threads,0,stream>>>(refined,counters,overlapMatches,nullptr);
    check(cudaGetLastError(),"camera reprojection");
    overlap::apply<<<blocks(cameraCount),threads,0,stream>>>(overlapMatches,surfaceDepth,input.rgb,alignedRgb);
    check(cudaGetLastError(),"camera overlap correction");
    active=cameraCount;
    generateScene<<<blocks(cameraCount),threads,0,stream>>>(scene,refined,counters,nullptr);
    check(cudaGetLastError(),"generate");
    motion::grayscale<<<blocks(cameraCount),threads,0,stream>>>(input.rgb,luma);
    check(cudaGetLastError(),"motion luminance");
    if (continuous) {
        motion::measure<<<blocks(motion::count*32),threads,0,stream>>>(scene,previous,luma,priorLuma,rig,refined,flows);
        check(cudaGetLastError(),"motion search");
        motion::associate<<<blocks(motion::count),threads,0,stream>>>(flows,priorTracks,tracks,rig,refined,counters);
        check(cudaGetLastError(),"motion association");
        motion::classify<<<blocks(cameraCount),threads,0,stream>>>(
            tracks,flows,refined,mask,scene,previous,priorMask,rig,counters,motionShape);
        check(cudaGetLastError(),"motion mask and shape");
    } else {
        check(cudaMemsetAsync(streak,0,cameraCount,stream),"reset temporal matches");
        check(cudaMemsetAsync(mask,0,cameraCount,stream),"reset motion mask");
        check(cudaMemsetAsync(tracks,0,motion::count*sizeof(motion::Track),stream),"reset tracks");
    }
    if (refineDistance) {
        background::regularize<<<blocks(cameraCount),threads,0,stream>>>(refined,counters,mask,backgroundDepth);
        check(cudaGetLastError(),"background inverse depth");
        std::swap(surfaceDepth,backgroundDepth);
        refined.depth=surfaceDepth;
        generateScene<<<blocks(cameraCount),threads,0,stream>>>(scene,refined,counters,backgroundDepth);
        check(cudaGetLastError(),"background surface axes");
    }
    if (continuous) {
        if (stabilizeBackground && transition.duration>0) {
            stability::estimate<<<6*stability::tiles,stability::side*stability::side,0,stream>>>(
                scene,previous,rig,refined,mask,priorMask,links,regions);
            check(cudaGetLastError(),"static depth consensus");
            stability::correct<<<blocks(cameraCount),threads,0,stream>>>(
                scene,surfaceDepth,links,regions,current,rig,luma,priorLuma);
            check(cudaGetLastError(),"static geometry stabilization");
        }
        temporal::match<<<blocks(cameraCount),threads,0,stream>>>(scene,previous,links,rig,input);
        check(cudaGetLastError(),"temporal matching");
        temporal::fuse<<<blocks(cameraCount),threads,0,stream>>>(scene,previous,links,streak,priorStreak,counters,mask,priorMask);
        check(cudaGetLastError(),"temporal fusion");
    }
    useBackground=edgeFill;
    if (edgeFill) {
        overlap::backgroundTiles<<<blocks(cameraCount),threads,0,stream>>>(
            refined,scene,overlapMatches,mask,counters,background);
        check(cudaGetLastError(),"occluded background");
    }
    lastIndex=input.index;
    rig=current;
    const bool hasHistory=input.historyCount>=2;
    const bool reuseFloor=floorReady && transition.duration>0;
    floorReady=groundFill;
    if (!hasHistory && !groundFill) return;
    if (hasHistory) {
        road::estimateRatios<<<6*input.historyCount,threads,0,stream>>>(input,roadScales);
        check(cudaGetLastError(),"ground ratios");
        road::restore<<<blocks(roadSide*roadSide),threads,0,stream>>>(ground,input,roadScales);
        check(cudaGetLastError(),"ground reprojection");
    }
    if (groundFill) {
        auto* guides=floorCells+road::cells;
        auto* oldField=floorCells+(2+floorSlot)*road::cells;
        floorSlot^=1;
        auto* field=floorCells+(2+floorSlot)*road::cells;
        LiveInput floorInput=input;
        floorInput.rgb=alignedRgb; // match the displayed colours, keep raw depth for band tests
        road::sampleFloor<<<blocks(road::cells),threads,0,stream>>>(floorInput,bands,mask,floorCells,
                                                                 guides,hasHistory ? ground : nullptr);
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
        road::fillFloor<<<blocks(roadSide*roadSide),threads,0,stream>>>(ground,field,input.cameras[1].seconds,
                                                                     hasHistory,floorAnchor);
        check(cudaGetLastError(),"ground fill");
    }
    active=sceneCapacity;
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
    const RenderView render{scene,previous,ground,links,streak,mask,priorMask,pose};
    auto* work=static_cast<OrderWork*>(workspace);
    auto* scratch=static_cast<unsigned char*>(workspace)+sizeof(OrderWork);
    unsigned* count=&counters->visible;
    check(cudaMemsetAsync(count,0,sizeof(unsigned),stream),"clear count");
    const unsigned total=active+(useBackground ? backgroundSlots : 0);
    keyScene<<<blocks(total),threads,0,stream>>>(render,view,work->keys,work->ids,count,active,background,total);
    check(cudaGetLastError(),"depth keys");
    // keyScene is the last writer to the counters. All borrowed input
    // tensors have also been consumed. Sort and gather use private data.
    check(cudaMemcpyAsync(readback,counters,sizeof(stats),cudaMemcpyDeviceToHost,stream),"scene counters");
    check(cudaEventRecord(countReady,stream),"count ready");
    auto available=bytes;
    check(cub::DeviceRadixSort::SortPairsDescending(scratch,available,work->keys,work->sortedKeys,
                                                     work->ids,work->sortedIds,
                                                     total,0,32,stream),"depth sort");
    gather<<<blocks(total),threads,0,stream>>>(render,work->sortedIds,out,count,showMotion ? mask : nullptr,view,refineDistance);
    check(cudaGetLastError(),"gather");
    if (ordered) check(cudaEventRecord(ordered,stream),"ordering end");
    check(cudaEventSynchronize(countReady),"visible count");
    stats=*readback;
    return stats.visible;
}
} // namespace ndv
