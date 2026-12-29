#pragma once
#include "live_buffers.cuh"

namespace ndv::visibility {
using grid::width;
using grid::height;
using grid::pixels;
using cuda_detail::V;
using cuda_detail::dot;
using cuda_detail::operator*;

// High word: depth/layer. Low word: source index and display flags.
using SortItem=unsigned long long;

// Culling and gathering must see exactly the same intermediate pose.
// Compute it in registers, keeping both observations immutable. Only
// camera samples have temporal links, so one ground grid is sufficient.
struct RenderView {
    const Gaussian *scene, *previous, *ground;
    const TemporalLink* links;
    const unsigned char *streak, *mask, *priorMask;
    const motion::Shift* shifts;
    const unsigned short* owners;
    TransitionPose pose;

    __device__ const Gaussian& at(unsigned i) const {
        return i<LiveCuda::cameraCount ? scene[i] : ground[i-LiveCuda::cameraCount];
    }
    __device__ __forceinline__ Gaussian compose(unsigned i) const;
};

__device__ __forceinline__ Gaussian RenderView::compose(unsigned i) const {
    auto g=at(i);
    // Both visibility/sort keys and the Vulkan output must see the same
    // compensated position, even when static transitions are disabled.
    if (i<LiveCuda::cameraCount && mask[i]) {
        if (owners && owners[i]) {
            const auto d=shifts[owners[i]-1].delta;
            g.x+=d.x; g.y+=d.y; g.z+=d.z;
        }
        return g;
    }
    if (pose.weight<=0) return g;
    if (i<LiveCuda::cameraCount) {
        const auto link=links[i];
        if (link.prior>=0 && priorMask[link.prior]) return g;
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

// Classify disjoint tiles once per observation. A fixed 4x4 pattern spreads
// the transition over 18..32 metres without changing phase between frames.
static_assert(width%2==0 && height%2==0);
constexpr unsigned tiles=LiveCuda::cameraCount/4;
__global__ void classifyLod(const Gaussian* scene,const unsigned char* mask,
                            const TemporalLink* links,const unsigned char* priorMask,unsigned char* coarse) {
    const unsigned t=blockIdx.x*blockDim.x+threadIdx.x;
    if (t>=tiles) return;
    coarse[t]=0;
    const unsigned x=t%(width/2), y=t/(width/2), base=2*(y*width+x);
    const auto& a=scene[base];
    if (a.opacity<=0) return;
    const unsigned phase=4*((x+2*y)&3)+((2*x+y)&3);
    const float threshold=18.f+14.f*phase/15.f;
    #pragma unroll
    for (unsigned k=0;k<4;++k) {
        const unsigned i=base+(k&1)+(k>>1)*width;
        const auto& b=scene[i];
        if (b.opacity<=0 || b.confidence<.9f || mask[i] || b.sx>1.8f*b.sy ||
            b.x*b.x+b.y*b.y+b.z*b.z<threshold*threshold) return;
        if (links) {
            const int j=links[i].prior;
            if (j==-2 || (j>=0 && priorMask[j])) return;
        }
        if (!k) continue;
        const V delta{a.x-b.x,a.y-b.y,a.z-b.z};
        const float span=(k==3 ? 2.6f : 2.f)*fminf(a.sy,b.sy);
        if (dot(delta,delta)>span*span || dot(temporal::normal(a),temporal::normal(b))<.94f ||
            fabsf(a.r-b.r)>.055f || fabsf(a.g-b.g)>.055f || fabsf(a.b-b.b)>.055f) return;
    }
    coarse[t]=1;
}

// Compose before averaging so that the depth key and the Vulkan centre
// agree throughout a transition. Double the tangent footprint, not thickness.
__device__ Gaussian representative(RenderView scene,unsigned id) {
    auto g=scene.compose(id);
    #pragma unroll
    for (unsigned k=1;k<4;++k) {
        const auto b=scene.compose(id+(k&1)+(k>>1)*width);
        g.x+=b.x; g.y+=b.y; g.z+=b.z;
        g.r+=b.r; g.g+=b.g; g.b+=b.b;
        g.sx+=b.sx; g.sy+=b.sy;
    }
    g.x*=.25f; g.y*=.25f; g.z*=.25f;
    g.r*=.25f; g.g*=.25f; g.b*=.25f;
    g.sx*=.5f; g.sy*=.5f;
    return g;
}

constexpr unsigned backgroundBit=0x80000000u, mergedBit=0x40000000u;
static_assert(LiveCuda::capacity<mergedBit);
__global__ void keyScene(RenderView scene,LiveView view,SortItem* keys,const unsigned char* coarse,
                         unsigned active,const unsigned* background,unsigned total) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=total) return;
    const bool extra=i>=active;
    unsigned id=i;
    if (extra) id=i-active<LiveCuda::cameraCount/16 ? background[i-active] : 0xffffffffu;
    bool merge=false;
    if (coarse && !extra && id<LiveCuda::cameraCount) {
        const unsigned x=id%width,y=id/width;
        if (coarse[(y/2)*(width/2)+x/2]) {
            // Decide for the whole tile, including when Orbit moves closer.
            const unsigned base=id-(x&1)-(y&1)*width;
            const auto& a=scene.at(base);
            const V p{a.x-view.eye[0],a.y-view.eye[1],a.z-view.eye[2]};
            const float z=project(p,view.forward);
            merge=z>12.f && a.sx*view.projection[1]<.012f*z;
            if (merge && base!=id) { keys[i]=0; return; }
        }
    }
    unsigned key=0;
    if (id!=0xffffffffu && scene.at(id).opacity>0) {
        const auto g=merge ? representative(scene,id) : scene.compose(id);
        V p{g.x-view.eye[0],g.y-view.eye[1],g.z-view.eye[2]};
        const float z=project(p,view.forward);
        const float* k=view.projection;
        // gaussian.frag discards outside 3 sigma. Inside the shader's
        // padded frustum the projection Jacobian row norm is bounded by
        // sqrt(k^2 + 1.351^2)/z. Include the wider supplemental underlay.
        float sigma=fmaxf(g.sx,fmaxf(g.sy,g.sz));
        if (extra) sigma=fmaxf(sigma,fminf(.30f,3.5f*g.sy));
        const float edge=(1+view.padding)*z;
        const float u=edge+3.01f*sigma*sqrtf(k[0]*k[0]+1.351f*1.351f);
        const float v=edge+3.01f*sigma*sqrtf(k[1]*k[1]+1.351f*1.351f);
        if (z>k[2] && z<k[3] && fabsf(project(p,view.right)*k[0])<=fminf(u,1.351f*z) &&
            fabsf(project(p,view.down)*k[1])<=fminf(v,1.351f*z)) {
            // Back to front: road, supplemental background, original surfaces.
            // Preserve depth ordering within each camera layer.
            key=id>=LiveCuda::cameraCount ? 0xffffffffu :
                __float_as_uint(z) | (extra ? backgroundBit : 0u);
        }
    }
    keys[i]=(SortItem(key)<<32) | id | (extra ? backgroundBit : 0u) | (merge ? mergedBit : 0u);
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

__global__ void gather(RenderView scene,const SortItem* pairs,Gaussian* out,unsigned count,
                       const unsigned char* highlight,LiveView view,bool refineDistance) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    const unsigned code=static_cast<unsigned>(pairs[i]);
    const bool extra=(code&backgroundBit)!=0;
    const unsigned id=code&~(backgroundBit|mergedBit);
    auto g=(code&mergedBit) ? representative(scene,id) : scene.compose(id);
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
} // namespace ndv::visibility
