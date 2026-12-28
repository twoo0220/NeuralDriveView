#pragma once
#include "live_cuda.h"
#include <cuda_runtime.h>

namespace ndv {
struct TemporalLink {
    int prior; // -1 unavailable, -2 strong change or occlusion
    float offset, weight; // after fusion, offset holds the remaining display correction
};

namespace temporal {
constexpr int width=336, height=196, pixels=width*height;

__device__ inline float3 normal(const Gaussian& g) {
    return {2*(g.qx*g.qz+g.qw*g.qy),2*(g.qy*g.qz-g.qw*g.qx),1-2*(g.qx*g.qx+g.qy*g.qy)};
}

__device__ inline float3 applyRotation(const float* r,float3 v) {
    return {r[0]*v.x+r[1]*v.y+r[2]*v.z,r[4]*v.x+r[5]*v.y+r[6]*v.z,r[8]*v.x+r[9]*v.y+r[10]*v.z};
}

__device__ inline float difference(float a,float b) {
    return fabsf(sqrtf(a)-sqrtf(b));
}

// Project without requiring a static surface at the destination. A moving
// feature may only be visible after applying its measured displacement.
__device__ inline int projectPixel(float3 point,const float* t,const LiveCamera& cam,
                                   int c,float& d,float3& p) {
    p=applyRotation(t,point);
    p.x+=t[3]; p.y+=t[7]; p.z+=t[11];
    // Camera pose is relative to the rear axle.
    const float* r=cam.pose;
    const float x=p.x+1.38f-r[3], y=p.y-r[7], z=p.z-r[11];
    d=r[2]*x+r[6]*y+r[10]*z;
    if (!(d>.5f && d<65.f)) return -1;
    const float u=cam.cx+cam.fx*(r[0]*x+r[4]*y+r[8]*z)/d;
    const float v=cam.cy+cam.fy*(r[1]*x+r[5]*y+r[9]*z)/d;
    if (!(u>=0 && u<width-1 && v>=0 && v<height-1)) return -1;
    return c*pixels+int(v+.5f)*width+int(u+.5f);
}

// Signed residual along the optical axis, in the previous axle frame.
__device__ inline int project(float3 point,const float* t,const LiveCamera& cam,
                              const Gaussian* previous,int c,float& d,float& residual,float3& delta) {
    float3 p;
    const int j=projectPixel(point,t,cam,c,d,p);
    if (j<0) return -1;
    const auto& old=previous[j];
    if (!(old.opacity>0)) return -1;
    delta={old.x-p.x,old.y-p.y,old.z-p.z};
    const float* r=cam.pose;
    residual=r[2]*delta.x+r[6]*delta.y+r[10]*delta.z;
    return j;
}

// Estimate common DA3 depth drift from sparse, similarly coloured rays.
// Each camera contributes one robust vote, irrespective of field of view.
__global__ void scaleVotes(const Gaussian* previous,CameraRig rig,
                           const __grid_constant__ LiveInput input,float* votes) {
    const int c=blockIdx.x;
    const auto& cam=input.cameras[c];
    const auto& oldCam=rig.cameras[c];
    const float dt=cam.seconds-oldCam.seconds;
    if (threadIdx.x==0) votes[c]=0;
    if (!(dt>0 && dt<=.30f)) return;
    __shared__ unsigned bins[201];
    if (threadIdx.x<201) bins[threadIdx.x]=0;
    __syncthreads();
    for (int k=threadIdx.x;k<80*40;k+=blockDim.x) {
        const int u=8+4*(k%80), v=24+4*(k/80);
        const int i=c*pixels+v*width+u;
        const float z=input.depth[i];
        if (!(z>2 && z<45)) continue;
        const float* r=cam.pose;
        float3 p=applyRotation(r,{(u-cam.cx)*z/cam.fx,(v-cam.cy)*z/cam.fy,z});
        p.x+=r[3]-1.38f; p.y+=r[7]; p.z+=r[11];
        float d,residual;
        float3 delta;
        const int j=project(p,input.toPrevious,oldCam,previous,c,d,residual,delta);
        if (j<0 || d<2 || fabsf(residual)>.5f*d) continue;
        const auto& old=previous[j];
        const auto rgb=input.rgb+3*i;
        if (fabsf(rgb[0]/255.f-sqrtf(old.r))>.16f ||
            fabsf(rgb[1]/255.f-sqrtf(old.g))>.16f ||
            fabsf(rgb[2]/255.f-sqrtf(old.b))>.16f) continue;
        atomicAdd(bins+__float2int_rn(100+200*residual/d),1u);
    }
    __syncthreads();
    if (threadIdx.x==0) {
        unsigned total=0, cumulative=0;
        for (unsigned n : bins) total+=n;
        if (total<400) return;
        for (int k=0;k<=200;++k) {
            cumulative+=bins[k];
            if (2*cumulative>=total) {
                votes[c]=.5f+.005f*k;
                break;
            }
        }
    }
}

__global__ void commonScale(const float* votes,float* change) {
    float sorted[6];
    int n=0;
    for (int c=0;c<6;++c) {
        if (votes[c]<=0) continue;
        int j=n++;
        while (j>0 && sorted[j-1]>votes[c]) { sorted[j]=sorted[j-1]; --j; }
        sorted[j]=votes[c];
    }
    if (n<4) return;
    const float median=.5f*(sorted[(n-1)/2]+sorted[n/2]);
    int support=0;
    for (int j=0;j<n;++j) support+=fabsf(sorted[j]-median)<.08f*median;
    // Retain a pull towards each new metric estimate to bound drift.
    if (support>=4) *change=fminf(.20f,fmaxf(-.20f,.70f*(median-1)));
}

__global__ void match(const Gaussian* scene,const Gaussian* previous,TemporalLink* links,
                      CameraRig rig,const __grid_constant__ LiveInput input) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=LiveCuda::cameraCount) return;
    auto& link=links[i];
    link={-1,0,0};
    const int c=i/pixels;
    const auto& cam=rig.cameras[c];
    const auto& g=scene[i];
    const float dt=input.cameras[c].seconds-cam.seconds;
    if (!(dt>0 && dt<=.30f && g.opacity>0)) return;
    const float* t=input.toPrevious;
    float d,residual;
    float3 delta;
    const int j=project({g.x,g.y,g.z},t,cam,previous,c,d,residual,delta);
    if (j<0) return;
    const auto& old=previous[j];
    const float depth=fabsf(residual);
    const float colour=fmaxf(difference(g.r,old.r),fmaxf(difference(g.g,old.g),difference(g.b,old.b)));
    if (depth>fminf(.85f,.08f*d) || colour>.18f) {
        link.prior=-2;
        return;
    }
    if (colour>.12f || g.confidence<.9f || old.confidence<.9f) return;
    const float3 n=applyRotation(t,normal(g)), m=normal(old);
    const float cosine=fabsf(n.x*m.x+n.y*m.y+n.z*m.z);
    const float offset=n.x*delta.x+n.y*delta.y+n.z*delta.z;
    const float limit=fminf(.32f,fmaxf(.045f,3*g.sy));
    if (cosine<.80f || fabsf(offset)>limit) return;
    const float error=colour/.11f, relative=depth/(.06f*d);
    const float weight=.68f*cosine*expf(-dt/.75f)/(1+error*error+relative*relative);
    link={j,offset,weight};
}

// A cluster of changes vetoes even apparently matching pixels on a moving
// silhouette. Missing projections are not evidence of motion.
__device__ inline bool unstable(const TemporalLink* links,int i) {
    const int u=i%width, v=i%pixels/width;
    if (u<2 || u>=width-2 || v<2 || v>=height-2) return true;
    int changed=0;
    for (int y=-2;y<=2;++y)
        for (int x=-2;x<=2;++x)
            changed+=links[i+y*width+x].prior==-2;
    return changed>=5;
}

__global__ void fuse(Gaussian* scene,const Gaussian* previous,TemporalLink* links,
                     unsigned char* streak,const unsigned char* priorStreak,SceneStats* stats,
                     const unsigned char* mask,const unsigned char* priorMask) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=LiveCuda::cameraCount) return;
    const auto link=links[i];
    auto& g=scene[i];
    const bool eligible=link.prior>=0 && !unstable(links,i);
    const bool blend=eligible && !mask[i] && !priorMask[link.prior];
    const bool adjust=blend && priorStreak[link.prior]>0;
    streak[i]=blend;
    bool moved=false;
    float remaining=0;
    if (blend) {
        const auto& old=previous[link.prior];
        g.r+=link.weight*(old.r-g.r);
        g.g+=link.weight*(old.g-g.g);
        g.b+=link.weight*(old.b-g.b);
        // Three successive views are needed for geometry. Never drag points
        // along a surface or shift the centre by more than one minor radius.
        if (adjust) {
            const float shift=fminf(g.sy,fmaxf(-g.sy,link.weight*link.offset));
            const float3 n=normal(g);
            const float x=g.x+shift*n.x, y=g.y+shift*n.y, z=g.z+shift*n.z;
            if (!(fabsf(y)<1.15f && x+1.38f>-1.3f && x+1.38f<4.f && z>.1f && z<2.2f)) {
                g.x=x; g.y=y; g.z=z;
                moved=fabsf(shift)>1.e-6f;
                remaining=fminf(g.sy,fmaxf(-g.sy,link.offset))-shift;
            }
        }
    }
    // Neighbourhood checks read only prior. Each thread owns its offset.
    links[i].offset=remaining;
    const unsigned colours=__ballot_sync(0xffffffffu,blend);
    const unsigned positions=__ballot_sync(0xffffffffu,moved);
    const unsigned excluded=__ballot_sync(0xffffffffu,eligible && !blend);
    if ((threadIdx.x&31)==0) {
        if (excluded) atomicAdd(&stats->excluded,__popc(excluded));
        if (colours) atomicAdd(&stats->fused,__popc(colours));
        if (positions) atomicAdd(&stats->adjusted,__popc(positions));
    }
}
} // namespace temporal
} // namespace ndv
