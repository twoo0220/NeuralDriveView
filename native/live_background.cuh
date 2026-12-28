#pragma once
#include "live_surface.cuh"

namespace ndv::background {
using surface::width;
using surface::height;
using surface::pixels;

// Inverse depth is affine on a plane. Opposite samples cancel the slope
// without assuming that a wall faces the camera or that the road is level.
// Stop both sides at the first unsupported sample, including thin occluders.
__device__ inline void line(const float* depth,const unsigned char* mask,
                            const unsigned char* rgb,int stride,int extent,
                            float& sum,float& weight) {
    if (extent<4) return;
    const float d=*depth;
    float left=0,right=0,offset=0,total=0;
    for (int j=1;j<=extent;++j) {
        const int k=j*stride;
        if (mask[-k] || mask[k]) break;
        const float a=depth[-k], b=depth[k];
        if (!(a>.3f && b>.3f)) break;
        const float l=d/a-1, r=d/b-1;
        const float jump=fmaxf(fabsf(l-left),fabsf(r-right));
        if (jump>.045f || fmaxf(fabsf(l),fabsf(r))>.22f) break;
        // Respect a colour boundary when it coincides with a depth step.
        // Painted lines with continuous geometry need no special handling.
        if (jump>.016f &&
            ((fabsf(l-left)>.016f && surface::contrast(rgb-3*k,rgb-3*(k-stride))>32) ||
             (fabsf(r-right)>.016f && surface::contrast(rgb+3*k,rgb+3*(k-stride))>32))) break;
        const float residual=.5f*(l+r);
        if (fabsf(residual)>.055f) break;
        left=l;
        right=r;
        const float w=1.f/(1.f+625.f*residual*residual);
        offset+=w*residual;
        total+=w;
    }
    if (total>=3.f) {
        sum+=offset;
        weight+=total;
    }
}

// Input and output must not alias: every line reads the same observation.
__global__ void regularize(const __grid_constant__ LiveInput input,const SceneStats* stats,
                           const unsigned char* mask,float* result) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=LiveCuda::cameraCount) return;
    const float d=input.depth[i], metres=d*(1+stats->scaleChange);
    result[i]=d;
    if (!(metres>10 && metres<100) || mask[i]) return;
    const int c=i/pixels, u=i%width, v=i%pixels/width;
    const int rows=c==4 ? surface::rearRows : height;
    const auto& cam=input.cameras[c];
    const float* r=cam.pose;
    const float z=r[11]+metres*(r[8]*(u-cam.cx)/cam.fx+r[9]*(v-cam.cy)/cam.fy+r[10]);
    if (z<=.35f || v>=rows) return;
    const auto p=input.depth+i;
    const auto rgb=input.rgb+3*i;
    float sum=0, weight=0;
    line(p,mask+i,rgb,1,min(16,min(u,width-1-u)),sum,weight);
    line(p,mask+i,rgb,width,min(16,min(v,rows-1-v)),sum,weight);
    if (weight==0) return;
    const float strength=__saturatef((metres-10.f)/12.f)*__saturatef((z-.35f)/.75f);
    const float delta=fminf(.035f,fmaxf(-.035f,sum/(weight+2.f)));
    const float corrected=d/(1+strength*delta);
    // A small correction must not push a visible patch past the far cutoff.
    if (corrected*(1+stats->scaleChange)<100.f) result[i]=corrected;
}
} // namespace ndv::background
