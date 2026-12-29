#pragma once
#include "live_surface.cuh"

namespace ndv::background {
using surface::width;
using surface::height;
using surface::pixels;

// A narrow foreground strip must have a deeper surface on both sides,
// and continue along its length. A stripe painted on a wall has no relief.
// For shallow steps also require colour contrast against both banks.
__device__ inline int stripWidth(const float* p,const unsigned char* rgb,const unsigned char* mask,
                                 int across,int along) {
    const float d=*p;
    if (!(p[-3*across]>1.01f*d && p[3*across]>1.01f*d)) return 0;
    int extent=1;
    for (int side=-1;side<=1;side+=2) {
        for (int j=1;j<=3;++j) {
            const int k=side*j*across;
            if (mask[k] || !(p[k]>.3f && p[k]<100.f)) return 0;
            if (p[k]>1.01f*d) {
                if (p[k]<1.08f*d && surface::contrast(rgb,rgb+3*k)<32) return 0;
                break;
            }
            ++extent;
            if (fabsf(p[k]-d)>.006f*d || extent>3) return 0;
        }
        for (int j=1;j<=2;++j) {
            const int k=side*j*along;
            if (mask[k] || mask[k-3*across] || mask[k+3*across] || !(fabsf(p[k]-d)<.008f*j*d) ||
                !(p[k-3*across]>1.01f*p[k] && p[k+3*across]>1.01f*p[k])) return 0;
        }
    }
    return extent;
}

// Inverse depth is affine on a plane. Opposite samples cancel the slope
// without assuming that a wall faces the camera or that the road is level.
// Stop both sides at the first unsupported sample, including thin occluders.
__device__ inline void line(const float* depth,const unsigned char* mask,
                            const unsigned char* rgb,int stride,int extent,
                            float& sum,float& weight) {
    if (extent<4) return;
    const float d=*depth;
    float left=0,right=0,offset=0,total=0;
    float lastL=0,lastR=0;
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
        if (jump>.009f &&
            ((fabsf(l-left)>.009f && surface::contrast(rgb-3*k,rgb-3*(k-stride))>32) ||
             (fabsf(r-right)>.009f && surface::contrast(rgb+3*k,rgb+3*(k-stride))>32))) break;
        // Extend only across smooth slopes. A corner or a noisy patch
        // keeps the short filter, even if the depth step is small.
        const float dl=l-left, dr=r-right;
        if (jump>.006f || (j>1 && fmaxf(fabsf(dl-lastL),fabsf(dr-lastR))>.002f) ||
            fabsf(dl+dr)>.004f) extent=min(extent,16);
        if (j>extent) break;
        lastL=dl;
        lastR=dr;
        const float residual=.5f*(l+r);
        if (fabsf(residual)>.055f) break;
        left=l;
        right=r;
        const float w=(1.f+__saturatef((j-16)/12.f))/(1.f+625.f*residual*residual);
        offset+=w*residual;
        total+=w;
    }
    if (total>=3.f) {
        sum+=offset;
        weight+=total;
    }
}

// Input and output must not alias: every line reads the same observation.
__global__ void regularize(const __grid_constant__ LiveInput input,SceneStats* stats,
                           const unsigned char* mask,float* result,signed char* strips) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=LiveCuda::cameraCount) return;
    const float d=input.depth[i], metres=d*(1+stats->scaleChange);
    result[i]=d;
    strips[i]=0;
    if (!(metres>10 && metres<100) || mask[i]) return;
    const int c=i/pixels, u=i%width, v=i%pixels/width;
    const int rows=c==4 ? surface::rearRows : height;
    const auto& cam=input.cameras[c];
    const float* r=cam.pose;
    const float z=r[11]+metres*(r[8]*(u-cam.cx)/cam.fx+r[9]*(v-cam.cy)/cam.fy+r[10]);
    if (z<=.35f || v>=rows) return;
    const auto p=input.depth+i;
    const auto rgb=input.rgb+3*i;
    const int horizontal=min(u,width-1-u), vertical=min(v,rows-1-v);
    if (horizontal>=3 && vertical>=3) {
        const int post=stripWidth(p,rgb,mask+i,1,width);
        const int rail=stripWidth(p,rgb,mask+i,width,1);
        if (post || rail) {
            if (post && rail) return;
            // Positive narrows the horizontal footprint, negative the vertical.
            strips[i]=static_cast<signed char>(post-rail);
            atomicAdd(&stats->strips,1u);
            return;
        }
    }
    float sum=0, weight=0;
    const int reach=16+int(24*__saturatef((metres-14.f)/6.f));
    line(p,mask+i,rgb,1,min(reach,horizontal),sum,weight);
    line(p,mask+i,rgb,width,min(reach,vertical),sum,weight);
    if (weight==0) return;
    const float strength=__saturatef((metres-10.f)/12.f)*__saturatef((z-.35f)/.75f);
    const float delta=fminf(.035f,fmaxf(-.035f,sum/(weight+2.f)));
    const float corrected=d/(1+strength*delta);
    // A small correction must not push a visible patch past the far cutoff.
    if (corrected*(1+stats->scaleChange)<100.f) result[i]=corrected;
}
} // namespace ndv::background
