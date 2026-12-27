#pragma once
#include "live_cuda.h"
#include <cuda_runtime.h>

namespace ndv::road {
constexpr int width=336, height=196, pixels=width*height;
constexpr float pitch=.04f, radius=6.5f;
constexpr unsigned side=LiveCuda::roadSide;

// DA3-Small may put the road above or below the calibrated plane. Estimate
// a robust ratio per source view for rejection only, never rescale the scene.
__global__ void estimateRatios(const __grid_constant__ LiveInput input, float* ratios) {
    const int i=blockIdx.x, camera=i%6;
    const auto& frame=input.history[i/6];
    const float* h=frame.cameras[camera].h;
    // Last row of inverse(H) maps an image pixel to inverse plane depth.
    const float a=h[3]*h[7]-h[4]*h[6], b=h[1]*h[6]-h[0]*h[7], c=h[0]*h[4]-h[1]*h[3];
    const float det=a*h[2]+b*h[5]+c*h[8];
    if (fabsf(det)<1.e-6f) {
        if (!threadIdx.x) ratios[i]=0;
        return;
    }
    __shared__ unsigned bins[80];
    if (threadIdx.x<80) bins[threadIdx.x]=0;
    __syncthreads();
    for (int j=threadIdx.x;j<100*32;j+=blockDim.x) {
        const int u=68+2*(j%100), v=120+2*(j/100);
        const float invZ=(a*u+b*v+c)/det;
        if (invZ<1.f/11 || invZ>1.f/2) continue;
        const float ratio=frame.depth[camera*pixels+v*width+u]*invZ;
        if (ratio>=.15f && ratio<2.f) atomicAdd(&bins[int(40*ratio)],1u);
    }
    __syncthreads();
    if (threadIdx.x==0) {
        unsigned total=0;
        for (unsigned n : bins) total+=n;
        ratios[i]=0;
        if (total<160) return;
        unsigned cumulative=0;
        for (int k=0;k<80;++k) {
            cumulative+=bins[k];
            if (2*cumulative>=total) {
                ratios[i]=(k+.5f)/40.f;
                break;
            }
        }
    }
}

struct Observation {
    float r,g,b,time;
};

__device__ inline float sample(const unsigned char* p, float u, float v) {
    const auto next=p+3*width;
    return (1-v)*((1-u)*p[0]+u*p[3])+v*((1-u)*next[0]+u*next[3]);
}

__device__ inline bool observe(const RoadFrame& frame,const float* ratios,float x,float y,
                               float now,Observation& obs) {
    float best=0;
    for (int c=0;c<6;++c) {
        const auto& cam=frame.cameras[c];
        const float* h=cam.h;
        const float z=h[6]*x+h[7]*y+h[8];
        const float age=now-cam.seconds;
        if (!(age>0 && age<=5 && z>1 && z<15 && ratios[c]>0)) continue;
        const float u=(h[0]*x+h[1]*y+h[2])/z;
        const float v=(h[3]*x+h[4]*y+h[5])/z;
        if (!(u>=1 && u<width-2 && v>=1 && v<(c==4 ? .94f*height-1 : height-2))) continue;
        const int idx=c*pixels+int(v+.5f)*width+int(u+.5f);
        const float ratio=frame.depth[idx]/(z*ratios[c]);
        if (!(ratio>.70f && ratio<1.40f)) continue;
        const float offset=2*u/width-1;
        const float quality=(1-.45f*offset*offset)/z;
        if (quality<=best) continue;
        best=quality;
        const auto p=frame.rgb+3*(c*pixels+int(v)*width+int(u));
        const float du=u-int(u), dv=v-int(v);
        obs={sample(p,du,dv),sample(p+1,du,dv),sample(p+2,du,dv),cam.seconds};
    }
    return best>0; // At most one vote per vehicle position.
}

__device__ inline float linear(float value) {
    const float x=value/255.f;
    return x<=.04045f ? x/12.92f : powf((x+.055f)/1.055f,2.4f);
}

__global__ void restore(Gaussian* road,const __grid_constant__ LiveInput input,const float* ratios) {
    const unsigned id=blockIdx.x*blockDim.x+threadIdx.x;
    if (id>=side*side) return;
    road[id].opacity=0;
    const float x=(id%side+.5f-.5f*side)*pitch, y=(id/side+.5f-.5f*side)*pitch;
    if (x*x+y*y>radius*radius) return;
    const float now=input.cameras[1].seconds; // CAM_FRONT in GRID
    Observation recent{};
    unsigned seen=0, support=0;
    float r=0,g=0,b=0;
    for (unsigned i=0;i<input.historyCount;++i) {
        Observation obs;
        if (!observe(input.history[i],ratios+6*i,x+1.38f,y,now,obs)) continue;
        if (seen==0) recent=obs;
        ++seen;
        // Require support for the most recent observation. A majority of old
        // colours must not resurrect a surface which has since changed.
        if (fabsf(obs.r-recent.r)>24 || fabsf(obs.g-recent.g)>24 || fabsf(obs.b-recent.b)>24) continue;
        ++support;
        r+=obs.r;
        g+=obs.g;
        b+=obs.b;
        if (support==4) break;
    }
    if (support<2 || (seen>=5 && support<3)) return;
    const float fade=fminf(1.f,5.f-(now-recent.time));
    const float confidence=fade*(support>=3 ? .9f : .72f);
    road[id]={x,y,0,.96f, 0,0,0,1, pitch*.92f,pitch*.92f,pitch*.12f,confidence,
              linear(r/support),linear(g/support),linear(b/support),recent.time};
}
} // namespace ndv::road
