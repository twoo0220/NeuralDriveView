#pragma once
#include "live_temporal.cuh"

namespace ndv::motion {
using temporal::width;
using temporal::height;
using temporal::pixels;

constexpr int pitch=8, cols=width/pitch, rows=height/pitch;
constexpr int tiles=cols*rows, count=6*tiles;

struct Flow {
    int oldPixel;
    float dx, dy, depth;
};
struct Track {
    float vx, vy, depth; // residual image velocity (pixels/s), optical depth (m)
    unsigned age;        // number of consecutive supported displacements
};

__global__ void grayscale(const unsigned char* rgb,unsigned char* out) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<LiveCuda::cameraCount)
        out[i]=(77*rgb[3*i]+150*rgb[3*i+1]+29*rgb[3*i+2]+128)>>8;
}

__device__ inline int minimum(int x) {
    for (int stride=16;stride;stride/=2)
        x=min(x,__shfl_xor_sync(0xffffffffu,x,stride));
    return x;
}

// One warp per tile. Search around the stationary projection.
// Use original images so fusion cannot reinforce a match.
__global__ void measure(const Gaussian* scene,const Gaussian* previous,
                        const unsigned char* now,const unsigned char* old,
                        CameraRig rig,const __grid_constant__ LiveInput input,Flow* flows) {
    const int k=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    if (k>=count) return;
    if (!lane) flows[k]={};
    const int c=k/tiles, x=(k%cols)*pitch+4, y=(k%tiles/cols)*pitch+4;
    const int i=c*pixels+y*width+x;
    const auto& g=scene[i];
    const auto& cam=rig.cameras[c];
    const float dt=input.cameras[c].seconds-cam.seconds;
    if (!(dt>0 && dt<=.30f && g.opacity>0 && g.z>.15f && g.z<4.5f)) return;
    float d,residual;
    float3 delta;
    const int j=temporal::project({g.x,g.y,g.z},input.toPrevious,cam,previous,c,d,residual,delta);
    if (j<0 || d<1.5f || d>45.f) return;
    const int u=j%width, v=j%pixels/width;
    if (u<3 || u>=width-3 || v<3 || v>=height-3) return;

    // Sample a 7x7 footprint. A 25x5 search fits in four warp passes.
    // Pack the cost and offset index together for deterministic tie breaking.
    constexpr int invalid=65535;
    int cost[4], best=invalid*128;
    #pragma unroll
    for (int a=0;a<4;++a) {
        const int id=32*a+lane, dx=id%25-12, dy=id/25-2;
        const int p=j+dy*width+dx;
        int sad=invalid;
        if (id<125 && u+dx>=3 && u+dx<width-3 && v+dy>=3 && v+dy<height-3) {
            sad=0;
            #pragma unroll
            for (int b=0;b<16;++b) {
                const int off=(2*(b/4)-3)*width+2*(b%4)-3;
                sad+=abs(int(now[i+off])-int(old[p+off]));
            }
        }
        cost[a]=sad;
        best=min(best,128*sad+id);
    }
    best=minimum(best);
    const int dx=(best%128)%25-12, dy=(best%128)/25-2, error=best/128;
    const int still=__shfl_sync(0xffffffffu,cost[1],30); // offset (0,0), id 62
    if (abs(dx)<3 || error>16*15 || still<error+16*8 || 5*error>3*still) return;
    int other=invalid;
    #pragma unroll
    for (int a=0;a<4;++a) {
        const int id=32*a+lane;
        if (abs(id%25-12-dx)>1 || abs(id/25-2-dy)>1) other=min(other,cost[a]);
    }
    if (minimum(other)<error+16*2 || lane) return;
    const int p=j+dy*width+dx;
    const auto& hit=previous[p];
    if (!(hit.opacity>0)) return;
    const float* r=cam.pose;
    const float z=r[2]*(hit.x+1.38f-r[3])+r[6]*(hit.y-r[7])+r[10]*(hit.z-r[11]);
    if (fabsf(z-d)>.12f*d+4.f*dt || fabsf(dx)*d>cam.fx*dt*35.f) return;
    const float depth=input.depth[i];
    flows[k]={p,float(dx),float(dy),depth};
}

// Require independent spatial support. Link each patch to the old location
// found by the search, allowing for tile quantization and cadence changes.
__global__ void associate(const Flow* flows,const Track* old,Track* tracks,
                          CameraRig rig,const __grid_constant__ LiveInput input,SceneStats* stats) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    if (k>=count) return;
    tracks[k]={};
    const auto f=flows[k];
    if (!f.oldPixel) return;
    const int c=k/tiles, x=k%cols, y=k%tiles/cols;
    bool supported=false;
    for (int b=max(0,y-1);b<=min(rows-1,y+1);++b)
        for (int a=max(0,x-1);a<=min(cols-1,x+1);++a) {
            const auto n=flows[c*tiles+b*cols+a];
            if ((a!=x || b!=y) && n.oldPixel && fabsf(f.depth-n.depth)<.15f*f.depth &&
                fabsf(n.dx-f.dx)<=1 && fabsf(n.dy-f.dy)<=1) supported=true;
        }
    if (!supported) return;
    const float dt=input.cameras[c].seconds-rig.cameras[c].seconds;
    Track next={-f.dx/dt,-f.dy/dt,f.depth,1};
    const int u=f.oldPixel%width, v=f.oldPixel%pixels/width;
    const int a=u/pitch, b=v/pitch;
    if (b<rows) {
        const auto t=old[c*tiles+b*cols+a];
        if (t.age && fabsf(t.depth-f.depth)<.2f*f.depth+4.f*dt &&
            fabsf(t.vx*dt+f.dx)<=1.5f+.35f*fabsf(f.dx) && fabsf(t.vy*dt+f.dy)<=2.f) {
            next.age=t.age+1;
            next.vx=.6f*next.vx+.4f*t.vx;
            next.vy=.6f*next.vy+.4f*t.vy;
            atomicAdd(&stats->tracked,1u);
            atomicMax(&stats->longest,next.age);
        }
    }
    tracks[k]=next;
    atomicAdd(&stats->candidates,1u);
}

// Extend a confirmed track into adjacent low-texture portions of the same
// surface. Keep the actual Gaussians and veto only their temporal blending.
__global__ void classify(const Track* tracks,const float* depth,unsigned char* mask) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=LiveCuda::cameraCount) return;
    const int x=i%width, y=i%pixels/width;
    unsigned char level=0;
    for (int b=max(0,y/pitch-1);b<=min(rows-1,y/pitch+1);++b)
        for (int a=max(0,x/pitch-1);a<=min(cols-1,x/pitch+1);++a) {
            const auto t=tracks[(i/pixels)*tiles+b*cols+a];
            if (!t.age || fabsf(t.depth-depth[i])>.08f*t.depth) continue;
            const int radius=t.age>=2 ? 8 : 4;
            if (abs(x-a*pitch-4)<=radius && abs(y-b*pitch-4)<=radius) {
                if (t.age>=2) { mask[i]=2; return; }
                level=1;
            }
        }
    mask[i]=level;
}
} // namespace ndv::motion
