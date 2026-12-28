#pragma once
#include "live_temporal.cuh"
#include "live_surface.cuh"

namespace ndv::motion {
using temporal::width;
using temporal::height;
using temporal::pixels;

constexpr int pitch=8, cols=width/pitch, rows=height/pitch;
constexpr int tiles=cols*rows, count=6*tiles;

struct Flow {
    int oldPixel;
    float dx, dy, depth, residual;
};
struct Track {
    float vx, vy, depth; // residual image velocity (pixels/s), optical depth (m)
    unsigned age;        // number of consecutive supported displacements
    bool isolated;       // allow only one exposure without spatial support
};

__device__ inline float opticalDepth(const Gaussian& g,const LiveCamera& cam) {
    const float* r=cam.pose;
    return r[2]*(g.x+1.38f-r[3])+r[6]*(g.y-r[7])+r[10]*(g.z-r[11]);
}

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
    float d;
    float3 projected;
    const int j=temporal::projectPixel({g.x,g.y,g.z},input.toPrevious,cam,c,d,projected);
    if (j<0 || d<1.5f || d>45.f) return;
    const int u=j%width, v=j%pixels/width;
    const int bottom=c==4 ? surface::rearRows : height;
    if (y>=bottom-3 || u<3 || u>=width-3 || v<3 || v>=bottom-3) return;

    // Sample a 7x7 footprint. A 25x5 search fits in four warp passes.
    // Pack the cost and offset index together for deterministic tie breaking.
    constexpr int invalid=65535;
    int cost[4], best=invalid*128;
    #pragma unroll
    for (int a=0;a<4;++a) {
        const int id=32*a+lane, dx=id%25-12, dy=id/25-2;
        const int p=j+dy*width+dx;
        int sad=invalid;
        if (id<125 && u+dx>=3 && u+dx<width-3 && v+dy>=3 && v+dy<bottom-3) {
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
    if (abs(dx)<2 || error>16*15 || still<error+16*8 || 5*error>3*still) return;
    // Small lateral steps need a stronger texture match to reject pose noise.
    if (abs(dx)==2 && (error>16*8 || 3*error>still || abs(dy)>1)) return;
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
    const float z=opticalDepth(hit,cam);
    if (fabsf(z-d)>.12f*d+4.f*dt || fabsf(dx)*d>cam.fx*dt*35.f) return;
    const float depth=input.depth[i];
    flows[k]={p,float(dx),float(dy),depth,z-d};
}

// Require spatial support to start a track. A confirmed track can survive
// one isolated match, but still needs a fresh displacement and consistent speed.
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
    const float dt=input.cameras[c].seconds-rig.cameras[c].seconds;
    Track next={-f.dx/dt,-f.dy/dt,f.depth,1,!supported};
    const int u=f.oldPixel%width, v=f.oldPixel%pixels/width;
    const int a=u/pitch, b=v/pitch;
    if (b<rows) {
        const auto t=old[c*tiles+b*cols+a];
        if (t.age && (supported || (t.age>=2 && !t.isolated)) &&
            fabsf(t.depth-f.depth)<.2f*f.depth+4.f*dt &&
            fabsf(t.vx*dt+f.dx)<=1.5f+.35f*fabsf(f.dx) && fabsf(t.vy*dt+f.dy)<=2.f) {
            next.age=t.age+1;
            next.vx=.6f*next.vx+.4f*t.vx;
            next.vy=.6f*next.vy+.4f*t.vy;
            atomicAdd(&stats->tracked,1u);
            atomicMax(&stats->longest,next.age);
            if (!supported) atomicAdd(&stats->recovered,1u);
        }
    }
    if (!supported && next.age==1) return;
    tracks[k]=next;
    atomicAdd(&stats->candidates,1u);
}

// Compare local shape in the old camera, subtracting the displacement of the
// tracked patch itself. A uniform advance or retreat should give zero error.
// Correct along the current viewing ray only. Never move a silhouette to an
// old image coordinate or borrow old colour.
__device__ inline bool stabilize(Gaussian& g,int i,const Flow& f,const Gaussian* previous,
                                 const unsigned char* priorMask,const LiveCamera& oldCam,
                                 const LiveInput& input) {
    const int c=i/pixels;
    float z;
    float3 p;
    const int j=temporal::projectPixel({g.x,g.y,g.z},input.toPrevious,oldCam,c,z,p);
    if (j<0) return false;
    const int u=j%width+int(f.dx), v=j%pixels/width+int(f.dy);
    if (u<0 || u>=width || v<0 || v>=(c==4 ? surface::rearRows : height)) return false;
    const int hit=c*pixels+v*width+u;
    const auto& old=previous[hit];
    if (!priorMask[hit] || !(old.opacity>0) ||
        temporal::difference(g.r,old.r)>.10f || temporal::difference(g.g,old.g)>.10f ||
        temporal::difference(g.b,old.b)>.10f) return false;
    const float error=opticalDepth(old,oldCam)-z-f.residual;
    if (!(fabsf(error)<fminf(.30f,.035f*z))) return false;
    const auto& cam=input.cameras[c];
    const float* r=cam.pose;
    const float3 ray={g.x+1.38f-r[3],g.y-r[7],g.z-r[11]};
    const auto dir=temporal::applyRotation(input.toPrevious,ray);
    const float* s=oldCam.pose;
    const float dz=s[2]*dir.x+s[6]*dir.y+s[10]*dir.z;
    if (!(dz>1.f)) return false;
    const float limit=fminf(.08f,1.5f*g.sy);
    const float shift=fminf(limit,fmaxf(-limit,.45f*error))/dz;
    const float x=g.x+shift*ray.x, y=g.y+shift*ray.y, h=g.z+shift*ray.z;
    if (fabsf(y)<1.15f && x+1.38f>-1.3f && x+1.38f<4.f && h>.1f && h<2.2f) return false;
    g.x=x; g.y=y; g.z=h;
    // Damp sudden stretching while retaining current edge classification
    // and perspective scale. Do not enlarge a thin silhouette.
    const float before=g.sx;
    if (g.confidence==old.confidence && g.sx>1.5f*g.sy) {
        const float expected=g.sy*(old.sx/old.sy);
        g.sx-=.35f*fminf(.5f*g.sx,fmaxf(0.f,g.sx-expected));
    }
    return fabsf(shift*dz)>1.e-5f || before-g.sx>1.e-5f;
}

// Select the nearest consistent patch. Isolated measurements protect the
// current observation from static fusion but cannot correct its shape.
__global__ void classify(const Track* tracks,const Flow* flows,const __grid_constant__ LiveInput input,
                         unsigned char* mask,Gaussian* scene,const Gaussian* previous,
                         const unsigned char* priorMask,CameraRig rig,SceneStats* stats,bool shape) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=LiveCuda::cameraCount) return;
    const int x=i%width, y=i%pixels/width;
    unsigned char level=0;
    int owner=-1, best=1000;
    for (int b=max(0,y/pitch-1);b<=min(rows-1,y/pitch+1);++b)
        for (int a=max(0,x/pitch-1);a<=min(cols-1,x/pitch+1);++a) {
            const int k=(i/pixels)*tiles+b*cols+a;
            const auto t=tracks[k];
            const float diff=fabsf(t.depth-input.depth[i]);
            if (!t.age || diff>.08f*t.depth) continue;
            const int radius=t.age>=2 && !t.isolated ? 8 : 4;
            const int dx=x-a*pitch-4, dy=y-b*pitch-4;
            if (abs(dx)>radius || abs(dy)>radius) continue;
            if (t.age<2) {
                if (!level) level=1;
                continue;
            }
            level=2;
            const int distance=dx*dx+dy*dy;
            if (!t.isolated && distance<best && diff<.045f*t.depth) {
                best=distance;
                owner=k;
            }
        }
    mask[i]=level;
    if (shape && owner>=0 && scene[i].opacity>0 &&
        stabilize(scene[i],i,flows[owner],previous,priorMask,rig.cameras[i/pixels],input))
        atomicAdd(&stats->shaped,1u);
}
} // namespace ndv::motion
