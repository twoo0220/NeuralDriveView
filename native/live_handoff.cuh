#pragma once
#include "live_motion.cuh"
#include "live_overlap.cuh"

namespace ndv::motion {
__device__ inline int centre(int k) {
    return (k/tiles)*pixels+(k%tiles/cols*pitch+4)*width+k%cols*pitch+4;
}

__device__ inline float squared(float3 p) {
    return p.x*p.x+p.y*p.y+p.z*p.z;
}

// Compare both measurements in the previous axle frame, then rotate the
// residual back to this frame. Do not count ego motion as object velocity.
__device__ inline bool displacement(int k,float skew,const LiveInput& input,const CameraRig& rig,
                                    const Flow* flows,const Gaussian* scene,const Gaussian* previous,
                                    float3& delta) {
    const int c=k/tiles;
    const float dt=input.cameras[c].seconds-rig.cameras[c].seconds;
    const int j=flows[k].oldPixel;
    if (!j || !(dt>=.025f && dt<=.18f && skew<=dt)) return false;
    const auto& g=scene[centre(k)];
    const auto& old=previous[j];
    if (!(g.opacity>0 && old.opacity>0)) return false;
    const auto* t=input.toPrevious;
    const auto p=temporal::applyRotation(t,{g.x,g.y,g.z});
    const auto d=overlap::cameraAxes(t,p.x+t[3]-old.x,p.y+t[7]-old.y,p.z+t[11]-old.z);
    const float factor=skew/dt;
    delta={factor*d.x,factor*d.y,factor*d.z};
    const float distance=squared(delta);
    return distance>.005f*.005f && distance<.30f*.30f && squared(d)<35.f*35.f*dt*dt;
}

__device__ inline int projectMoved(Gaussian g,float3 delta,const LiveInput& input,int other) {
    g.x+=delta.x; g.y+=delta.y; g.z+=delta.z;
    if (fabsf(g.y)<1.15f && g.x+1.38f>-1.3f && g.x+1.38f<4.f && g.z>.1f && g.z<2.2f)
        return -1;
    float u,v;
    return overlap::seamPixel(g,input.cameras[other],other,u,v);
}

// A new track may borrow support from an established track in the other
// lens. Both still need independent, spatially supported motion measurements.
__global__ void pairTracks(const __grid_constant__ LiveInput input,CameraRig rig,const Flow* flows,
                           const Track* tracks,const Gaussian* scene,const Gaussian* previous,
                           const unsigned char* mask,Shift* shifts) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    if (k>=count) return;
    shifts[k]={{},-1};
    const auto& a=tracks[k];
    if (!a.age || a.isolated) return;
    const int i=centre(k), c=k/tiles, u=i%width;
    const int other=overlap::neighbours[c][u>=width/2];
    const float skew=input.cameras[other].seconds-input.cameras[c].seconds;
    if (!(skew>.003f && skew<.080f) || overlap::border(float(u))>128) return;
    float3 move;
    if (!displacement(k,skew,input,rig,flows,scene,previous,move)) return;
    const int j=projectMoved(scene[i],move,input,other);
    if (j<0 || !mask[j] || abs(j%width-u)<width/2) return;
    const int x=j%width, y=j%pixels/width;
    int best=1000;
    for (int row=max(0,y/pitch-1);row<=min(rows-1,y/pitch+1);++row)
        for (int col=max(0,x/pitch-1);col<=min(cols-1,x/pitch+1);++col) {
            const int h=other*tiles+row*cols+col;
            const auto& b=tracks[h];
            if (!b.age || b.isolated || (a.age<2 && b.age<2) ||
                fabsf(b.depth-input.depth[j])>.045f*b.depth) continue;
            const int dx=x-col*pitch-4, dy=y-row*pitch-4;
            const int distance=dx*dx+dy*dy;
            if (abs(dx)>8 || abs(dy)>8 || distance>=best) continue;
            float3 peer;
            if (!displacement(h,skew,input,rig,flows,scene,previous,peer)) continue;
            const float3 diff{move.x-peer.x,move.y-peer.y,move.z-peer.z};
            if (squared(diff)>.25f*fmaxf(squared(move),squared(peer))) continue;
            const float3 mean{.5f*(move.x+peer.x),.5f*(move.y+peer.y),.5f*(move.z+peer.z)};
            shifts[k]={mean,other};
            best=distance;
        }
}

// Assign only pixels for which the newer image also sees the moving surface.
// The original input and the observation used by the next track stay intact.
__global__ void assignShift(const __grid_constant__ LiveInput input,const Gaussian* scene,
                            const Track* tracks,const unsigned char* mask,const Shift* shifts,
                            unsigned short* owners,SceneStats* stats) {
    static_assert(count<65535);
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=LiveCuda::cameraCount || !mask[i]) return;
    owners[i]=0;
    const auto& g=scene[i];
    if (!(g.opacity>0)) return;
    const int c=i/pixels,x=i%width,y=i%pixels/width;
    int owner=-1,best=1000;
    for (int row=max(0,y/pitch-1);row<=min(rows-1,y/pitch+1);++row)
        for (int col=max(0,x/pitch-1);col<=min(cols-1,x/pitch+1);++col) {
            const int k=c*tiles+row*cols+col;
            if (shifts[k].other<0 || fabsf(tracks[k].depth-input.depth[i])>.045f*tracks[k].depth) continue;
            const int dx=x-col*pitch-4,dy=y-row*pitch-4;
            const int distance=dx*dx+dy*dy;
            if (abs(dx)<=8 && abs(dy)<=8 && distance<best) { owner=k; best=distance; }
        }
    if (owner<0) return;
    const auto shift=shifts[owner];
    const int j=projectMoved(g,shift.delta,input,shift.other);
    if (j<0 || !mask[j] || !(scene[j].opacity>0) ||
        surface::contrast(input.rgb+3*i,input.rgb+3*j)>36) return;
    const auto& cam=input.cameras[shift.other];
    const auto* r=cam.pose;
    const float z=opticalDepth(g,cam)+r[2]*shift.delta.x+r[6]*shift.delta.y+r[10]*shift.delta.z;
    if (fabsf(z-opticalDepth(scene[j],cam))>fminf(.25f,.045f*z)) return;
    owners[i]=static_cast<unsigned short>(owner+1);
    atomicAdd(&stats->retimed,1u);
}
} // namespace ndv::motion
