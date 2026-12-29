#pragma once
#include "live_surface.cuh"

namespace ndv::splat {
using grid::width;
using grid::height;
using grid::pixels;
using cuda_detail::V;
using cuda_detail::dot;
using cuda_detail::operator*;
__device__ V operator+(V a,V b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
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
                              const float* original,const signed char* strips) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=LiveCuda::cameraCount) return;
    // A second pass rebuilds only the corrected background. Preserve motion
    // adjustments and the original surface axes everywhere else.
    const int strip=strips ? strips[i] : 0;
    if (original && !strip && original[i]==input.depth[i]) return;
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
    const bool edge=strip || du.edge || dv.edge;
    V a=rotate(r,ray*(scale*du.dz)+V{d/cam.fx,0,0});
    V b=rotate(r,ray*(scale*dv.dz)+V{0,d/cam.fy,0});
    // Fill a small disocclusion across the silhouette on its far side only.
    // Increase the corresponding tangent before computing the principal axes.
    const float support=fminf(.20f,2.f*d/fmaxf(cam.fx,cam.fy));
    if (du.behind) a=a*fmaxf(1.f,support*rsqrtf(dot(a,a))/.85f);
    if (dv.behind) b=b*fmaxf(1.f,support*rsqrtf(dot(b,b))/.85f);
    // Replace only the derivative across a thin silhouette. Its depth
    // discontinuity is not a surface tangent. Keep the along-strip slope.
    if (strip) {
        const float span=.45f+.15f*abs(strip);
        if (strip>0) a=rotate(r,{span*d/cam.fx,0,0});
        else b=rotate(r,{0,span*d/cam.fy,0});
    }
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
} // namespace ndv::splat
