#pragma once
#include "live_surface.cuh"
#include "live_temporal.cuh"

namespace ndv::overlap {
using surface::width;
using surface::height;
using surface::pixels;

struct Match {
    float relative, weight;
    float3 colour;
    int camera;
};

// GRID order: front left, front, front right, back left, back, back right.
// Compare only the two neighbouring lenses on the physical camera ring.
__device__ constexpr int neighbours[6][2]={{3,1},{0,2},{1,5},{4,0},{5,3},{2,4}};
__device__ inline float bilinear(float a,float b,float c,float d,float x,float y) {
    return (1-y)*(a+(b-a)*x)+y*(c+(d-c)*x);
}

__device__ inline float sample(const unsigned char* p,float x,float y) {
    return bilinear(p[0],p[3],p[3*width],p[3*width+3],x,y);
}

__device__ inline bool continuous(float z,float other) {
    return fabsf(other-z)<.055f*z;
}

__device__ inline float border(float x) {
    return fminf(x+.5f,width-.5f-x);
}

__device__ inline void vote(unsigned* histogram,float value,float step) {
    const int k=80+__float2int_rn(value/step);
    if (k>=0 && k<bins) atomicAdd(histogram+k,1u);
}

// A broad search estimates systematic differences between cameras. Never
// copy pixels from these tentative correspondences into a neighbouring view.
__device__ inline void survey(Balance* balance,int edge,float ratio,
                              const unsigned char* left,const float3& delta) {
    auto& h=balance->histogram[edge];
    vote(h[0],logf(ratio),.005f);
    const float offsets[]={delta.x,delta.y,delta.z};
    for (int k=0;k<3;++k) {
        const float a=left[k], b=a+offsets[k];
        if (a<12 || b<12 || a>243 || b>243) continue;
        // Log odds let the eventual adjustment preserve black and white.
        vote(h[k+1],logf(b*(255-a)/(a*(255-b))),.02f);
    }
}

__device__ inline bool median(const unsigned* h,int radius,int& centre) {
    unsigned n=0, sum=0;
    for (int i=0;i<bins;++i) n+=h[i];
    if (n<100) return false;
    centre=0;
    while (2*(sum+h[centre])<n) sum+=h[centre++];
    unsigned nearCount=0;
    for (int k=max(0,centre-radius);k<=min(bins-1,centre+radius);++k) nearCount+=h[k];
    return nearCount*2>=n;
}

// Require reciprocal agreement: the right edge of one camera and the left
// edge of its neighbour should predict opposite offsets.
__global__ void solve(Balance* balance,CameraRig rig,bool continuousFrame) {
    const int edge=blockIdx.x, k=threadIdx.x;
    const int c=edge/2, other=neighbours[c][edge%2], opposite=2*other+1-edge%2;
    const int radius=k==0 ? 15 : 16;
    int a,b;
    // One thread for depth and one per colour channel.
    __shared__ float correction[4];
    __shared__ int valid[4];
    valid[k]=median(balance->histogram[edge][k],radius,a) &&
             median(balance->histogram[opposite][k],radius,b) && abs(a+b-160)<=radius;
    correction[k]=valid[k] ? (a-b)*(k==0 ? .005f : .02f)*.25f : 0.f;
    __syncthreads();
    float value=correction[k];
    if (k>0) {
        // A weak vote from a single channel must not tint neutral surfaces.
        const int n=valid[1]+valid[2]+valid[3];
        const float brightness=(correction[1]+correction[2]+correction[3])/max(1,n);
        const float chroma=n==3 ? fminf(.065f,fmaxf(-.065f,value-brightness)) : 0.f;
        value=n>=2 ? brightness+chroma : 0.f;
    }
    const float skew=fabsf(rig.cameras[c].seconds-rig.cameras[other].seconds);
    const float limit=k==0 ? .095f : .50f;
    const float target=fminf(limit,fmaxf(-limit,value))*(1-60*skew*skew);
    float& shift=balance->shift[edge][k];
    // Never carry a correction through a gap or a missing observation.
    shift=continuousFrame && target*shift>0 ? .55f*shift+.45f*target : target;
}

__global__ void balanceEdges(const Balance* balance,float* depth,const unsigned char* rgb,unsigned char* output) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=LiveCuda::cameraCount) return;
    const int x=i%width;
    const auto& shift=balance->shift[2*(i/pixels)+(x>=width/2)];
    const float t=__saturatef((132.f-border(float(x)))/104.f);
    const float w=t*t*(3-2*t);
    depth[i]*=expf(w*shift[0]);
    for (int k=0;k<3;++k) {
        const float v=rgb[3*i+k], gain=expf(w*shift[k+1]);
        output[3*i+k]=static_cast<unsigned char>(__float2uint_rn(255*v*gain/(255-v+v*gain)));
    }
}

// Transform a direction or displacement into camera coordinates.
__device__ inline float3 cameraAxes(const float* s,float x,float y,float z) {
    return {s[0]*x+s[4]*y+s[8]*z,s[1]*x+s[5]*y+s[9]*z,s[2]*x+s[6]*y+s[10]*z};
}

// The camera poses already include ego motion between exposures. Work in
// the shared rear-axle frame, before the renderer's midpoint translation.
template<bool coarse>
__global__ void match(const __grid_constant__ LiveInput input,const SceneStats* stats,
                      Match* matches,Balance* balance) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=LiveCuda::cameraCount) return;
    const int c=i/pixels, u=i%width, v=i%pixels/width;
    if constexpr (coarse) {
        if ((u&1) || (v&1) || border(float(u))>96) return;
    } else matches[i]={};
    const auto& a=input.cameras[c];
    const float* source=input.depth+i;
    const float scale=1+stats->scaleChange, z=*source*scale;
    if (!(z>1 && z<65)) return;
    // Do not transfer another lens's foreground into a silhouette.
    if ((u>0 && !continuous(*source,source[-1])) ||
        (u+1<width && !continuous(*source,source[1])) ||
        (v>0 && !continuous(*source,source[-width])) ||
        (v+1<height && !continuous(*source,source[width]))) return;
    const float* r=a.pose;
    const float x=(u-a.cx)*z/a.fx, y=(v-a.cy)*z/a.fy;
    const float3 p={r[0]*x+r[1]*y+r[2]*z+r[3],r[4]*x+r[5]*y+r[6]*z+r[7],
                    r[8]*x+r[9]*y+r[10]*z+r[11]};
    Match best{};
    for (int side=0;side<2;++side) {
        if (coarse && side!=(u>=width/2)) continue;
        const int other=neighbours[c][side];
        const auto& b=input.cameras[other];
        const float skew=fabsf(a.seconds-b.seconds);
        if (!(skew<.100f)) continue;
        const float* s=b.pose;
        const float dx=p.x-s[3], dy=p.y-s[7], dz=p.z-s[11];
        const auto point=cameraAxes(s,dx,dy,dz);
        const float predicted=point.z;
        if (!(predicted>1 && predicted<65)) continue;
        const float bx=b.cx+b.fx*point.x/predicted;
        const float by=b.cy+b.fy*point.y/predicted;
        const int rows=other==4 ? surface::rearRows : height;
        if (!(bx>=0 && bx<width-1 && by>=0 && by<rows-1)) continue;
        const int j=other*pixels+int(by)*width+int(bx);
        const float* q=input.depth+j;
        if (!(q[0]>0 && continuous(q[0],q[1]) && continuous(q[0],q[width]) &&
              continuous(q[0],q[width+1]))) continue;
        const float du=bx-int(bx), dv=by-int(by);
        const float measured=scale*bilinear(q[0],q[1],q[width],q[width+1],du,dv);
        const float time=skew/.100f;
        if (coarse) {
            if (fabsf(bx-u)<width/2 || fabsf(measured-predicted)>.36f*predicted) continue;
        } else if (fabsf(measured-predicted)>fminf(1.f,(.10f-.045f*time)*predicted)) continue;

        // Put the measured point back on b's ray, then project it into a.
        const float offset=measured/predicted-1;
        const float ax=x+offset*(r[0]*dx+r[4]*dy+r[8]*dz);
        const float ay=y+offset*(r[1]*dx+r[5]*dy+r[9]*dz);
        const float az=z+offset*(r[2]*dx+r[6]*dy+r[10]*dz);
        if (az<=1) continue;
        const float ex=a.fx*ax/az+a.cx-u, ey=a.fy*ay/az+a.cy-v;
        const float error=ex*ex+ey*ey;
        if (error>(coarse ? 64.f : 9.f)) continue;
        const auto left=input.rgb+3*i, right=input.rgb+3*j;
        const float3 delta={sample(right,du,dv)-left[0],sample(right+1,du,dv)-left[1],
                            sample(right+2,du,dv)-left[2]};
        if constexpr (coarse) {
            survey(balance,2*c+side,measured/predicted,left,delta);
            continue;
        }
        const float contrast=fmaxf(fabsf(delta.x),fmaxf(fabsf(delta.y),fabsf(delta.z)));
        if (contrast>52-24*time) continue;
        // Favour the less peripheral ray and reduce influence continuously
        // for large skew, reprojection error and photometric disagreement.
        const float blend=(border(bx)+2)/(border(bx)+border(float(u))+4);
        const float weight=(.15f+.60f*blend)*(1-time*time)/
                           (1+.20f*error+contrast*contrast/(36.f*36.f));
        if (weight>best.weight) best={(az-z)/z,weight,delta,other};
    }
    if constexpr (!coarse) matches[i]=best;
}

__device__ inline float clipped(float x,float limit) {
    return fminf(limit,fmaxf(-limit,x));
}

// Smooth corrections, never the underlying texture. Each thread writes only
// its own depth, and neighbours read exclusively from the frozen match map.
__global__ void apply(const Match* matches,float* depth,const unsigned char* rgb,unsigned char* output) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=LiveCuda::cameraCount) return;
    const auto& centre=matches[i];
    rgb+=3*i;
    output+=3*i;
    if (centre.weight<=0) return;
    const int u=i%width, v=i%pixels/width;
    float total=0, dz=0, dr=0, dg=0, db=0;
    int support=0;
    for (int y=-2;y<=2;++y) for (int x=-2;x<=2;++x) {
        if (u+x<0 || u+x>=width || v+y<0 || v+y>=height) continue;
        const int step=y*width+x;
        const auto& m=matches[int(i)+step];
        if (m.weight<=0 || m.camera!=centre.camera ||
            fabsf(m.relative-centre.relative)>.035f || surface::contrast(rgb,rgb+3*step)>36) continue;
        const float w=m.weight/(1+x*x+y*y);
        total+=w;
        dz+=w*m.relative;
        dr+=w*m.colour.x;
        dg+=w*m.colour.y;
        db+=w*m.colour.z;
        ++support;
    }
    if (support<5) return;
    const float factor=centre.weight*fminf(1.f,support*.1f)/total;
    depth[i]*=1+clipped(factor*dz,.035f);
    const float shift[]={dr,dg,db};
    for (int k=0;k<3;++k) {
        const float value=output[k]+clipped(factor*shift[k],12.f);
        output[k]=static_cast<unsigned char>(__float2uint_rn(fminf(255.f,fmaxf(0.f,value))));
    }
}

// Return the directions of a foreground silhouette. Reject the far side
// of an occlusion. The centre can lack a match only at a supported contour.
__device__ inline int contour(int i,int other,const LiveInput& input,const Match* matches) {
    const float d=input.depth[i];
    int sides=0, support=0;
    for (int y=-1;y<=1;++y) for (int x=-1;x<=1;++x) {
        const int j=i+y*width+x;
        const float z=input.depth[j];
        if (abs(x)+abs(y)==1) {
            if (!(z>=.94f*d && z<100.f)) return -1;
            if (z>1.08f*d) sides|=x<0 ? 1 : x>0 ? 2 : y<0 ? 4 : 8;
        }
        const auto& m=matches[j];
        if (m.weight>0 && m.camera==other && fabsf(z-d)<.04f*d &&
            surface::contrast(input.rgb+3*i,input.rgb+3*j)<=28) ++support;
    }
    if (support<3 || (!sides && !(matches[i].weight>0 && matches[i].camera==other))) return -1;
    return sides;
}

// Project from the common axle-midpoint frame. Require a full 3x3 stencil
// within the receiving image, including the rear-camera vehicle crop.
__device__ inline int seamPixel(const Gaussian& g,const LiveCamera& cam,int c,float& u,float& v) {
    const auto s=cam.pose;
    const auto p=cameraAxes(s,g.x+1.38f-s[3],g.y-s[7],g.z-s[11]);
    if (!(p.z>1 && p.z<45)) return -1;
    u=cam.cx+cam.fx*p.x/p.z;
    v=cam.cy+cam.fy*p.y/p.z;
    const int rows=c==4 ? surface::rearRows : height;
    if (!(u>=1 && u<width-1.5f && v>=1 && v<rows-1.5f)) return -1;
    return c*pixels+int(v+.5f)*width+int(u+.5f);
}

// Use the finished surfaces in BOTH cameras before moving either of them.
// Intersect the original ray with the other surface's tangent plane instead
// of averaging camera depths, which differ even on a perfectly aligned wall.
__global__ void estimateSeam(const __grid_constant__ LiveInput input,const Match* matches,
                             const Gaussian* scene,const unsigned char* mask,float* shifts) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=LiveCuda::cameraCount) return;
    shifts[i]=0;
    const int c=i/pixels,u=i%width,v=i%pixels/width;
    const auto& g=scene[i];
    if (u<1 || u>=width-1 || v<1 || v>=(c==4 ? surface::rearRows : height)-1 ||
        border(float(u))>128 || !(g.opacity>0)) return;
    const int other=neighbours[c][u>=width/2];
    const auto& a=input.cameras[c];
    const auto& b=input.cameras[other];
    const float skew=fabsf(a.seconds-b.seconds);
    const float window=mask[i] ? .025f : .080f;
    if (!(skew<window) || mask[i]==1) return;
    float bx,by;
    const int j=seamPixel(g,b,other,bx,by);
    if (j<0 || fabsf(bx-u)<width/2 || border(bx)>128 || mask[i]!=mask[j]) return;
    const auto& q=scene[j];
    if (!(q.opacity>0) || surface::contrast(input.rgb+3*i,input.rgb+3*j)>24) return;
    float ax,ay;
    if (seamPixel(q,a,c,ax,ay)<0 || (ax-u)*(ax-u)+(ay-v)*(ay-v)>2.25f) return;
    const auto n=temporal::normal(q), m=temporal::normal(g);
    if (n.x*m.x+n.y*m.y+n.z*m.z<.94f) return;
    const float x=g.x+1.38f-a.pose[3], y=g.y-a.pose[7], z=g.z-a.pose[11];
    const float denom=n.x*x+n.y*y+n.z*z;
    const float length=sqrtf(x*x+y*y+z*z);
    if (denom<.30f*length) return;
    const float delta=(n.x*(q.x-g.x)+n.y*(q.y-g.y)+n.z*(q.z-g.z))/denom;
    if (!(fabsf(delta)<.05f && fabsf(delta)*length<.32f && fabsf(delta)*length>.002f)) return;
    const int side=contour(i,other,input,matches);
    if (side<0 || side!=contour(j,c,input,matches)) return;
    const float t=skew/window;
    shifts[i]=.45f*(1-t*t)*delta;
}

__global__ void applySeam(Gaussian* scene,float* depth,CameraRig rig,const float* shifts,SceneStats* stats) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=LiveCuda::cameraCount || shifts[i]==0) return;
    if (surface::shiftRay(scene[i],depth[i],rig.cameras[i/pixels],shifts[i]))
        atomicAdd(&stats->joined,1u);
}

// A sees the background. Look for an occluding edge in B and require an
// independently verified round trip on the exposed side of that edge.
__device__ inline bool behindEdge(int i,const LiveInput& input,const Gaussian* scene,
                                  const Match* matches,const unsigned char* mask,float scale) {
    const auto& g=scene[i];
    if (!(g.opacity>0) || mask[i]) return false;
    const int c=i/pixels, u=i%width, v=i%pixels/width;
    const auto& a=input.cameras[c];
    const int rows=c==4 ? surface::rearRows : height;
    if (!u || u==width-1 || !v || v>=rows-1) return false;
    const float* d=input.depth+i;
    if (!continuous(*d,d[-1]) || !continuous(*d,d[1]) ||
        !continuous(*d,d[-width]) || !continuous(*d,d[width])) return false;
    for (int side=0;side<2;++side) {
        const int other=neighbours[c][side];
        const auto& b=input.cameras[other];
        if (!(fabsf(a.seconds-b.seconds)<.100f)) continue;
        const float* s=b.pose;
        const auto p=cameraAxes(s,g.x+1.38f-s[3],g.y-s[7],g.z-s[11]);
        if (!(p.z>1 && p.z<65)) continue;
        const float x=b.cx+b.fx*p.x/p.z, y=b.cy+b.fy*p.y/p.z;
        const int bottom=other==4 ? surface::rearRows : height;
        if (!(x>=0 && x<width-1 && y>=0 && y<bottom-1)) continue;
        const int j=other*pixels+int(y+.5f)*width+int(x+.5f);
        const float target=input.depth[j]*scale;
        if (!(target>1 && scene[j].opacity>0) || mask[j]) continue;
        const bool hidden=target<.87f*p.z;
        if (!hidden && !(matches[i].weight>0 && matches[i].camera==other &&
                         continuous(p.z,target))) continue;

        // Intersect A's ray with the foreground depth in B. The segment
        // towards that pixel is the strip that parallax could have exposed.
        const float* r=a.pose;
        const auto base=cameraAxes(s,r[3]-s[3],r[7]-s[7],r[11]-s[11]);
        if (!(target>base.z && p.z>base.z)) continue;
        const float dx=b.fx*base.x-(x-b.cx)*base.z;
        const float dy=b.fy*base.y-(y-b.cy)*base.z;
        const float length=fmaxf(fabsf(dx),fabsf(dy));
        if (!(length>0)) continue;
        const float factor=length/(p.z-base.z);
        const float span=factor*(p.z-target)/target;
        if (hidden && span<1.f) continue;
        // From a hidden sample search towards the exposed side, allowing
        // two pixels for the matcher's stencil. From a directly matched
        // sample search the opposite way for a nearby foreground step.
        const float step=(hidden ? 1.f : -1.f)/length;
        const float end=hidden ? fminf(10.f,span+2.f) : 4.f;
        for (int k=1;k<=end;++k) {
            const int bx=__float2int_rn(x+dx*k*step), by=__float2int_rn(y+dy*k*step);
            if (bx<0 || bx>=width || by<0 || by>=bottom) break;
            const int t=other*pixels+by*width+bx;
            const float z=input.depth[t]*scale;
            if (mask[t] || !(z>0 && z<=1.09f*p.z)) break;
            if (!hidden) {
                if (z<.87f*p.z && z>1 && z>base.z && scene[t].opacity>0 &&
                    factor*(p.z-z)>=z) return true;
                continue;
            }
            if (z<.91f*p.z) continue;
            const auto& m=matches[t];
            if (m.camera==c && m.weight>0 && scene[t].opacity>0 &&
                surface::contrast(input.rgb+3*i,input.rgb+3*t)<=36) return true;
        }
    }
    return false;
}

// Keep references only. Reuse the exact observation (including its current
// transition pose) when gathering the background for a particular Orbit view.
__global__ void backgroundTiles(const __grid_constant__ LiveInput input,const Gaussian* scene,
                                const Match* matches,const unsigned char* mask,
                                const SceneStats* stats,unsigned* tiles) {
    static_assert(width%4==0 && height%4==0);
    const unsigned lane=blockIdx.x*blockDim.x+threadIdx.x, tile=lane/16;
    if (tile>=LiveCuda::cameraCount/16) return;
    const int x=lane%4, y=(lane/4)%4;
    const int i=(tile/(width/4)*4+y)*width+tile%(width/4)*4+x;
    // Prefer the centre of the tile and break ties by source index.
    const unsigned rank=abs(2*x-3)+abs(2*y-3);
    unsigned best=behindEdge(i,input,scene,matches,mask,1+stats->scaleChange)
                  ? rank*LiveCuda::cameraCount+i : 0xffffffffu;
    for (int step=8;step;step/=2)
        best=min(best,__shfl_xor_sync(0xffffffffu,best,step,16));
    if (lane%16==0) tiles[tile]=best==0xffffffffu ? best : best%LiveCuda::cameraCount;
}
} // namespace ndv::overlap
