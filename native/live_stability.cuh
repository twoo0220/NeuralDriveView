#pragma once
#include "live_temporal.cuh"

namespace ndv::stability {
using temporal::width;
using temporal::height;
using temporal::pixels;
constexpr int side=16, cols=(width+side-1)/side, rows=(height+side-1)/side;
constexpr int tiles=cols*rows;

struct Region {
    float correction, confidence;
};

// Estimate displacement along the current ray after accounting for the
// vehicle's motion. The previous scene already contains the filtered depth.
// The temporary links are overwritten by temporal::match after this pass.
__global__ void estimate(const Gaussian* scene,const Gaussian* previous,CameraRig rig,
                         const __grid_constant__ LiveInput input,const unsigned char* mask,
                         const unsigned char* priorMask,TemporalLink* scratch,Region* regions) {
    const int tile=blockIdx.x, lane=threadIdx.x, c=tile/tiles;
    const int x=tile%cols*side+lane%side, y=(tile%tiles/cols)*side+lane/side;
    const auto& a=input.cameras[c];
    const auto& b=rig.cameras[c];
    const float dt=a.seconds-b.seconds;
    constexpr int mid=60, bins=2*mid+1;
    __shared__ unsigned histogram[bins];
    if (lane<bins) histogram[lane]=0;
    __syncthreads();
    if (x<width && y<height) {
        const int i=c*pixels+y*width+x;
        auto& sample=scratch[i];
        sample={-1,0,0};
        const auto& g=scene[i];
        if (dt>0 && dt<=.30f && !mask[i] && g.opacity>0) {
            float d,residual;
            float3 delta;
            const int j=temporal::project({g.x,g.y,g.z},input.toPrevious,b,previous,c,d,residual,delta);
            if (j>=0 && d>1.f && !priorMask[j]) {
                const auto& old=previous[j];
                const float* r=a.pose;
                const float3 ray={g.x+1.38f-r[3],g.y-r[7],g.z-r[11]};
                const float3 dir=temporal::applyRotation(input.toPrevious,ray);
                const float* s=b.pose;
                const float axial=s[2]*dir.x+s[6]*dir.y+s[10]*dir.z;
                const float colour=fmaxf(temporal::difference(g.r,old.r),
                    fmaxf(temporal::difference(g.g,old.g),temporal::difference(g.b,old.b)));
                if (axial>1.f && fabsf(residual)<.30f*axial) {
                    const float ratio=residual/axial;
                    sample={j,ratio,colour};
                    if (colour<.14f && g.confidence>.9f && old.confidence>.9f)
                        atomicAdd(histogram+mid+__float2int_rn(200*ratio),1u);
                }
            }
        }
    }
    __syncthreads();
    if (lane) return;
    regions[tile]={};
    unsigned total=0, sum=0;
    for (unsigned n : histogram) total+=n;
    if (total<32) return;
    int k=0;
    while (2*(sum+histogram[k])<total) sum+=histogram[k++];
    unsigned support=0;
    for (int j=max(0,k-10);j<=min(bins-1,k+10);++j) support+=histogram[j];
    if (support*2<total) return;
    regions[tile]={(k-mid)*.005f,fminf(1.f,support/64.f)};
}

// Interpolate local consensus, not world positions. Preserve the current
// silhouette and reject a different layer at an occlusion or disocclusion.
__global__ void correct(Gaussian* scene,float* depth,const TemporalLink* scratch,
                        const Region* regions,CameraRig current,CameraRig prior,
                        const unsigned char* luma,const unsigned char* priorLuma) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=LiveCuda::cameraCount) return;
    const auto sample=scratch[i];
    if (sample.prior<0 || sample.weight>.30f) return;
    const int c=i/pixels;
    const float u=(i%width+.5f)/side-.5f, v=(i%pixels/width+.5f)/side-.5f;
    const int left=__float2int_rd(u), top=__float2int_rd(v);
    float sum=0, weight=0;
    for (int y=top;y<=top+1;++y) for (int x=left;x<=left+1;++x) {
        if (x<0 || y<0 || x>=cols || y>=rows) continue;
        const auto cell=regions[c*tiles+y*cols+x];
        const float error=fabsf(cell.correction-sample.offset);
        const float agree=__saturatef((.10f-error)/.06f);
        const float w=(1-fabsf(u-x))*(1-fabsf(v-y))*cell.confidence*agree;
        sum+=w*cell.correction;
        weight+=w;
    }
    const auto& cam=current.cameras[c];
    const float dt=cam.seconds-prior.cameras[c].seconds;
    const float retention=expf(-3.f*dt);
    const float local=__saturatef((.16f-sample.weight)/.10f);
    const float median=weight>0 ? sum/weight : 0;
    const float offset=median+.55f*local*(sample.offset-median);
    const float gain=retention*__saturatef(weight*2.f);
    float change=gain*fminf(.20f,fmaxf(-.20f,offset))*__saturatef((.30f-sample.weight)/.14f);
    // A stationary projection with unchanged texture can hold its own
    // depth even where the regional consensus is weak (e.g. at a kerb).
    const int x0=i%width, y0=i%pixels/width;
    if (sample.prior==i && sample.weight<.10f && (weight>.1f || fabsf(sample.offset)<.10f) &&
        x0>0 && x0<width-1 && y0>0 && y0<height-1) {
        int sad=0;
        for (int y=-1;y<=1;++y) for (int x=-1;x<=1;++x) {
            const int j=i+y*width+x;
            sad+=abs(int(luma[j])-int(priorLuma[j]));
        }
        const float confidence=__saturatef((108.f-sad)/72.f)*local;
        change+=confidence*(expf(-.85f*dt)*sample.offset-change);
    }
    // Small residuals are handled by the existing normal-based fusion.
    change*=__saturatef((fabsf(change)-.006f)/.008f);
    if (change==0) return;
    auto& g=scene[i];
    const float x=g.x+change*(g.x+1.38f-cam.pose[3]);
    const float y=g.y+change*(g.y-cam.pose[7]);
    const float z=g.z+change*(g.z-cam.pose[11]);
    if (fabsf(y)<1.15f && x+1.38f>-1.3f && x+1.38f<4.f && z>.1f && z<2.2f) return;
    g.x=x; g.y=y; g.z=z;
    g.sx*=1+change; g.sy*=1+change; g.sz*=1+change;
    depth[i]*=1+change;
}
} // namespace ndv::stability
