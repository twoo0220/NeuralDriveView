#pragma once
#include "live_road.cuh"
#include "live_surface.cuh"

namespace ndv::road {
// A coarse colour field, separate from all measured observations. Negative
// weight marks a blocked ray. Zero marks a gap outside the usable views.
struct Cell { float r,g,b,w,grain; };
constexpr int stride=8, fieldSide=48, cells=fieldSide*fieldSide;
constexpr float spacing=stride*pitch;
static_assert(fieldSide*stride>side+2*stride);

__device__ inline float difference(Cell a,Cell b) {
    return fmaxf(fabsf(a.r-b.r),fmaxf(fabsf(a.g-b.g),fabsf(a.b-b.b)));
}

__device__ inline float srgb(float c) {
    return 255.f*(c<=.0031308f ? 12.92f*c : 1.055f*powf(c,1.f/2.4f)-.055f);
}

// Sample only the road restored from independent camera positions, before
// fillFloor runs. Reject patchy observations and high-contrast markings.
__device__ inline Cell measuredTile(const Gaussian* road,int id) {
    constexpr int margin=(fieldSide*stride-int(side))/2;
    const int x=id%fieldSide*stride-margin,y=id/fieldSide*stride-margin;
    if (!road || x<0 || y<0 || x+stride>int(side) || y+stride>int(side)) return {};
    Cell sum{};
    float n=0;
    for (int b=1;b<stride;b+=2)
        for (int a=1;a<stride;a+=2) {
            const auto& g=road[(y+b)*side+x+a];
            if (!(g.opacity>0 && g.confidence>.4f)) continue;
            const Cell s={srgb(g.r),srgb(g.g),srgb(g.b),1,0};
            const float hi=fmaxf(s.r,fmaxf(s.g,s.b));
            if (hi>235 || hi-fminf(s.r,fminf(s.g,s.b))>60) continue;
            if (n && difference(s,{sum.r/n,sum.g/n,sum.b/n,1,0})>24) continue;
            sum.r+=s.r; sum.g+=s.g; sum.b+=s.b;
            ++n;
        }
    if (n<5) return {};
    return {sum.r/n,sum.g/n,sum.b/n,n/16.f,0};
}

__global__ void sampleFloor(const __grid_constant__ LiveInput input,const float* bands,
                            const unsigned char* motion,Cell* samples,Cell* guides,
                            const Gaussian* restored) {
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    if (id>=cells) return;
    guides[id]={};
    const float x=(id%fieldSide+.5f-fieldSide*.5f)*spacing+1.38f;
    const float y=(id/fieldSide+.5f-fieldSide*.5f)*spacing;
    Cell best{};
    for (int c=0;c<6;++c) {
        const auto& cam=input.cameras[c];
        const float* r=cam.pose;
        const float age=input.cameras[1].seconds-cam.seconds;
        if (!(age>=0 && age<=.151f && r[11]>.5f && r[11]<4.f)) continue;
        // Invert camera-to-ego on the road plane, using this exposure's pose.
        const float dx=x-r[3], dy=y-r[7], dz=-r[11];
        const float z=r[2]*dx+r[6]*dy+r[10]*dz;
        if (!(z>1 && z<11)) continue;
        const float u=cam.cx+cam.fx*(r[0]*dx+r[4]*dy+r[8]*dz)/z;
        const float v=cam.cy+cam.fy*(r[1]*dx+r[5]*dy+r[9]*dz)/z;
        const int rows=c==4 ? surface::rearRows : height;
        if (!(u>=3 && u<width-3 && v>=110 && v<rows-3)) continue;
        const int i=c*pixels+int(v+.5f)*width+int(u+.5f);
        const float a=bands[2*c], b=bands[2*c+1];
        if (motion[i]) { samples[id]={0,0,0,-1}; return; }
        if (!(a>0 && b>0 && fabsf(a-b)<=.22f*fminf(a,b))) {
            if (!best.w) best.w=-1;
            continue;
        }
        // The band ratios and these depths are both in raw DA3 units.
        const float expected=z*.5f*(a+b);
        const float ratio=input.depth[i]/expected;
        if (ratio>0 && ratio<.78f) { samples[id]={0,0,0,-1}; return; }
        if (!(ratio>.83f && ratio<1.18f)) {
            if (!best.w) best.w=-1;
            continue;
        }
        // A coherent patch must slope away toward the horizon. Avoid
        // carrying a vehicle edge, lane marking or a bright reflection inward.
        const float above=input.depth[i-8*width]/input.depth[i];
        if (!(above>1.025f && above<1.45f)) continue;
        const auto p=input.rgb+3*i;
        if (surface::contrast(p,p-6)>24 || surface::contrast(p,p+6)>24 ||
            surface::contrast(p,p-6*width)>24 || surface::contrast(p,p+6*width)>24) continue;
        const int hi=max(int(p[0]),max(int(p[1]),int(p[2])));
        const int lo=min(int(p[0]),min(int(p[1]),int(p[2])));
        if (hi-lo>60 || hi>235) continue;
        const float quality=(1.f-fabsf(1.f-ratio)*3.f)/(1.f+.08f*z);
        if (quality>best.w) {
            // Preserve only the strength of fine detail, never its shape.
            const float detail=.25f*(surface::contrast(p,p-3)+surface::contrast(p,p+3)+
                                     surface::contrast(p,p-3*width)+surface::contrast(p,p+3*width));
            best={float(p[0]),float(p[1]),float(p[2]),quality,fminf(6.f,1.6f*detail)};
        }
    }
    samples[id]=best;
    if (best.w<0) return;
    const Cell measured=measuredTile(restored,id);
    guides[id]=measured.w>best.w ? measured : best;
}

// Estimate only the local base colour. The second pass downweights isolated
// colours, and neither pass can propagate a previously inferred sample.
__global__ void estimateFloor(const Cell* samples,const Cell* guides,Cell* field) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=cells) return;
    field[i]={};
    if (samples[i].w<0) { field[i].w=-1; return; }
    const int x=i%fieldSide,y=i/fieldSide;
    // The central blind spot can be wider than the distance to the nearest
    // well-lit patch. Broaden support there, not beyond the ground disc.
    const float dx=x+.5f-fieldSide*.5f, dy=y+.5f-fieldSide*.5f;
    const float reach=15.f+fminf(5.f,fmaxf(0.f,15.f-sqrtf(dx*dx+dy*dy)));
    const int limit=int(ceilf(reach));
    Cell mean{};
    float nearest=float(reach*reach);
    for (int pass=0;pass<2;++pass) {
        Cell sum{};
        int n=0;
        for (int v=max(0,y-limit);v<=min(fieldSide-1,y+limit);++v)
            for (int u=max(0,x-limit);u<=min(fieldSide-1,x+limit);++u) {
                const float d2=float((u-x)*(u-x)+(v-y)*(v-y));
                const Cell s=samples[v*fieldSide+u];
                if (d2>=reach*reach || s.w<=0) continue;
                float weight=s.w*(1.f-d2/(reach*reach))/(4.f+d2);
                if (pass) {
                    const float diff=difference(s,mean);
                    weight/=1.f+diff*diff/400.f;
                    nearest=fminf(nearest,d2);
                }
                sum.r+=weight*s.r; sum.g+=weight*s.g; sum.b+=weight*s.b; sum.w+=weight;
                sum.grain+=weight*s.grain;
                ++n;
            }
        if (n<8 || sum.w<.002f) return;
        mean={sum.r/sum.w,sum.g/sum.w,sum.b/sum.w,0,sum.grain/sum.w};
    }
    // Feather toward nearby measured colours only on the inferred side.
    // The wide-area estimate above remains the sole test for coverage.
    Cell local{};
    for (int v=max(0,y-2);v<=min(fieldSide-1,y+2);++v)
        for (int u=max(0,x-2);u<=min(fieldSide-1,x+2);++u) {
            const Cell s=guides[v*fieldSide+u];
            if (!(s.w>0)) continue;
            const int d2=(v-y)*(v-y)+(u-x)*(u-x);
            const float diff=difference(s,mean);
            const float w=s.w*fmaxf(0.f,1.f-d2/6.f)/(1.f+diff*diff/900.f);
            local.r+=s.r*w; local.g+=s.g*w; local.b+=s.b*w; local.w+=w;
        }
    if (local.w>0) {
        const Cell target={local.r/local.w,local.g/local.w,local.b/local.w,0,0};
        const float mix=fminf(.8f,fminf(local.w*.45f,20.f/fmaxf(1.f,difference(target,mean))));
        mean.r+=mix*(target.r-mean.r);
        mean.g+=mix*(target.g-mean.g);
        mean.b+=mix*(target.b-mean.b);
    }
    mean.w=.55f*fminf(1.f,(reach-sqrtf(nearest))*.25f);
    field[i]=mean;
}

// Only filter colours of cells supported by the current exposure. Never
// propagate coverage, confidence, or blocked cells from a previous frame.
__global__ void stabilizeFloor(Cell* field,const Cell* previous,Anchor relative,float retention) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=cells || !(field[i].w>0)) return;
    constexpr float mid=.5f*(fieldSide-1);
    const float x=i%fieldSide-mid,y=i/fieldSide-mid;
    const float u=mid+relative.c*x-relative.s*y+relative.x/spacing;
    const float v=mid+relative.s*x+relative.c*y+relative.y/spacing;
    if (!(u>=0 && v>=0 && u<fieldSide-1 && v<fieldSide-1)) return;
    Cell old{};
    for (int b=int(v);b<=int(v)+1;++b)
        for (int a=int(u);a<=int(u)+1;++a) {
            const float w=(1.f-fabsf(u-a))*(1.f-fabsf(v-b));
            if (w<=0) continue;
            const Cell p=previous[b*fieldSide+a];
            if (!(p.w>0)) return;
            old.r+=w*p.r; old.g+=w*p.g; old.b+=w*p.b;
            old.grain+=w*p.grain;
        }
    auto& now=field[i];
    const float change=difference(now,old);
    const float mix=retention*fminf(1.f,fmaxf(0.f,(36.f-change)/20.f));
    now.r+=(old.r-now.r)*mix;
    now.g+=(old.g-now.g)*mix;
    now.b+=(old.b-now.b)*mix;
    now.grain+=(old.grain-now.grain)*mix;
}

// Low-amplitude, achromatic value noise. The lattice lives on the road
// plane, so it does not follow the car or change with the Orbit camera.
__device__ inline float lattice(int x,int y) {
    unsigned h=unsigned(x)*0x8da6b343u ^ unsigned(y)*0xd8163841u;
    h=(h^(h>>16))*0x7feb352du;
    return float((h^(h>>15))&65535u)*(2.f/65535.f)-1.f;
}

__device__ inline float noise(float x,float y) {
    const int a=int(floorf(x)),b=int(floorf(y));
    const float u=x-a,v=y-b;
    return (1-v)*((1-u)*lattice(a,b)+u*lattice(a+1,b))+
           v*((1-u)*lattice(a,b+1)+u*lattice(a+1,b+1));
}

__global__ void fillFloor(Gaussian* road,const Cell* field,float now,bool hasHistory,Anchor anchor) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=side*side || (hasHistory && road[i].opacity>0)) return;
    road[i].opacity=0;
    const float x=(i%side+.5f-.5f*side)*pitch,y=(i/side+.5f-.5f*side)*pitch;
    const float d2=x*x+y*y;
    if (d2>=radius*radius) return;
    const float u=x/spacing+.5f*(fieldSide-1),v=y/spacing+.5f*(fieldSide-1);
    if (field[int(v+.5f)*fieldSide+int(u+.5f)].w<0) return;
    Cell sum{};
    for (int b=int(v);b<=int(v)+1;++b)
        for (int a=int(u);a<=int(u)+1;++a) {
            const auto s=field[b*fieldSide+a];
            if (s.w<=0) continue;
            const float w=(1.f-fabsf(u-a))*(1.f-fabsf(v-b))*s.w;
            sum.r+=w*s.r; sum.g+=w*s.g; sum.b+=w*s.b; sum.w+=w;
            sum.grain+=w*s.grain;
        }
    const float confidence=sum.w*fminf(1.f,(radius-sqrtf(d2))*2.f);
    if (confidence<.08f) return;
    const float px=anchor.c*x-anchor.s*y+anchor.x,py=anchor.s*x+anchor.c*y+anchor.y;
    const float grain=sum.grain*(.65f*noise(px*14,py*14)+.35f*noise(px*6,py*6));
    road[i]={x,y,0,.96f,0,0,0,1,pitch,pitch,pitch*.12f,confidence,
             linear(fmaxf(0.f,sum.r+grain)/sum.w),linear(fmaxf(0.f,sum.g+grain)/sum.w),
             linear(fmaxf(0.f,sum.b+grain)/sum.w),now};
}
} // namespace ndv::road
