#pragma once
#include "live_cuda.h"
#include <cuda_runtime.h>

namespace ndv::surface {
constexpr int width=336, height=196, pixels=width*height;
// CAM_BACK includes the ego body from row 185. Never use these pixels
// as neighbours when refining the final road row.
constexpr int rearRows=185;

// A flat road viewed through the calibrated rig gives a metric reference.
// Check two separate image bands: a wall at constant depth should not vote.
__global__ void roadBands(const __grid_constant__ LiveInput input,float* bands) {
    const int b=blockIdx.x, c=b/2;
    const auto& cam=input.cameras[c];
    const float* r=cam.pose;
    if (threadIdx.x==0) bands[b]=0;
    if (!(r[11]>.5f && r[11]<4.f)) return;
    __shared__ unsigned bins[200];
    if (threadIdx.x<200) bins[threadIdx.x]=0;
    __syncthreads();
    for (int k=threadIdx.x;k<100*10;k+=blockDim.x) {
        const int u=68+2*(k%100), v=134+28*(b%2)+2*(k/100);
        const float dz=r[8]*(u-cam.cx)/cam.fx+r[9]*(v-cam.cy)/cam.fy+r[10];
        const float invZ=-dz/r[11];
        if (invZ<1.f/15 || invZ>1.f/1.5f) continue;
        const float ratio=input.depth[c*pixels+v*width+u]*invZ;
        if (ratio>.25f && ratio<1.95f) atomicAdd(&bins[int(100*ratio)],1u);
    }
    __syncthreads();
    if (threadIdx.x) return;
    unsigned count=0, cumulative=0;
    for (unsigned n : bins) count+=n;
    if (count<300) return;
    int k=0;
    while (2*(cumulative+bins[k])<count) cumulative+=bins[k++];
    unsigned support=0;
    for (int j=0;j<200;++j) if (abs(k-j)*6<=k) support+=bins[j];
    if (support*2>=count) bands[b]=(k+.5f)*.01f;
}

__global__ void cameraScales(const float* bands,float* scales) {
    float ratios[6]{}, sorted[6];
    int count=0;
    for (int c=0;c<6;++c) {
        const float a=bands[2*c], b=bands[2*c+1];
        if (a<=0 || b<=0 || fabsf(a-b)>.22f*fminf(a,b)) continue;
        const float ratio=ratios[c]=.5f*(a+b);
        int j=count++;
        while (j>0 && sorted[j-1]>ratio) { sorted[j]=sorted[j-1]; --j; }
        sorted[j]=ratio;
    }
    // A camera with a blocked road uses the rig median. Bound outliers so
    // the relative scales of neighbouring cameras cannot diverge freely.
    const float median=count>=3 ? .5f*(sorted[count/2]+sorted[(count-1)/2]) : 1.f;
    for (int c=0;c<6;++c) {
        float ratio=median;
        if (count>=3 && ratios[c]>0)
            ratio=fminf(1.30f*median,fmaxf(.75f*median,ratios[c]));
        scales[c]=fminf(1.95f,fmaxf(.70f,1.f/ratio));
    }
}

__device__ inline int contrast(const unsigned char* a,const unsigned char* b) {
    return max(abs(int(a[0])-b[0]),max(abs(int(a[1])-b[1]),abs(int(a[2])-b[2])));
}

// Look for two plateaus separated by a transition in both depth and RGB.
// Compare endpoint slopes to the full step so that a painted stripe on
// a sloping wall does not pull pixels toward either endpoint.
template<int reach>
__device__ inline void resolve(const float* p,const unsigned char* rgb,int stride,
                               float& best,float& result) {
    const int outer=reach*stride, inner=outer-stride;
    const float a=p[-outer], b=p[outer];
    const float nearZ=fminf(a,b), farZ=fmaxf(a,b);
    if (!(nearZ>.3f && farZ<100.f && farZ>1.14f*nearZ && farZ<2.5f*nearZ &&
          *p>nearZ*1.035f && *p<farZ*.965f)) return;
    const float da=fabsf(p[-inner]-a), db=fabsf(p[inner]-b);
    if (!(da<.016f*a && db<.016f*b && (da+db)*reach<.5f*(farZ-nearZ))) return;
    // A third, locally flat surface may be a thin object between the two.
    const float flat=.012f*(*p);
    if (fabsf(*p-p[-stride])<flat && fabsf(*p-p[stride])<flat) return;
    const int left=contrast(rgb,rgb-3*outer), right=contrast(rgb,rgb+3*outer);
    if (min(left,right)>24 || abs(left-right)<=best) return;
    const int step=left<right ? -stride : stride;
    // Require an uninterrupted colour match to the chosen side and
    // monotone depth between the plateaus. Do not jump across a pole.
    const float sign=b>a ? 1.f : -1.f;
    for (int k=1;k<reach;++k) {
        if (contrast(rgb,rgb+3*k*step)>24) return;
        const float lo=p[-k*stride], hi=p[k*stride];
        if (!(lo>.3f && hi>.3f && sign*(p[-(k-1)*stride]-lo)>=-.01f*lo &&
              sign*(hi-p[(k-1)*stride])>=-.01f*hi)) return;
    }
    best=float(abs(left-right));
    result=left<right ? p[-inner] : p[inner];
}

__global__ void refine(const __grid_constant__ LiveInput input,const float* scales,float* output) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=LiveCuda::cameraCount) return;
    const int x=i%width, y=(i%pixels)/width;
    const int rows=i/pixels==4 ? rearRows : height;
    const auto rgb=input.rgb+3*i;
    const auto p=input.depth+i;
    const float z=*p;
    output[i]=0;
    if (y>=rows || !(z>.3f && z<100.f)) return;
    float result=z, best=20;
    if (x>=3 && x<width-3) resolve<3>(p,rgb,1,best,result);
    if (y>=3 && y<rows-3) resolve<3>(p,rgb,width,best,result);
    if (result==z) {
        if (x>=6 && x<width-6) resolve<6>(p,rgb,1,best,result);
        if (y>=6 && y<rows-6) resolve<6>(p,rgb,width,best,result);
    }
    if (result==z && x>0 && x<width-1 && y>0 && y<rows-1) {
        // Average relative residuals, excluding dissimilar depths and colours.
        float sum=0, total=2;
        for (int dy=-1;dy<=1;++dy) for (int dx=-1;dx<=1;++dx) {
            const int j=dy*width+dx;
            const float delta=p[j]-z;
            if (j==0 || !(fabsf(delta)<.045f*z)) continue;
            const float dz=delta/(.025f*z), dc=contrast(rgb,rgb+3*j)/24.f;
            const float weight=1.f/(1.f+dz*dz+dc*dc);
            sum+=weight*delta;
            total+=weight;
        }
        result+=sum/total;
    }
    output[i]=result*scales[i/pixels];
}
} // namespace ndv::surface
