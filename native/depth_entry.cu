#define NDV_DEPTH_EXPORTS
#include "depth_api.h"
#include "depth_backend.h"
#include "depth_geometry.h"
#include <cuda_runtime.h>
#include <cstdio>

namespace ndv::depth {
namespace {
void check(cudaError_t result) {
    if (result!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

__global__ void normalize(const unsigned char* rgb,float* image) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=pixels) return;
    const int plane = width*height;
    const int j = (i/plane)*3*plane+i%plane;
    image[j] = (rgb[i*3]/255.f-.485f)/.229f;
    image[j+plane] = (rgb[i*3+1]/255.f-.456f)/.224f;
    image[j+plane*2] = (rgb[i*3+2]/255.f-.406f)/.225f;
}

__global__ void metric(float* depth,float scale,int* invalid) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=pixels) return;
    const float d = depth[i]/scale;
    if (!(d>0) || !isfinite(d)) atomicExch(invalid,1);
    depth[i] = d;
}

struct Scratch {
    float image[pixels*3];
    alignas(256) float pose[views*9];
    alignas(256) float centers[views*3];
    int invalid;
};
static_assert(offsetof(Scratch,pose)%256==0 && offsetof(Scratch,centers)%256==0);

// Keep transfers on the inference stream asynchronous even while the
// rendering thread submits CUDA/Vulkan external semaphore operations.
struct HostScratch {
    float poses[views*9], centers[views*3];
    int invalid;
};

class Pipeline {
    int device;
    std::unique_ptr<IDepthEstimator> model;
    Scratch* scratch=nullptr;
    HostScratch* host=nullptr;
public:
    Pipeline(const wchar_t* path,int ordinal) : device(ordinal) {
        check(cudaSetDevice(device));
        model=load(path,device);
        check(cudaMalloc(&scratch,sizeof(Scratch)));
        try { check(cudaMallocHost(&host,sizeof(HostScratch))); }
        catch (...) { cudaFree(scratch); throw; }
    }
    ~Pipeline() { cudaFreeHost(host); cudaFree(scratch); }
    float run(const unsigned char* rgb,const float* extrinsics,const float* intrinsics,
              float* depth,cudaStream_t stream) {
        if (!rgb || !extrinsics || !intrinsics || !depth || !stream)
            throw std::invalid_argument("Missing depth input, output or CUDA stream");
        check(cudaSetDevice(device));
        const auto world=encode(extrinsics,intrinsics,host->poses);
        try {
            check(cudaMemcpyAsync(scratch->pose,host->poses,sizeof(host->poses),cudaMemcpyHostToDevice,stream));
            normalize<<<(pixels+255)/256,256,0,stream>>>(rgb,scratch->image);
            check(cudaGetLastError());
            model->enqueue({scratch->image,scratch->pose,depth,scratch->centers},stream);
            check(cudaMemcpyAsync(host->centers,scratch->centers,sizeof(host->centers),cudaMemcpyDeviceToHost,stream));
            check(cudaStreamSynchronize(stream));
            const float scale=modelScale(world,host->centers);
            check(cudaMemsetAsync(&scratch->invalid,0,sizeof(int),stream));
            metric<<<(pixels+255)/256,256,0,stream>>>(depth,scale,&scratch->invalid);
            check(cudaGetLastError());
            check(cudaMemcpyAsync(&host->invalid,&scratch->invalid,sizeof(int),cudaMemcpyDeviceToHost,stream));
            check(cudaStreamSynchronize(stream));
            if (host->invalid) throw std::runtime_error("Invalid DA3 metric depth");
            return scale;
        } catch (...) {
            // The caller may free the input and output tensors on failure.
            cudaStreamSynchronize(stream);
            throw;
        }
    }
};

template<class Function>
int protect(char* error,unsigned size,Function function) noexcept {
    try {
        function();
        return 0;
    } catch (const std::exception& ex) {
        if (error && size) std::snprintf(error,size,"%s",ex.what());
    } catch (...) {
        if (error && size) std::snprintf(error,size,"Unknown depth backend failure");
    }
    return -1;
}
}

extern "C" __declspec(dllexport) int ndv_depth_open(const wchar_t* path,int device,
        void** handle,char* error,unsigned size) noexcept {
    return protect(error,size,[&] {
        if (!handle || !path) throw std::invalid_argument("Missing model path or handle");
        *handle=new Pipeline(path,device);
    });
}

extern "C" __declspec(dllexport) int ndv_depth_run(void* handle,const unsigned char* rgb,
        const float* ext,const float* k,float* depth,cudaStream_t stream,float* scale,
        char* error,unsigned size) noexcept {
    return protect(error,size,[&] {
        if (!handle || !scale) throw std::invalid_argument("Missing backend or scale output");
        *scale=static_cast<Pipeline*>(handle)->run(rgb,ext,k,depth,stream);
    });
}

extern "C" __declspec(dllexport) void ndv_depth_close(void* handle) noexcept {
    delete static_cast<Pipeline*>(handle);
}
} // namespace ndv::depth
