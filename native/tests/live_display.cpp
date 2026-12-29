#include "app.h"
#include "live_cuda.h"
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace ndv;

void check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// Red before restart, blue on the second update afterwards. Capture once,
// after the Orbit test has resized the swapchain and restored the camera.
unsigned captures=0;
int inspect(const void* data, uint32_t width, uint32_t height, int bgra) {
    const auto* bytes=static_cast<const uint8_t*>(data);
    size_t blue=0, red=0;
    uint64_t hash=14695981039346656037ull;
    for (size_t i=0;i<size_t(width)*height*4;i+=4) {
        const int r=bytes[i+(bgra ? 2 : 0)], b=bytes[i+(bgra ? 0 : 2)];
        blue+=b-r>150;
        red+=r-b>150;
        for (int j=0;j<4;++j) hash=(hash^bytes[i+j])*1099511628211ull;
    }
    ++captures;
    std::cout<<"Snapshot "<<width<<"x"<<height<<" blue="<<blue<<" red="<<red<<" hash="<<hash<<'\n';
    return blue>width*height/100 && blue>red*4 ? 0 : -1;
}

struct Source final : LiveSource {
    float* depth{};
    uint8_t* rgb{};
    unsigned polls=0, restarts=0, displayed=0;
    Source() {
        check(cudaGetDevice(&device));
        captureIndex=2;
        capture=inspect;
        transition=false;
    }
    ~Source() override {
        cudaFree(rgb);
        cudaFree(depth);
    }

    PollResult poll(LiveInput& input) override {
        ++polls;
        if (polls==4) return PollResult::Reset;
        if (polls!=1 && polls!=5 && polls!=6) return PollResult::Idle;
        constexpr auto n=LiveCuda::cameraCount;
        if (!depth) {
            check(cudaMalloc(reinterpret_cast<void**>(&depth),n*sizeof(float)));
            check(cudaMalloc(reinterpret_cast<void**>(&rgb),3*n));
            const std::vector<float> plane(n,6.f);
            check(cudaMemcpy(depth,plane.data(),n*sizeof(float),cudaMemcpyHostToDevice));
        }
        std::vector<uint8_t> pixels(3*n);
        for (size_t i=polls==6 ? 2 : 0;i<pixels.size();i+=3) pixels[i]=255;
        check(cudaMemcpy(rgb,pixels.data(),pixels.size(),cudaMemcpyHostToDevice));
        input.depth=depth;
        input.rgb=rgb;
        input.index=polls==6 ? 2 : 1;
        input.previousIndex=input.index-1;
        input.toPrevious[0]=input.toPrevious[5]=input.toPrevious[10]=1;
        for (auto& cam:input.cameras)
            cam={{0,0,1,1.38f,-1,0,0,0,0,-1,0,1.5f},336,336,168,98,.1f*input.index};
        return PollResult::Frame;
    }
    void presented(unsigned index,unsigned visible,unsigned fused,unsigned,float) override {
        if (polls==4 || index!=(polls<6 ? 1u : 2u))
            throw std::runtime_error("Unexpected live frame after reset");
        if (polls==5 && visible && !fused) ++restarts;
        ++displayed;
    }
};
} // namespace

int main() try {
    Source source;
    Options opts;
    opts.live=&source;
    initialize(std::nullopt,Mode::OrbitTest,opts);
    if (source.restarts!=1 || source.displayed!=17 || captures!=1)
        throw std::runtime_error("Incomplete live display test");
    std::cout<<"PASS: live buffer reuse, resize, reset and snapshot"<<std::endl;
    return 0;
} catch (const std::exception& error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
