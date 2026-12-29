#include "app.h"
#include "demo_session.h"
#include "depth_api.h"
#include <windows.h>
#include <winrt/base.h>
#include <future>
#include <iostream>
#include <new>
#include <stdexcept>
#include <utility>

namespace ndv {
namespace {
using namespace recording;

void check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Library {
    HMODULE module;
    explicit Library(const fs::path& path) : module(LoadLibraryExW(path.c_str(),nullptr,LOAD_WITH_ALTERED_SEARCH_PATH)) {
        if (!module) {
            const auto code=GetLastError();
            throw std::runtime_error("Cannot load "+path.u8string()+" or its dependencies (Windows error "+
                std::to_string(code)+"). Check the x64 CUDA and TensorRT runtimes.");
        }
    }
    ~Library() { FreeLibrary(module); }
    Library(const Library&)=delete;
    Library& operator=(const Library&)=delete;
    template<class T> T entry(const char* name) const {
        auto fn=GetProcAddress(module,name);
        if (!fn) throw std::runtime_error(std::string("Missing inference entry ")+name);
        return reinterpret_cast<T>(fn);
    }
};

struct Surface final : DepthSurface {
    void* memory=nullptr;
    Surface() {
        constexpr size_t bytes=6*width*height*sizeof(float);
        check(cudaMalloc(&memory,bytes+6*imageBytes));
        depth=static_cast<float*>(memory);
        rgb=static_cast<unsigned char*>(memory)+bytes;
    }
    ~Surface() { cudaFree(memory); }
    Surface(const Surface&)=delete;
    Surface& operator=(const Surface&)=delete;
};

using Images=std::array<Image,6>;
static_assert(sizeof(Images)==6*imageBytes);

// Only the producer touches the pinned batch. Its stream can copy the next
// batch while TensorRT reads the previous one on a different stream.
class Upload {
    cudaStream_t stream=nullptr;
    Images* host=nullptr;
public:
    Upload() {
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        void* storage=nullptr;
        auto status=cudaMallocHost(&storage,sizeof(Images));
        if (status!=cudaSuccess) { cudaStreamDestroy(stream); check(status); }
        host=new (storage) Images;
    }
    Upload(const Upload&)=delete;
    Upload& operator=(const Upload&)=delete;
    ~Upload() {
        cudaStreamSynchronize(stream);
        cudaFreeHost(host);
        cudaStreamDestroy(stream);
    }
    Images& images() { return *host; }
    void copy(Surface& target) {
        check(cudaMemcpyAsync(target.rgb,host,sizeof(Images),cudaMemcpyHostToDevice,stream));
        // The pending slot may be replaced immediately, even while paused.
        // Publish only completed copies and never wait on inference or Vulkan.
        check(cudaStreamSynchronize(stream));
    }
};

class Inference final : public BatchProcessor {
    Library runtime;
    Library library;
    decltype(&depth::ndv_depth_run) run;
    decltype(&depth::ndv_depth_close) close;
    void* handle=nullptr;
    cudaStream_t stream=nullptr;
    std::vector<std::shared_ptr<Surface>> buffers;
    Upload upload;
public:
    Inference(const Settings& settings,int ordinal)
        : BatchProcessor(ordinal), runtime(fs::u8path(settings.runtime)),
          library(fs::u8path(settings.directory)/"ndv_depth_trt.dll"),
          run(library.entry<decltype(run)>("ndv_depth_run")),
          close(library.entry<decltype(close)>("ndv_depth_close")) {
        auto open=library.entry<decltype(&depth::ndv_depth_open)>("ndv_depth_open");
        // History + one current/evicted view, latest result, prediction,
        // pending upload and producer. Only the producer leases free slots.
        for (unsigned i=0; i<settings.history+5; ++i) buffers.push_back(std::make_shared<Surface>());
        char error[2048]{};
        if (open(fs::u8path(settings.engine).c_str(),ordinal,&handle,error,sizeof(error)))
            throw std::runtime_error("Engine "+settings.engine+": "+error);
        auto status=cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking);
        if (status!=cudaSuccess) { close(handle); check(status); }
    }
    ~Inference() override {
        cudaStreamSynchronize(stream);
        close(handle);
        cudaStreamDestroy(stream);
    }
    void bindThread() const override { check(cudaSetDevice(device)); }

    std::shared_ptr<DepthSurface> prepare(const Batch& batch) override {
        auto& images=upload.images();
        std::array<std::future<void>,6> jobs;
        for (size_t c=0; c<jobs.size(); ++c) {
            jobs[c]=std::async(std::launch::async,[&,c] {
                readImage(batch.cameras[c].path,images[c]);
            });
        }
        for (auto& job:jobs) job.get();
        for (auto& buffer:buffers) {
            if (buffer.use_count()!=1) continue;
            upload.copy(*buffer);
            return buffer;
        }
        throw std::runtime_error("No reusable depth buffer");
    }

    void predict(const Batch& batch,DepthSurface& gpu,LiveCamera* cameras) override {
        float ext[96], k[54], scale=0;
        batch.calibration(ext,k,cameras);
        char error[2048]{};
        if (run(handle,gpu.rgb,ext,k,gpu.depth,stream,&scale,error,sizeof(error))) {
            cudaStreamSynchronize(stream);
            throw std::runtime_error(error);
        }
    }
};

void verify(const Catalog& catalog, BatchProcessor& model) {
    size_t batches=0;
    for (const auto& entry:catalog) {
        const auto& scene=entry.second;
        for (const auto& batch:scene) {
            for (const auto& camera:batch.cameras) {
                std::error_code ec;
                auto bytes=fs::file_size(camera.path,ec);
                if (ec || !bytes) throw std::runtime_error("Missing or empty camera image: "+camera.path.u8string());
            }
        }
        auto surface=model.prepare(scene.front());
        LiveCamera cameras[6]{};
        model.predict(scene.front(),*surface,cameras);
        batches+=scene.size();
    }
    std::cout<<"PASS: "<<batches<<" synchronized batches, first depth prediction for "
             <<catalog.size()<<" scene(s)"<<std::endl;
}
} // namespace

void runDemo(Settings& settings) {
    winrt::init_apartment(winrt::apartment_type::multi_threaded);
    struct Cleanup { ~Cleanup(){winrt::uninit_apartment();} } cleanup;
    resolvePaths(settings);
    checkFiles(settings);
    const auto root=fs::u8path(settings.root);
    if (!selectScenes(settings,names(root))) return;
    std::cout<<"Native nuScenes replay and CUDA inference"<<std::endl;
    auto catalog=load(root,settings.scenes);
    Inference model(settings,0);
    if (settings.check) {
        verify(catalog,model);
        initialize(std::nullopt,Mode::InteropTest,{});
        std::cout.flush();
        return;
    }
    auto source=makeNativeReplay(settings,std::move(catalog),model);
    play(settings,*source);
}
} // namespace ndv
