#include "app.h"
#include "demo.h"
#include "depth_api.h"
#include "nuscenes.h"
#include <windows.h>
#include <winrt/base.h>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <thread>
#include <algorithm>

namespace ndv {
namespace {
using namespace recording;
using Clock=std::chrono::steady_clock;
using Micros=std::chrono::microseconds;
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

struct Surface {
    void* memory=nullptr;
    float* depth;
    unsigned char* rgb;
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

struct Images {
    const Batch* batch=nullptr;
    std::array<Image,6> rgb;
};
struct Result {
    const Batch* batch=nullptr;
    std::shared_ptr<Surface> surface;
    LiveInput frame{};
};

class Inference {
    Library runtime;
    Library library;
    decltype(&depth::ndv_depth_run) run;
    decltype(&depth::ndv_depth_close) close;
    void* handle=nullptr;
    cudaStream_t stream=nullptr;
    std::vector<std::shared_ptr<Surface>> buffers;
public:
    Inference(const Settings& settings,int ordinal)
        : runtime(fs::u8path(settings.runtime)),
          library(fs::u8path(settings.directory)/"ndv_depth_trt.dll"),
          run(library.entry<decltype(run)>("ndv_depth_run")),
          close(library.entry<decltype(close)>("ndv_depth_close")) {
        auto open=library.entry<decltype(&depth::ndv_depth_open)>("ndv_depth_open");
        // In addition to history, allow for evicted references held by the
        // renderer, a current frame, a waiting frame and an in-flight prediction.
        for (unsigned i=0; i<settings.history+4; ++i) buffers.push_back(std::make_shared<Surface>());
        char error[2048]{};
        if (open(fs::u8path(settings.engine).c_str(),ordinal,&handle,error,sizeof(error)))
            throw std::runtime_error("Engine "+settings.engine+": "+error);
        auto status=cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking);
        if (status!=cudaSuccess) { close(handle); check(status); }
    }
    ~Inference() {
        cudaStreamSynchronize(stream);
        close(handle);
        cudaStreamDestroy(stream);
    }
    Result predict(const Images& input) {
        Result result;
        for (auto& buffer:buffers) {
            if (buffer.use_count()==1) { result.surface=buffer; break; }
        }
        if (!result.surface) throw std::runtime_error("No reusable depth buffer");
        result.batch=input.batch;
        auto& frame=result.frame;
        auto& gpu=*result.surface;
        frame.index=input.batch->index;
        frame.rgb=gpu.rgb;
        frame.depth=gpu.depth;
        float ext[96], k[54], scale=0;
        input.batch->calibration(ext,k,frame.cameras);
        static_assert(sizeof(input.rgb)==6*imageBytes);
        check(cudaMemcpyAsync(gpu.rgb,input.rgb.data(),sizeof(input.rgb),cudaMemcpyHostToDevice,stream));
        char error[2048]{};
        if (run(handle,gpu.rgb,ext,k,gpu.depth,stream,&scale,error,sizeof(error))) {
            cudaStreamSynchronize(stream);
            throw std::runtime_error(error);
        }
        return result;
    }
};

// The input clock, the inference stream and the render loop advance
// independently. Only the newest waiting item on either side is retained.
class Session {
    const Recording& batches;
    Inference& inference;
    int ordinal;
    std::mutex mutex;
    std::condition_variable changed;
    Clock::time_point start=Clock::now(), pausedAt;
    bool paused=false, stopped=false, decoded=false, finished=false;
    std::exception_ptr failure;
    std::unique_ptr<Images> pending;
    Result latest;
    std::thread producer, worker;

    template<class F> void protect(F work) {
        try { work(); }
        catch (...) {
            std::lock_guard lock(mutex);
            if (!failure) failure=std::current_exception();
            stopped=true;
            changed.notify_all();
        }
    }
    bool next(size_t& index) {
        std::unique_lock lock(mutex);
        const auto origin=batches.front().origin;
        while (!stopped) {
            if (paused) {
                changed.wait(lock);
                continue;
            }
            auto now=Clock::now();
            auto due=start+Micros(batches[index].stamp()-origin);
            if (now<due) {
                changed.wait_until(lock,due);
                continue;
            }
            // Expire work before opening any images. Never look ahead for pixels.
            while (index+1<batches.size() && start+Micros(batches[index+1].stamp()-origin)<=now)
                ++index;
            return true;
        }
        return false;
    }
    void decode() {
        for (size_t i=0; i<batches.size() && next(i); ++i) {
            auto input=std::make_unique<Images>();
            input->batch=&batches[i];
            std::array<std::future<void>,6> jobs;
            for (size_t c=0; c<jobs.size(); ++c) {
                jobs[c]=std::async(std::launch::async,[&,c] {
                    readImage(input->batch->cameras[c].path,input->rgb[c]);
                });
            }
            for (auto& job:jobs) job.get();
            std::lock_guard lock(mutex);
            if (stopped) return;
            pending=std::move(input);
            changed.notify_all();
        }
        std::lock_guard lock(mutex);
        decoded=true;
        changed.notify_all();
    }
    void predict() {
        check(cudaSetDevice(ordinal));
        for (;;) {
            std::unique_lock lock(mutex);
            changed.wait(lock,[&]{return stopped || (!paused && (pending || decoded));});
            if (stopped) return;
            if (!pending) {
                finished=true;
                return;
            }
            auto input=std::move(pending);
            lock.unlock();
            auto result=inference.predict(*input);
            lock.lock();
            if (stopped) return;
            latest=std::move(result);
        }
    }
    void stop() {
        {
            std::lock_guard lock(mutex);
            stopped=true;
            changed.notify_all();
        }
        if (producer.joinable()) producer.join();
        if (worker.joinable()) worker.join();
    }
public:
    Session(const Recording& data,Inference& model,int device)
        : batches(data), inference(model), ordinal(device) {
        worker=std::thread([this]{protect([this]{predict();});});
        try { producer=std::thread([this]{protect([this]{decode();});}); }
        catch (...) { stop(); throw; }
    }
    ~Session() { stop(); }
    void pause(bool value) {
        std::lock_guard lock(mutex);
        if (paused==value) return;
        paused=value;
        if (paused) pausedAt=Clock::now();
        else start+=Clock::now()-pausedAt;
        changed.notify_all();
    }
    PollResult poll(Result& result) {
        std::lock_guard lock(mutex);
        if (failure) std::rethrow_exception(failure);
        if (!latest.surface) return finished ? PollResult::End : PollResult::Idle;
        result=std::move(latest);
        return PollResult::Frame;
    }
};

struct Observation {
    const Batch* batch;
    std::shared_ptr<Surface> surface;
};

class NativeReplay final : public Replay {
    const Settings& settings;
    Catalog catalog;
    Inference model;
    std::unique_ptr<Session> session;
    Result current;
    std::deque<Observation> history;
    std::vector<std::shared_ptr<Surface>> borrowed;

    void road(LiveInput& frame,const Batch& batch) {
        if (!settings.history) return;
        while (!history.empty() && batch.stamp()-history.back().batch->earliest>5000000)
            history.pop_back();
        bool distinct=history.empty() || history.front().batch->stamp()<batch.earliest;
        for (auto& observation : history) {
            auto& view=*observation.batch;
            const auto& a=view.worldFromEgo.m;
            const auto& b=batch.worldFromEgo.m;
            if (std::hypot(a[3]-b[3],a[7]-b[7])<.7) distinct=false;
            if (view.stamp()>=batch.earliest) continue;
            auto& target=frame.history[frame.historyCount++];
            view.projectRoad(batch,target);
            target.depth=observation.surface->depth;
            target.rgb=observation.surface->rgb;
            // Keep even an evicted view alive through this frame's GPU reads.
            borrowed.push_back(observation.surface);
        }
        if (distinct) {
            history.push_front({&batch,current.surface});
            if (history.size()>settings.history) history.pop_back();
        }
    }
public:
    NativeReplay(const Settings& s,Catalog data)
        : settings(s), catalog(std::move(data)), model(s,device) {}
    void verify() {
        auto images=std::make_unique<Images>();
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
            images->batch=&scene.front();
            for (size_t i=0; i<images->rgb.size(); ++i)
                readImage(images->batch->cameras[i].path,images->rgb[i]);
            model.predict(*images);
            batches+=scene.size();
        }
        std::cout<<"PASS: "<<batches<<" synchronized batches, first depth prediction for "
                 <<catalog.size()<<" scene(s)"<<std::endl;
    }
    void start(const std::string& scene) override {
        session.reset();
        current={};
        history.clear();
        borrowed.clear();
        session=std::make_unique<Session>(catalog.at(scene),model,device);
    }
    void pause(bool paused) override { session->pause(paused); }
    PollResult poll(LiveInput& frame) override {
        const auto previous=current.batch;
        auto state=session->poll(current);
        if (state!=PollResult::Frame) return state;
        // LiveCuda::order has completed before the next render poll.
        borrowed.clear();
        frame=current.frame;
        const auto& batch=*current.batch;
        if (previous) {
            auto gap=batch.stamp()-previous->stamp();
            if (gap<=0 || gap>800000 || batch.index<=previous->index) history.clear();
            if (settings.temporal) batch.toPrevious(*previous,frame);
        }
        road(frame,batch);
        return state;
    }
};
} // namespace

void runDemo(Settings& settings) {
    winrt::init_apartment(winrt::apartment_type::multi_threaded);
    struct Cleanup { ~Cleanup(){winrt::uninit_apartment();} } cleanup;
    resolvePaths(settings);
    checkFiles(settings);
    const auto root=fs::u8path(settings.root);
    if (!selectScenes(settings,names(root))) return;
    std::cout<<"Native nuScenes replay and CUDA inference"<<std::endl;
    NativeReplay source(settings,load(root,settings.scenes));
    if (settings.check) {
        source.verify();
        initialize(std::nullopt,Mode::InteropTest,{});
    } else play(settings,source);
}
} // namespace ndv
