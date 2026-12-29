#include "demo_session.h"
#include <windows.h>
#include <winrt/base.h>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace ndv::recording {
namespace {
using Clock=std::chrono::steady_clock;
using Micros=std::chrono::microseconds;

struct Observation {
    const Batch* batch=nullptr;
    std::shared_ptr<DepthSurface> surface;
};

struct Result {
    Observation view;
    LiveInput frame{};
    Clock::time_point readyAt{};
};

// The input clock, the inference stream and the render loop advance
// independently. Only the newest waiting item on either side is retained.
class InputWorkers {
    const Recording& batches;
    BatchProcessor& inference;
    std::mutex mutex;
    std::condition_variable changed;
    Clock::time_point start=Clock::now(), pausedAt;
    bool paused=false, stopped=false, decoded=false, finished=false;
    std::exception_ptr failure;
    Observation pending;
    Result latest;
    winrt::handle ready{CreateEventW(nullptr,TRUE,FALSE,nullptr)};
    std::thread producer, worker;

    template<class F> void protect(F work) {
        try { work(); }
        catch (...) {
            std::lock_guard lock(mutex);
            if (!failure) failure=std::current_exception();
            stopped=true;
            SetEvent(ready.get());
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
        inference.bindThread();
        for (size_t i=0; i<batches.size() && next(i); ++i) {
            Observation input;
            input.batch=&batches[i];
            input.surface=inference.prepare(*input.batch);
            if (!input.surface) throw std::runtime_error("Missing input surface");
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
        inference.bindThread();
        for (;;) {
            std::unique_lock lock(mutex);
            changed.wait(lock,[&]{return stopped || (!paused && (pending.surface || decoded));});
            if (stopped) return;
            if (!pending.surface) {
                finished=true;
                return;
            }
            auto view=std::move(pending);
            lock.unlock();
            Result result;
            auto& frame=result.frame;
            frame.index=view.batch->index;
            frame.rgb=view.surface->rgb;
            frame.depth=view.surface->depth;
            inference.predict(*view.batch,*view.surface,frame.cameras);
            result.readyAt=Clock::now();
            result.view=std::move(view);
            lock.lock();
            if (stopped) return;
            latest=std::move(result);
            winrt::check_bool(SetEvent(ready.get()));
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
    InputWorkers(const Recording& data,BatchProcessor& model)
        : batches(data), inference(model) {
        if (!ready) winrt::throw_last_error();
        worker=std::thread([this]{protect([this]{predict();});});
        try { producer=std::thread([this]{protect([this]{decode();});}); }
        catch (...) { stop(); throw; }
    }
    ~InputWorkers() { stop(); }
    HANDLE depthEvent() const { return ready.get(); }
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
        if (!latest.view.surface) return finished ? PollResult::End : PollResult::Idle;
        result=std::move(latest);
        winrt::check_bool(ResetEvent(ready.get()));
        return PollResult::Frame;
    }
};

// A new scene gets new workers, its own depth notification, and no old views.
class SceneSession {
    const unsigned limit;
    const bool temporal;
    Result current;
    std::deque<Observation> history;
    std::vector<std::shared_ptr<DepthSurface>> borrowed;
    // Declared last so both threads join before any retained view is released.
    InputWorkers workers;

    void road(LiveInput& frame,const Batch& batch) {
        if (!limit) return;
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
            history.push_front(current.view);
            if (history.size()>limit) history.pop_back();
        }
    }
public:
    SceneSession(const Recording& data,BatchProcessor& model,unsigned historyLimit,bool enableTemporal)
        : limit(historyLimit), temporal(enableTemporal), workers(data,model) {}
    void pause(bool paused) { workers.pause(paused); }
    void* depthEvent() const { return workers.depthEvent(); }

    PollResult poll(LiveInput& frame,Clock::time_point& depthReadyAt) {
        const auto previous=current.view.batch;
        // The previous generation consumed all borrowed views before its
        // visible-count event. Sorting and gathering only read private data.
        borrowed.clear();
        auto state=workers.poll(current);
        if (state!=PollResult::Frame) return state;
        depthReadyAt=current.readyAt;
        frame=current.frame;
        const auto& batch=*current.view.batch;
        if (previous) {
            auto gap=batch.stamp()-previous->stamp();
            if (gap<=0 || gap>800000 || batch.index<=previous->index) history.clear();
            if (temporal) batch.toPrevious(*previous,frame);
        }
        road(frame,batch);
        return state;
    }
};

class NativeReplay final : public Replay {
    const unsigned history;
    const bool temporal;
    Catalog catalog;
    BatchProcessor& model;
    std::unique_ptr<SceneSession> session;
public:
    NativeReplay(const Settings& s,Catalog data,BatchProcessor& processor)
        : history(s.history), temporal(s.temporal), catalog(std::move(data)), model(processor) {
        if (history>maxRoadHistory) throw std::invalid_argument("Too many road observations");
        device=model.device;
    }
    void start(const std::string& scene) override {
        // Release the old session before the new producer can lease pooled buffers.
        session.reset();
        depthReadyAt={};
        const auto& data=catalog.at(scene);
        if (data.empty()) throw std::runtime_error("Empty recording: "+scene);
        session=std::make_unique<SceneSession>(data,model,history,temporal);
    }
    void pause(bool paused) override { session->pause(paused); }
    void* depthEvent() const override { return session ? session->depthEvent() : nullptr; }
    PollResult poll(LiveInput& frame) override { return session->poll(frame,depthReadyAt); }
};
} // namespace

std::unique_ptr<Replay> makeNativeReplay(const Settings& settings,Catalog catalog,
                                         BatchProcessor& processor) {
    return std::make_unique<NativeReplay>(settings,std::move(catalog),processor);
}
} // namespace ndv::recording
