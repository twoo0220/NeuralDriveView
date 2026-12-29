#include "demo_session.h"
#include <windows.h>
#include <iostream>
#include <stdexcept>

using namespace ndv;
using namespace ndv::recording;

namespace {
void require(bool condition,const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct FakeProcessor final : BatchProcessor {
    FakeProcessor() : BatchProcessor(0) {}
    float depth=4;
    unsigned char rgb=123;
    std::weak_ptr<DepthSurface> last;

    void bindThread() const override {}
    std::shared_ptr<DepthSurface> prepare(const Batch& batch) override {
        if (batch.index==3) throw std::runtime_error("decode failed");
        if (!last.expired()) throw std::runtime_error("Retained previous scene");
        auto view=std::make_shared<DepthSurface>();
        view->depth=&depth;
        view->rgb=&rgb;
        last=view;
        return view;
    }
    void predict(const Batch& batch,DepthSurface&,LiveCamera* cameras) override {
        if (batch.index==4) throw std::runtime_error("inference failed");
        cameras[front].fx=240.f;
    }
};

void waitReady(Replay& source) {
    require(WaitForSingleObject(source.depthEvent(),5000)==WAIT_OBJECT_0,"No depth notification");
}

void expectFailure(Replay& source,const char* name,const char* error) {
    source.start(name);
    waitReady(source);
    LiveInput frame{};
    try { source.poll(frame); }
    catch (const std::runtime_error& e) {
        require(std::string(e.what())==error,"Wrong worker error");
        return;
    }
    throw std::runtime_error("Worker error not reported");
}
}

int main() try {
    // The second capture is far in the future. Restart and shutdown must
    // interrupt the clock wait, including when the consumer paused first.
    Batch first{}, later{}, broken{}, invalid{};
    first.index=1;
    later.index=2;
    later.cameras[front].stamp=60000000;
    broken.index=3;
    invalid.index=4;
    Catalog catalog{{"a",{first,later}},{"bad-image",{broken}},{"bad-depth",{invalid}}};
    FakeProcessor model;
    auto source=makeNativeReplay(Settings{},std::move(catalog),model);
    LiveInput frame{};
    auto restart=[&] {
        source->start("a");
        waitReady(*source);
        require(source->poll(frame)==PollResult::Frame && frame.index==1,"First observation");
        require(frame.depth==&model.depth && frame.rgb==&model.rgb &&
                frame.cameras[front].fx==240.f,"Wrong buffer or calibration");
        require(!frame.previousIndex && !frame.historyCount,"History crossed restart");
        require(WaitForSingleObject(source->depthEvent(),0)==WAIT_TIMEOUT,"Stale depth event");
        require(source->poll(frame)==PollResult::Idle && !model.last.expired(),"Released active view");
        source->pause(true);
    };
    restart();
    restart();
    expectFailure(*source,"bad-image","decode failed");
    expectFailure(*source,"bad-depth","inference failed");
    restart();
    source.reset();
    require(model.last.expired(),"Surface outlived session");
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
