#include "demo.h"
#include <initializer_list>
#include <iostream>
#include <stdexcept>

using namespace ndv;

namespace {
void require(bool condition,const char* message) {
    if (!condition) throw std::runtime_error(message);
}

Settings parse(std::initializer_list<const wchar_t*> args) {
    return parseOptions(static_cast<int>(args.size()),args.begin());
}

void reject(std::initializer_list<const wchar_t*> args) {
    try { parse(args); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Accepted invalid command line");
}

struct Input final : Replay {
    std::string scene;
    unsigned starts=0, polls=0;
    bool paused=false;
    mutable int event=0;
    void start(const std::string& name) override {
        ++starts;
        scene=name;
        paused=false;
        polls=0;
    }
    void pause(bool value) override { paused=value; }
    void* depthEvent() const override { return &event; }
    PollResult poll(LiveInput& frame) override {
        require(!paused,"Polled a paused input");
        frame.index=++polls;
        depthReadyAt=std::chrono::steady_clock::now();
        return polls<=3 ? PollResult::Frame : PollResult::End;
    }
};

void checkControls() {
    auto settings=parse({L"demo",L"--scene",L"b",L"--scene",L"a",L"--frames",L"2",
                         L"--no-temporal",L"--no-lod",L"--ground-history",L"0"});
    require(selectScenes(settings,{"a","b"}),"Scene selection failed");
    Input input;
    auto source=makePlaylist(settings,input);
    LiveInput frame{};
    auto poll=[&] { return source->poll(frame); };
    require(!source->transition && !source->groundFill && !source->options.lod,"Lost CLI options");
    require(!source->depthEvent() && poll()==PollResult::Reset && input.scene=="b","First scene");
    require(source->depthEvent()==&input.event && poll()==PollResult::Frame,"First input");
    source->presented(1,10,0,0,1);
    source->presented(1,10,0,0,1);
    source->command(PlaybackKey::Pause);
    require(!source->depthEvent() && poll()==PollResult::Idle && input.paused,"Pause");
    source->command(PlaybackKey::Pause);
    require(!source->depthEvent() && poll()==PollResult::Frame && frame.index==2,"Resume");
    source->presented(2,10,1,0,1);
    require(!source->depthEvent() && poll()==PollResult::Reset && input.scene=="a","Frame limit");
    require(source->depthReadyAt==std::chrono::steady_clock::time_point{},"Stale depth timestamp");
    source->command(PlaybackKey::Pause);
    require(poll()==PollResult::Idle,"Pause before first input");
    source->command(PlaybackKey::Restart);
    require(poll()==PollResult::Reset && !source->isPaused() && input.starts==3,"Restart");
    source->command(PlaybackKey::Next);
    require(poll()==PollResult::Reset && input.scene=="b","Next wrap");
    source->command(PlaybackKey::Previous);
    require(poll()==PollResult::Reset && input.scene=="a","Previous wrap");
    require(poll()==PollResult::Frame,"Missing input after scene change");
    try { source->presented(1,10,1,0,1); }
    catch (const std::runtime_error&) { return; }
    throw std::runtime_error("Accepted fusion across scene boundary");
}

void checkEnd(bool loop) {
    Settings settings;
    settings.scenes={"only"};
    settings.loop=loop;
    settings.prefetch=false;
    Input input;
    auto source=makePlaylist(settings,input);
    LiveInput frame{};
    require(source->poll(frame)==PollResult::Reset && !source->depthEvent(),"Prefetch disabled");
    for (unsigned i=1;i<=3;++i) {
        require(source->poll(frame)==PollResult::Frame && frame.index==i,"Missing observation");
        source->presented(i,10,0,0,1);
    }
    require(source->poll(frame)==(loop ? PollResult::Reset : PollResult::End),"End of playlist");
    require(input.starts==(loop ? 2u : 1u),"Unexpected replay count");
}
}

int main() try {
    reject({L"demo",L"--frames",L"0"});
    reject({L"demo",L"--frames",L"2x"});
    reject({L"demo",L"--ground-history",L"1"});
    reject({L"demo",L"--ground-history",L"13"});
    reject({L"demo",L"--scene"});
#ifdef NDV_NATIVE_REPLAY
    reject({L"demo",L"--depth",L"pytorch"});
    require(!parse({L"demo",L"--no-prefetch"}).prefetch,"Ignored native option");
#else
    reject({L"demo",L"--depth",L"tensorrt"});
    reject({L"demo",L"--no-prefetch"});
#endif
    checkControls();
    checkEnd(false);
    checkEnd(true);
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
