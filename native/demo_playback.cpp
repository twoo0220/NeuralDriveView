#include "demo.h"
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace ndv {
namespace {
// Commands are applied on poll so a scene cannot change while the
// renderer still holds the input from the previous submission.
class Playlist final : public LiveSource {
    const Settings& settings;
    Replay& replay;
    size_t position=0;
    unsigned updates=0, last=0;
    bool restart=true, paused=false, pauseChanged=false;

    bool atLimit() const { return settings.frames && updates>=settings.frames; }

    PollResult start() {
        std::cout << "Opening " << settings.scenes[position] << std::endl;
        replay.start(settings.scenes[position]);
        updates=last=0;
        depthReadyAt={};
        restart=paused=pauseChanged=false;
        return PollResult::Reset;
    }
public:
    Playlist(const Settings& s, Replay& input) : settings(s), replay(input) {
        if (settings.scenes.empty()) throw std::invalid_argument("Empty playlist");
        device=input.device;
        rotate=s.rotate;
        transition=s.transition && s.temporal;
        groundFill=s.groundFill && s.history!=0;
        edgeFill=s.edgeFill;
        motionShape=s.motionShape;
        options=s.options;
    }
    bool isPaused() const override { return paused; }
    void* depthEvent() const override {
        if (!settings.prefetch || restart || paused || pauseChanged || atLimit()) return nullptr;
        return replay.depthEvent();
    }
    void command(PlaybackKey key) override {
        if (key==PlaybackKey::Pause) {
            if (!restart) {
                paused=!paused;
                pauseChanged=true;
            }
            return;
        }
        auto count=settings.scenes.size();
        if (key==PlaybackKey::Next) position=(position+1)%count;
        if (key==PlaybackKey::Previous) position=(position+count-1)%count;
        restart=true;
    }
    PollResult poll(LiveInput& frame) override {
        if (restart) return start();
        if (pauseChanged) {
            replay.pause(paused);
            pauseChanged=false;
        }
        if (paused) return PollResult::Idle;
        if (!atLimit()) {
            const auto result=replay.poll(frame);
            if (result==PollResult::Frame) depthReadyAt=replay.depthReadyAt;
            if (result!=PollResult::End) return result;
        }
        if (!updates) throw std::runtime_error("No depth for " + settings.scenes[position]);
        if (position+1==settings.scenes.size() && !settings.loop) return PollResult::End;
        position=(position+1)%settings.scenes.size();
        return start();
    }
    void presented(unsigned index, unsigned visible, unsigned fused, unsigned adjusted, float) override {
        if (index==last) return;
        if (!updates) {
            if (fused || adjusted) throw std::runtime_error("Temporal state crossed a scene boundary");
            std::cout << "Showing " << settings.scenes[position] << "  visible=" << visible << std::endl;
        }
        ++updates;
        last=index;
    }
    std::wstring title() const override {
        const auto& scene=settings.scenes[position];
        std::wostringstream out;
        out << L"NeuralDriveView  |  " << position+1 << L"/" << settings.scenes.size()
            << L"  " << std::wstring(scene.begin(),scene.end())
            << (paused ? L"  Paused" : last ? L"  Playing" : L"  Loading")
            << L"  |  Left / Right scene   Home restart   Space pause   M motion   R reset   Esc exit";
        return out.str();
    }
};
} // namespace

std::unique_ptr<LiveSource> makePlaylist(const Settings& settings, Replay& replay) {
    return std::make_unique<Playlist>(settings,replay);
}
} // namespace ndv
