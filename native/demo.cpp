#include <windows.h>
#include "app.h"
#include "demo.h"
#include <algorithm>
#include <charconv>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace ndv {
Settings parse(int argc, wchar_t** argv) {
    Settings s;
    std::vector<wchar_t> exe(32768);
    const auto length=GetModuleFileNameW(nullptr,exe.data(),static_cast<DWORD>(exe.size()));
    if (!length || length>=exe.size()) throw std::runtime_error("Cannot locate demo executable");
    s.directory=std::filesystem::path(exe.data()).parent_path().u8string();
    for (int i=1; i<argc; ++i) {
        const auto arg = std::filesystem::path(argv[i]).u8string();
        auto value = [&] {
            if (++i == argc) throw std::invalid_argument("Missing argument for " + arg);
            if (!argv[i][0]) throw std::invalid_argument("Empty argument for " + arg);
            return std::filesystem::path(argv[i]).u8string();
        };
        if (arg=="--root") s.root=value();
#ifdef NDV_NATIVE_REPLAY
        else if (arg=="--engine") s.engine=value();
        else if (arg=="--config") s.config=value();
        else if (arg=="--check") s.check=true;
#endif
        else if (arg=="--depth") {
            s.depth=value();
#ifdef NDV_NATIVE_REPLAY
            if (s.depth!="tensorrt")
                throw std::invalid_argument("This build uses TensorRT. Use the interop build for PyTorch or TorchScript.");
#else
            if (s.depth!="pytorch" && s.depth!="torchscript")
                throw std::invalid_argument("Use the TRT build for --depth tensorrt. This build supports pytorch or torchscript.");
#endif
        }
        else if (arg=="--scene") s.scenes.push_back(value());
        else if (arg=="--list") s.list=true;
        else if (arg=="--loop") s.loop=true;
        else if (arg=="--rotate") s.rotate=true;
        else if (arg=="--no-temporal") s.temporal=false;
        else if (arg=="--no-transition") s.transition=false;
        else if (arg=="--no-ground-fill") s.groundFill=false;
        else if (arg=="--no-edge-fill") s.edgeFill=false;
        else if (arg=="--no-motion-shape") s.motionShape=false;
        else if (arg=="--no-stabilization") s.stabilizeBackground=false;
        else if (arg=="--no-far-refine") s.refineDistance=false;
        else if (arg=="--frames" || arg=="--ground-history") {
            const auto text=value();
            unsigned n{};
            auto end=text.data()+text.size();
            auto result=std::from_chars(text.data(),end,n);
            if (result.ec!=std::errc{} || result.ptr!=end ||
                (arg=="--frames" ? !n : n==1 || n>maxRoadHistory))
                throw std::invalid_argument("Invalid value for " + arg);
            if (arg=="--frames") s.frames=n;
            else s.history=n;
        } else throw std::invalid_argument("Unknown option " + arg);
    }
#ifdef NDV_NATIVE_REPLAY
    if (s.list && s.check) throw std::invalid_argument("Choose either --list or --check");
#endif
    return s;
}

bool selectScenes(Settings& s, const std::vector<std::string>& available) {
    if (available.empty()) throw std::runtime_error("Empty nuScenes catalog");
    for (auto& scene : s.scenes)
        if (std::find(available.begin(),available.end(),scene)==available.end())
            throw std::invalid_argument("Unknown scene " + scene + ". Check --list");
    if (s.scenes.empty()) s.scenes=available;
    if (s.list) {
        for (auto& name : s.scenes) std::cout << name << '\n';
        return false;
    }
    std::cout << "Loading DA3-Small (" << s.depth << ")..." << std::endl;
    return true;
}

class Demo final : public LiveSource {
    const Settings& settings;
    Replay& replay;
    size_t position=0;
    unsigned updates=0, last=0;
    bool restart=true, paused=false, pauseChanged=false;

    PollResult start() {
        std::cout << "Opening " << settings.scenes[position] << std::endl;
        replay.start(settings.scenes[position]);
        updates=last=0;
        restart=paused=pauseChanged=false;
        return PollResult::Reset;
    }
public:
    Demo(const Settings& s, Replay& input) : settings(s), replay(input) {
        device=input.device;
        rotate=s.rotate;
        transition=s.transition && s.temporal;
        groundFill=s.groundFill && s.history!=0;
        edgeFill=s.edgeFill;
        motionShape=s.motionShape;
        stabilizeBackground=s.stabilizeBackground;
        refineDistance=s.refineDistance;
    }
    bool isPaused() const override { return paused; }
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
        if (!settings.frames || updates<settings.frames) {
            const auto result=replay.poll(frame);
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

void play(const Settings& settings, Replay& replay) {
    Demo demo(settings,replay);
    Options options;
    options.live=&demo;
    initialize(std::nullopt,Mode::Orbit,options);
}
} // namespace ndv

int wmain(int argc, wchar_t** argv) {
    try {
        if (argc==2 && std::wstring(argv[1])==L"--help") {
            std::cout << "ndv_demo [--root PATH] [--list] [--scene NAME ...] [--loop] [--rotate]\n"
#ifdef NDV_NATIVE_REPLAY
                         "         [--config FILE] [--engine FILE] [--check]\n"
                         "         [--depth tensorrt] [--frames N per scene]\n"
#else
                         "         [--depth pytorch|torchscript] [--frames N per scene]\n"
#endif
                         "         [--ground-history 0|2..12] [--no-ground-fill] [--no-edge-fill]\n"
                         "         [--no-motion-shape] [--no-stabilization] [--no-far-refine]\n"
                         "         [--no-temporal] [--no-transition]\n";
            return 0;
        }
        auto settings=ndv::parse(argc,argv);
        ndv::runDemo(settings);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
