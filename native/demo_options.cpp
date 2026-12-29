#include "demo.h"
#include <algorithm>
#include <charconv>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace ndv {
Settings parseOptions(int argc, const wchar_t* const* argv) {
    Settings s;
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
        else if (arg=="--no-stabilization") s.options.stabilizeBackground=false;
        else if (arg=="--no-far-refine") s.options.refineDistance=false;
        else if (arg=="--no-surface-repair") s.options.repairSurface=false;
        else if (arg=="--no-seam-join") s.options.joinSeams=false;
        else if (arg=="--no-motion-handoff") s.options.motionHandoff=false;
        else if (arg=="--no-lod") s.options.lod=false;
#ifdef NDV_NATIVE_REPLAY
        else if (arg=="--no-prefetch") s.prefetch=false;
#endif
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

void printHelp(std::ostream& out) {
    out << "ndv_demo [--root PATH] [--list] [--scene NAME ...] [--loop] [--rotate]\n"
#ifdef NDV_NATIVE_REPLAY
                 "         [--config FILE] [--engine FILE] [--check] [--no-prefetch]\n"
                 "         [--depth tensorrt] [--frames N per scene]\n"
#else
                 "         [--depth pytorch|torchscript] [--frames N per scene]\n"
#endif
                 "         [--ground-history 0|2..12] [--no-ground-fill] [--no-edge-fill]\n"
                 "         [--no-motion-shape] [--no-stabilization] [--no-far-refine]\n"
                 "         [--no-surface-repair] [--no-seam-join] [--no-motion-handoff] [--no-lod]\n"
                 "         [--no-temporal] [--no-transition]\n";
}
} // namespace ndv
