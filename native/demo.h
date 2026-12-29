#pragma once
#include "live_input.h"
#include <iosfwd>
#include <memory>
#include <vector>

namespace ndv {
struct Settings {
#ifdef NDV_NATIVE_REPLAY
    std::string depth = "tensorrt";
    std::string root, engine, config, runtime;
    bool check = false;
#else
    std::string root = "data/nuscenes";
    std::string depth = "pytorch";
#endif
    std::string directory;
    std::vector<std::string> scenes;
    bool list = false, loop = false, rotate = false, temporal = true, transition = true;
    bool groundFill = true, edgeFill = true, motionShape = true;
    SceneOptions options;
    bool prefetch = true;
    unsigned history = maxRoadHistory, frames = 0;
};
#ifdef NDV_NATIVE_REPLAY
void resolvePaths(Settings& settings);
void checkFiles(const Settings& settings);
#endif

struct Replay {
    virtual ~Replay() = default;
    virtual void start(const std::string& scene) = 0;
    virtual void pause(bool paused) = 0;
    virtual PollResult poll(LiveInput&) = 0;
    virtual void* depthEvent() const { return nullptr; }
    std::chrono::steady_clock::time_point depthReadyAt{};
    int device = 0;
};
Settings parseOptions(int argc, const wchar_t* const* argv);
void printHelp(std::ostream& out);
// The caller owns the selected settings and the replay for the entire playlist.
std::unique_ptr<LiveSource> makePlaylist(const Settings& settings, Replay& replay);
bool selectScenes(Settings& settings, const std::vector<std::string>& names);
void play(const Settings& settings, Replay& replay);
void runDemo(Settings& settings);
} // namespace ndv
