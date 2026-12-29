#pragma once
#include <chrono>
#include <cstdint>
#include <string>

namespace ndv {
// Row-major camera-to-reference-ego transforms, GRID order. Intrinsics
// correspond to the 336 x 196 images, not the native camera resolution.
struct LiveCamera {
    float pose[12], fx, fy, cx, cy, seconds;
};
constexpr unsigned maxRoadHistory = 12;
struct RoadCamera {
    float h[9]; // (current rear-axle X,Y,1) -> previous camera (u*z,v*z,z)
    float seconds;
};
struct RoadFrame {
    const float* depth;
    const unsigned char* rgb;
    RoadCamera cameras[6];
};
struct LiveInput {
    const float* depth;
    const unsigned char* rgb;
    LiveCamera cameras[6];
    uint32_t index;
    uint32_t historyCount;
    RoadFrame history[maxRoadHistory]; // newest first, separated vehicle positions
    uint32_t previousIndex; // zero breaks the temporal chain
    float toPrevious[12]; // current axle midpoint -> previous axle midpoint
};
static_assert(sizeof(LiveCamera)==68 && sizeof(RoadFrame)==256 && sizeof(LiveInput)==3560);

// No borrowed data is accessed after the next poll or after run returns.
struct LiveCallbacks {
    int (*poll)(LiveInput*); // 1 updated, 0 idle, -1 EOF, -2 error
    int (*present)(uint32_t index, uint32_t visible, uint32_t fused, uint32_t adjusted, float scale);
    int device;
    int rotate;
    uint32_t captureIndex;
    int (*capture)(const void*,uint32_t,uint32_t,int);
};

// Shared defaults for the demo and the callback-based live renderer.
struct SceneOptions {
    bool stabilizeBackground = true;
    bool refineDistance = true;
    bool repairSurface = true;
    bool joinSeams = true;
    bool motionHandoff = true;
    bool lod = true;
};

enum class PlaybackKey { Previous, Next, Restart, Pause };
enum class PollResult { End = -1, Idle, Frame, Reset };

// The window and GPU allocations span scenes. Reset invalidates all prior
// observations, including when replaying the same recording from the start.
struct LiveSource {
    virtual ~LiveSource() = default;
    virtual PollResult poll(LiveInput& input) = 0;
    // Optional borrowed Win32 event, valid until the next poll. Callbacks
    // and non-native replay keep polling once per display frame.
    virtual void* depthEvent() const { return nullptr; }
    std::chrono::steady_clock::time_point depthReadyAt{};
    virtual void presented(unsigned, unsigned, unsigned, unsigned, float) {}
    virtual void command(PlaybackKey) {}
    virtual bool isPaused() const { return false; }
    virtual std::wstring title() const { return {}; }
    int device = 0;
    bool rotate = false;
    bool transition = true;
    bool groundFill = false;
    bool edgeFill = true;
    bool motionShape = true;
    SceneOptions options;
    unsigned captureIndex = 0;
    decltype(LiveCallbacks::capture) capture = nullptr;
};
} // namespace ndv
