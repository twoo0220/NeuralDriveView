#pragma once
#include "gaussian.h"
#include "live_input.h"
#include "live_transition.h"
#include <cuda_runtime_api.h>

namespace ndv {
struct LiveView { float eye[4], right[4], down[4], forward[4], projection[4]; };
struct TemporalLink;
namespace motion { struct Flow; struct Track; }
namespace road {
struct Cell;
// Planar transform from the current axle frame to the first continuous one.
struct Anchor { float c=1,s=0,x=0,y=0; };
}
namespace overlap { struct Match; struct Balance; }
struct CameraRig { LiveCamera cameras[6]; };
struct SceneStats {
    unsigned visible, fused, adjusted;
    float scaleChange;
    unsigned candidates, tracked, longest, excluded;
};

class LiveCuda {
public:
    static constexpr unsigned cameraCount = 6*336*196;
    static constexpr unsigned roadSide = 336;
    static constexpr unsigned capacity = cameraCount+roadSide*roadSide;
    explicit LiveCuda(bool profile=false);
    ~LiveCuda();
    LiveCuda(const LiveCuda&) = delete;
    LiveCuda& operator=(const LiveCuda&) = delete;

    cudaStream_t stream{};
    cudaEvent_t start{}, generated{}, ordering{}, ordered{}, waiting{}, acquired{};
    void generate(const LiveInput& input, bool groundFill=false);
    // Complete the ordered prefix before returning to the display thread.
    // A negative elapsed time requests the exact latest observation.
    unsigned order(const LiveView& view, Gaussian* out, bool showMotion=false, float elapsed=-1.f);
    bool inTransition() const { return interpolating; }
    const SceneStats& statistics() const { return stats; }
    unsigned fused() const { return stats.fused; }
    unsigned adjusted() const { return stats.adjusted; }
    float scale() const { return 1.f+stats.scaleChange; }
private:
    Gaussian* scene{};
    Gaussian* previous{};
    Gaussian* display{};
    LiveTransition transition{};
    bool interpolating=false;
    TemporalLink* links{};
    unsigned char *streak{}, *priorStreak{};
    unsigned char *luma{}, *priorLuma{}, *mask{}, *priorMask{};
    motion::Flow* flows{};
    motion::Track *tracks{}, *priorTracks{};
    CameraRig rig{};
    unsigned lastIndex{};
    SceneStats stats{}, *counters{};
    unsigned active = cameraCount;
    float* scaleVotes{};
    float* roadScales{};
    road::Cell* floorCells{};
    road::Anchor floorAnchor{};
    bool floorReady=false;
    unsigned floorSlot=0;
    float *surfaceDepth{}, *bands{}, *cameraScales{};
    overlap::Match* overlapMatches{};
    overlap::Balance* edgeBalance{};
    unsigned char* alignedRgb{};
    unsigned *keys{}, *sortedKeys{}, *ids{}, *sortedIds{};
    void* scratch{};
    size_t bytes{};
    void reset() noexcept;
};
} // namespace ndv
