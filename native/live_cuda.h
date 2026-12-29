#pragma once
#include "gaussian.h"
#include "live_input.h"
#include "live_transition.h"
#include <cuda_runtime_api.h>

namespace ndv {
struct LiveView {
    float eye[4], right[4], down[4], forward[4], projection[4];
    float padding=.351f; // Use the shader's full margin without a viewport.
};
namespace grid {
constexpr int width=336, height=196, pixels=width*height;
}
struct SceneBuffers;
namespace road {
// Planar transform from the current axle frame to the first continuous one.
struct Anchor { float c=1,s=0,x=0,y=0; };
}
struct CameraRig { LiveCamera cameras[6]; };
struct SceneStats {
    unsigned visible, fused, adjusted;
    float scaleChange;
    unsigned candidates, tracked, longest, excluded;
    unsigned recovered, shaped, repaired, joined, retimed, strips;
};

class LiveCuda {
public:
    static constexpr unsigned cameraCount = 6*grid::pixels;
    static constexpr unsigned roadSide = 336;
    static constexpr unsigned sceneCapacity = cameraCount+roadSide*roadSide;
    // One optional background reference per 4x4 source tile, padded to a warp.
    static constexpr unsigned backgroundSlots = (cameraCount/16+31)/32*32;
    static constexpr unsigned capacity = sceneCapacity+backgroundSlots;
    explicit LiveCuda(bool profile=false);
    ~LiveCuda();
    LiveCuda(const LiveCuda&) = delete;
    LiveCuda& operator=(const LiveCuda&) = delete;

    cudaStream_t stream{};
    cudaEvent_t start{}, generated{}, ordering{}, ordered{}, waiting{}, acquired{};
    void generate(const LiveInput& input, bool groundFill=false, bool edgeFill=true, bool motionShape=true);
    // Complete the ordered prefix before returning to the display thread.
    // A negative elapsed time requests the exact latest observation.
    unsigned order(const LiveView& view, Gaussian* out, bool showMotion=false, float elapsed=-1.f);
    // Only the count and statistics are ready on return. Submit the external
    // semaphore signal on this stream before Vulkan uses the ordered prefix.
    unsigned orderForVulkan(const LiveView& view, Gaussian* out, bool showMotion, float elapsed);
    bool inTransition() const { return interpolating; }
    SceneOptions options;
    const SceneStats& statistics() const { return stats; }
    unsigned fused() const { return stats.fused; }
    unsigned adjusted() const { return stats.adjusted; }
    float scale() const { return 1.f+stats.scaleChange; }
private:
    SceneBuffers* buffers{};
    unsigned slot=0;
    LiveTransition transition{};
    bool interpolating=false;
    bool useHandoff=false;
    CameraRig rig{};
    unsigned lastIndex{};
    SceneStats stats{};
    SceneStats* readback{};
    cudaEvent_t countReady{};
    unsigned active = cameraCount;
    bool useLod=false;
    bool useBackground=false;
    road::Anchor floorAnchor{};
    bool floorReady=false;
    unsigned floorSlot=0;
    void* workspace{};
    size_t sortScratchBytes{};
    void alignCameras(LiveInput& refined, const CameraRig& current, bool continuous);
    void generateGround(const LiveInput& input, bool groundFill, float gap);
    void classifyLod(bool continuous);
    void reset() noexcept;
};
} // namespace ndv
