#pragma once
#include "live_cuda_common.cuh"

namespace ndv {
struct TemporalLink {
    int prior; // -1 unavailable, -2 strong change or occlusion
    float offset, weight; // after fusion, offset holds the remaining display correction
};

namespace motion {
using grid::width;
using grid::height;
using grid::pixels;
constexpr int pitch=8, cols=width/pitch, rows=height/pitch;
constexpr int tiles=cols*rows, count=6*tiles;

struct Track {
    float vx, vy, depth; // residual image velocity (pixels/s), optical depth (m)
    unsigned age;        // number of consecutive supported displacements
    bool isolated;       // allow only one exposure without spatial support
};
struct Shift {
    float3 delta;
    int other;
};
} // namespace motion

namespace road {
// A coarse colour field, separate from all measured observations. Negative
// weight marks a blocked ray. Zero marks a gap outside the usable views.
struct Cell { float r,g,b,w,grain; };
constexpr int stride=8, fieldSide=48, cells=fieldSide*fieldSide;
} // namespace road

namespace overlap {
constexpr int bins=161, edges=12;

struct Balance {
    unsigned histogram[edges][4][bins];
    float shift[edges][4];
};
} // namespace overlap

// Device-only layout. Advance every camera history together, even on restart.
struct CameraFrame {
    Gaussian scene[LiveCuda::cameraCount];
    unsigned char streak[LiveCuda::cameraCount];
    unsigned char luma[LiveCuda::cameraCount];
    unsigned char mask[LiveCuda::cameraCount];
    motion::Track tracks[motion::count];
};

struct SceneBuffers {
    CameraFrame frames[2];
    Gaussian ground[LiveCuda::roadSide*LiveCuda::roadSide];
    TemporalLink links[LiveCuda::cameraCount];
    motion::Shift shifts[motion::count];
    unsigned short owners[LiveCuda::cameraCount];
    unsigned background[LiveCuda::backgroundSlots];
    unsigned char coarse[LiveCuda::cameraCount/4];
    road::Cell floorCells[4][road::cells];
    overlap::Balance edgeBalance;
    SceneStats counters;
};
static_assert(std::is_trivial_v<SceneBuffers> && std::is_standard_layout_v<SceneBuffers>);

namespace cuda_detail {
// Generation, visibility, sorting and gather reuse one block on the same stream.
size_t generationBytes() noexcept;
size_t orderBytes(unsigned* visible, cudaStream_t stream, size_t& scratchBytes);
}
} // namespace ndv
