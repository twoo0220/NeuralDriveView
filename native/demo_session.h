#pragma once
#include "demo.h"
#include "nuscenes.h"

namespace ndv::recording {
// Shared ownership keeps the producer from reusing a surface still queued,
// displayed, or referenced by a previous road observation.
struct DepthSurface {
    float* depth{};
    unsigned char* rgb{};
};

struct BatchProcessor {
    explicit BatchProcessor(int ordinal) : device(ordinal) {}
    const int device;
    virtual ~BatchProcessor() = default;
    virtual void bindThread() const = 0;
    // Producer and inference worker may call these concurrently on distinct surfaces.
    virtual std::shared_ptr<DepthSurface> prepare(const Batch& batch) = 0;
    virtual void predict(const Batch& batch,DepthSurface& surface,LiveCamera* cameras) = 0;
};

// The replay owns its catalog. The processor outlives the replay.
std::unique_ptr<Replay> makeNativeReplay(const Settings& settings,Catalog catalog,
                                         BatchProcessor& processor);
} // namespace ndv::recording
