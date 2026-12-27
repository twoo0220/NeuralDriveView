#pragma once
#include <optional>
#include <cstdint>
namespace ndv { struct LiveSource; }

enum class Mode { Init, Offscreen, Orbit, OrbitTest, Benchmark, InteropTest };

struct Options {
    const char* cloud = nullptr;
    bool gaussian = false;
    const char* gaussianPath = nullptr;
    const char* preview = nullptr;
    const char* drive = nullptr;
    const char* rgba = nullptr;
    bool vehicle = false;
    ndv::LiveSource* live = nullptr;
};

void initialize(std::optional<uint32_t> requested, Mode mode, const Options& opts);
