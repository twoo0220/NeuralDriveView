#pragma once
#include "live_input.h"
#include <array>
#include <filesystem>
#include <map>
#include <vector>

namespace ndv::recording {
namespace fs = std::filesystem;
using Stamp = int64_t;
constexpr int front = 1;
constexpr int width = 336, height = 196;
constexpr size_t imageBytes = width * height * 3;
using Image = std::array<unsigned char,imageBytes>;
void readImage(const fs::path& path, Image& rgb);

// Double precision until global positions have cancelled. Row-major [R | t].
struct Transform {
    double m[12]{1,0,0,0, 0,1,0,0, 0,0,1,0};
    Transform inverse() const;
    Transform operator*(const Transform& other) const;
};
struct Capture {
    Stamp stamp;
    fs::path path;
    Transform worldFromCamera;
    std::array<float,9> k;
};
struct Batch {
    unsigned index;
    Stamp origin, earliest;
    Transform worldFromEgo;
    std::array<Capture,6> cameras;
    Stamp stamp() const { return cameras[front].stamp; }
    void calibration(float* ext, float* intrinsics, LiveCamera* live) const;
    void toPrevious(const Batch& previous, LiveInput& frame) const;
    void projectRoad(const Batch& current, RoadFrame& road) const;
};
using Recording = std::vector<Batch>;
using Catalog = std::map<std::string,Recording>;
std::vector<std::string> names(const fs::path& root);
Catalog load(const fs::path& root, const std::vector<std::string>& scenes);
} // namespace ndv::recording
