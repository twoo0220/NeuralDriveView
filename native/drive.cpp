#include "drive.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace ndv {
Drive::Drive(const char* path, PhysicalDevice gpu, Device device, Queue queue, uint32_t family) {
    std::ifstream in(path);
    std::string magic;
    unsigned version, count;
    if (!(in >> magic >> version >> firstNumber >> count) || magic != "NDVDRIVE" || (version != 1 && version != 2) ||
        !firstNumber || firstNumber > 100000 || count < 2 || count > 24)
        throw std::runtime_error("Expected NDVDRIVE v1 or v2 with 2 to 24 keyframes");
    transitions = version == 2;
    const auto folder = std::filesystem::path(path).parent_path();
    size_t total = 0;
    for (unsigned i=0; i<count; ++i) {
        Frame frame{};
        if (!(in >> frame.time >> frame.x >> frame.y >> frame.yaw) ||
            !std::isfinite(frame.time) || !std::isfinite(frame.x) || !std::isfinite(frame.y) ||
            !std::isfinite(frame.yaw) || (i == 0 ? frame.time != 0 :
            (frame.time <= frames.back().time || frame.time-frames.back().time > 2.)))
            throw std::runtime_error("Invalid drive pose or timestamp");
        const auto file = folder/(std::to_string(firstNumber+i)+".ndvg");
        const auto scene = loadGaussians(file.string().c_str());
        total += scene.records.size()*sizeof(Gaussian);
        if (total > (1u<<30)) throw std::runtime_error("Drive exceeds 1 GiB of Gaussian records");
        std::vector<uint8_t> mask;
        if (transitions) {
            const auto pathMask = folder/(std::to_string(firstNumber+i)+".motion");
            std::ifstream motion(pathMask, std::ios::binary);
            mask.resize((scene.records.size()-scene.groundCount+7)/8);
            if (!motion.read(reinterpret_cast<char*>(mask.data()),mask.size()) || motion.peek()!=EOF)
                throw std::runtime_error("Missing or invalid motion mask: "+pathMask.string());
        }
        frame.renderer = std::make_unique<GaussianRenderer>(gpu,device,queue,family,scene.records,scene.groundCount,
                                                            std::move(mask));
        frames.push_back(std::move(frame));
    }
    std::cout << "Drive: " << count << " keyframes, " << duration() << " s, "
              << total/(1024*1024) << " MiB of Gaussian records\n";
}

Drive::View Drive::sample(double time, const Camera& egoCamera) const {
    time = std::clamp(time,0.,duration());
    size_t i = 0;
    while (i+2 < frames.size() && frames[i+1].time < time) ++i;
    const auto& a = frames[i];
    const auto& b = frames[i+1];
    const double t = (time-a.time)/(b.time-a.time);
    // Nearest recorded scene limits extrapolation. Interpolate the actual
    // midpoint trajectory and unwrapped heading independently of the orbit.
    auto layer = [&](size_t index) -> Layer {
        const auto& ref = frames[index];
        const double dx = a.x+t*(b.x-a.x)-ref.x, dy = a.y+t*(b.y-a.y)-ref.y;
        const double theta = a.yaw+t*(b.yaw-a.yaw)-ref.yaw;
        const float c = float(std::cos(theta)), s = float(std::sin(theta));
        Camera camera = egoCamera;
        for (auto* axis : {&camera.eye,&camera.right,&camera.down,&camera.forward}) {
            const float x = (*axis)[0], y = (*axis)[1];
            (*axis)[0] = c*x-s*y;
            (*axis)[1] = s*x+c*y;
        }
        const Vec vehicle{float(std::cos(ref.yaw)*dx+std::sin(ref.yaw)*dy),
                          float(-std::sin(ref.yaw)*dx+std::cos(ref.yaw)*dy),c,s};
        camera.eye[0] += vehicle[0];
        camera.eye[1] += vehicle[1];
        return {ref.renderer.get(), camera, firstNumber+static_cast<unsigned>(index), vehicle};
    };
    View view{layer(t < .5 ? i : i+1)};
    if (transitions) {
        // Keep the nearest scene primary. Fade only in the middle 60% of
        // the interval and never borrow across the end of a loop.
        const double u = (std::min(t,1.-t)-.2)/.6;
        if (u > 0.) {
            view.other = layer(t < .5 ? i+1 : i);
            view.weight = float(u*u*(3.-2.*u));
        }
    }
    return view;
}
} // namespace ndv
