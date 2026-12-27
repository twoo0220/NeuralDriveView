#include "upload.h"
#include "cloud.h"
#include "vehicle.h"
#include "raster.h"

#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace ndv {
namespace {
constexpr uint32_t cloudVertex[] =
#include "cloud.vert.inc"
;
constexpr uint32_t cloudFragment[] =
#include "cloud.frag.inc"
;
struct Point { float xyz[3]; uint8_t rgba[4]; };
static_assert(sizeof(Point) == 16);

// Only accept the exact binary XYZ + RGB layout written by examples.dense_view.
std::vector<Point> load(const char* path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error(std::string("Cannot open cloud: ") + path);
    auto line = [&] {
        char text[128];
        if (!file.getline(text, sizeof(text))) throw std::runtime_error("Invalid PLY header");
        return std::string(text);
    };
    if (line() != "ply" || line() != "format binary_little_endian 1.0")
        throw std::runtime_error("Expected binary little-endian PLY");
    const auto element = line();
    const std::string prefix = "element vertex ";
    if (element.compare(0, prefix.size(), prefix)) throw std::runtime_error("Expected PLY vertex count");
    uint32_t n = 0;
    const auto end = element.data() + element.size();
    const auto result = std::from_chars(element.data()+prefix.size(), end, n);
    if (result.ec != std::errc{} || result.ptr != end || !n || n > 10000000)
        throw std::runtime_error("Invalid PLY vertex count");
    for (const auto* property : {"float x","float y","float z","uchar red","uchar green","uchar blue"})
        if (line() != std::string("property ")+property) throw std::runtime_error("Expected PLY XYZ RGB");
    if (line() != "end_header") throw std::runtime_error("Unsupported PLY layout");
    const auto begin = file.tellg();
    file.seekg(0,std::ios::end);
    if (file.tellg()-begin != std::streamoff(n)*15) throw std::runtime_error("PLY payload size mismatch");
    file.seekg(begin);
    std::vector<char> bytes(n*15);
    if (!file.read(bytes.data(), static_cast<std::streamsize>(bytes.size())))
        throw std::runtime_error("PLY read failed");
    std::vector<Point> data(n);
    for (uint32_t i=0; i<n; ++i) {
        auto& p = data[i];
        std::memcpy(&p,bytes.data()+15*i,15);
        for (float v : p.xyz)
            if (!std::isfinite(v)) throw std::runtime_error("Non-finite PLY position");
        p.xyz[0] -= halfWheelbase;
        p.rgba[3] = 255;
    }
    return data;
}
} // namespace

Cloud::Cloud(const char* path, vk::PhysicalDevice gpu, vk::Device device, vk::Queue queue, uint32_t family) {
    using namespace vk;
    const auto data = load(path);
    count = static_cast<uint32_t>(data.size());
    const DeviceSize bytes = count*sizeof(Point);
    upload(gpu,device,queue,family,data.data(),bytes,BufferUsageFlagBits::eVertexBuffer,
           PipelineStageFlagBits::eVertexInput,AccessFlagBits::eVertexAttributeRead,memory,buffer);
    std::cout << "Cloud: " << count << " points, " << bytes << " bytes on GPU\n";
}

vk::UniquePipeline Cloud::pipeline(vk::Device device, vk::RenderPass pass,
                                   vk::PipelineLayout layout, vk::Extent2D size) const {
    using namespace vk;
    const VertexInputBindingDescription binding{0,sizeof(Point),VertexInputRate::eVertex};
    const std::array<VertexInputAttributeDescription,2> attributes{{
        {0,0,Format::eR32G32B32Sfloat,0},{1,0,Format::eR8G8B8A8Unorm,12}}};
    PipelineVertexInputStateCreateInfo input;
    input.setVertexBindingDescriptions(binding).setVertexAttributeDescriptions(attributes);
    return makePipeline(device,pass,layout,size,cloudVertex,cloudFragment,input,PrimitiveTopology::ePointList);
}

void Cloud::draw(vk::CommandBuffer cmd) const {
    const vk::DeviceSize offset = 0;
    cmd.bindVertexBuffers(0,*buffer,offset);
    cmd.draw(count,1,0,0);
}
} // namespace ndv
