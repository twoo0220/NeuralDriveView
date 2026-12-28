#include "gaussian_renderer.h"
#include "upload.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <numeric>

namespace ndv {
namespace {
constexpr uint32_t gaussianVertex[] =
#include "gaussian.vert.inc"
;
constexpr uint32_t orderedVertex[] =
#include "gaussian.ordered.inc"
;
constexpr uint32_t gaussianFragment[] =
#include "gaussian.frag.inc"
;
constexpr uint32_t layerFragment[] =
#include "gaussian.layer.inc"
;

float dot3(const Vec& a, const Vec& b) {
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}
} // namespace

GaussianRenderer::GaussianRenderer(PhysicalDevice gpu, Device dev, Queue queue, uint32_t family,
                                   const std::vector<Gaussian>& data, uint32_t ground, std::vector<uint8_t> mask)
    : device(dev), prefixCount(ground), motion(std::move(mask)) {
    if (prefixCount >= data.size() || data.size()>gpu.getProperties().limits.maxStorageBufferRange/sizeof(Gaussian))
        throw std::invalid_argument("Empty or oversized Gaussian scene");
    if (!motion.empty() && motion.size() != (data.size()-prefixCount+7)/8)
        throw std::invalid_argument("Unexpected Gaussian mask length");
    centers.reserve(data.size());
    order.reserve(data.size()-prefixCount);
    scratch.reserve(data.size()-prefixCount);
    for (const auto& g : data) {
        if (!g.valid()) throw std::invalid_argument("Invalid Gaussian at index "+std::to_string(centers.size()));
        centers.push_back({g.x,g.y,g.z,g.opacity*g.confidence});
    }
    const DeviceSize bytes = data.size()*sizeof(Gaussian);
    upload(gpu,device,queue,family,data.data(),bytes,BufferUsageFlagBits::eStorageBuffer,
           PipelineStageFlagBits::eVertexShader,AccessFlagBits::eShaderRead,sceneMemory,sceneBuffer);
    indices = device.createBufferUnique({{},data.size()*sizeof(uint32_t),BufferUsageFlagBits::eVertexBuffer});
    indexMemory = allocate(gpu,device,device.getBufferMemoryRequirements(*indices),
        MemoryPropertyFlagBits::eHostVisible | MemoryPropertyFlagBits::eHostCoherent);
    device.bindBufferMemory(*indices,*indexMemory,0);
    if (prefixCount) {
        auto* dst = static_cast<uint32_t*>(device.mapMemory(*indexMemory,0,prefixCount*sizeof(uint32_t)));
        std::iota(dst, dst+prefixCount, 0u);
        device.unmapMemory(*indexMemory);
    }
    bindStorage(*sceneBuffer,data.size());
}

GaussianRenderer::GaussianRenderer(PhysicalDevice gpu, Device dev, Buffer ordered, uint32_t count)
    : device(dev), prefixCount(count), orderedCapacity(count) {
    if (!ordered || !count || count > gpu.getProperties().limits.maxStorageBufferRange/sizeof(Gaussian))
        throw std::invalid_argument("Invalid GPU Gaussian buffer");
    bindStorage(ordered,count);
}

void GaussianRenderer::setOrderedCount(uint32_t count) {
    if (!orderedCapacity || count > orderedCapacity)
        throw std::invalid_argument("Invalid GPU Gaussian draw count");
    prefixCount = count;
}

void GaussianRenderer::bindStorage(Buffer records, size_t count) {
    const DescriptorSetLayoutBinding binding{0,DescriptorType::eStorageBuffer,1,ShaderStageFlagBits::eVertex};
    setLayout = device.createDescriptorSetLayoutUnique(DescriptorSetLayoutCreateInfo{}.setBindings(binding));
    const DescriptorPoolSize capacity{DescriptorType::eStorageBuffer,1};
    pool = device.createDescriptorPoolUnique(DescriptorPoolCreateInfo{}.setMaxSets(1).setPoolSizes(capacity));
    set = device.allocateDescriptorSets(DescriptorSetAllocateInfo{}.setDescriptorPool(*pool)
                                         .setSetLayouts(*setLayout)).front();
    const DescriptorBufferInfo buffer{records,0,count*sizeof(Gaussian)};
    WriteDescriptorSet write;
    write.setDstSet(set).setDescriptorType(DescriptorType::eStorageBuffer).setBufferInfo(buffer);
    device.updateDescriptorSets(write,{});
    const PushConstantRange range{ShaderStageFlagBits::eVertex,0,sizeof(View)};
    layout = device.createPipelineLayoutUnique(PipelineLayoutCreateInfo{}.setSetLayouts(*setLayout)
                                                .setPushConstantRanges(range));
}

UniquePipeline GaussianRenderer::pipeline(RenderPass pass, Extent2D size, bool layer) const {
    const VertexInputBindingDescription binding{0,sizeof(uint32_t),VertexInputRate::eInstance};
    const VertexInputAttributeDescription attr{0,0,Format::eR32Uint,0};
    PipelineVertexInputStateCreateInfo input;
    if (indices) input.setVertexBindingDescriptions(binding).setVertexAttributeDescriptions(attr);
    auto build=[&](const auto& vertex) {
        if (layer) return makePipeline(device,pass,*layout,size,vertex,layerFragment,input,
                                       PrimitiveTopology::eTriangleStrip,Compositing::Premultiplied,true);
        return makePipeline(device,pass,*layout,size,vertex,gaussianFragment,input,
                            PrimitiveTopology::eTriangleStrip,Compositing::Premultiplied);
    };
    return indices ? build(gaussianVertex) : build(orderedVertex);
}

void GaussianRenderer::sortVisible() {
    // Positive finite IEEE depths have the same order as their unsigned bits.
    // Stable byte passes retain the input index order on exact ties.
    static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float)==4);
    if (order.size() < 4096) {
        std::sort(order.begin(),order.end(),[](Key a,Key b){
            return a.z==b.z ? a.index<b.index : a.z>b.z;
        });
        return;
    }
    scratch.resize(order.size());
    for (unsigned shift=0; shift<32; shift+=8) {
        auto bucket = [shift](float z) {
            uint32_t bits;
            std::memcpy(&bits,&z,sizeof(bits));
            return (~bits >> shift) & 255u;
        };
        std::array<uint32_t,256> offsets{};
        for (const auto& k : order) ++offsets[bucket(k.z)];
        std::exclusive_scan(offsets.begin(),offsets.end(),offsets.begin(),0u);
        for (const auto& k : order) scratch[offsets[bucket(k.z)]++] = k;
        order.swap(scratch);
    }
}

void GaussianRenderer::draw(CommandBuffer cmd, const Camera& camera, Extent2D size, Vec vehicle) {
    const float origin = dot3(camera.eye,camera.forward);
    const float nearZ = camera.projection[2], farZ = camera.projection[3];
    if (!centers.empty() && (previous.forward!=camera.forward || previous.eye!=camera.eye ||
        previous.right!=camera.right || previous.down!=camera.down || previous.projection!=camera.projection)) {
        const float right = dot3(camera.eye,camera.right);
        const float down = dot3(camera.eye,camera.down);
        // Match the shader's padded cone with a small rounding margin. Tiny
        // scenes (including the clipping fixture) use the GPU check alone.
        const bool cull = centers.size()-prefixCount > 4096;
        order.clear();
        for (uint32_t i=prefixCount; i<centers.size(); ++i) {
            const float z = dot3(centers[i],camera.forward)-origin;
            if (!(z>nearZ && z<farZ && centers[i][3]>0)) continue;
            if (cull) {
                const float limit = 1.351f*z+.0001f;
                if (std::abs(dot3(centers[i],camera.right)-right)*camera.projection[0] > limit ||
                    std::abs(dot3(centers[i],camera.down)-down)*camera.projection[1] > limit) continue;
            }
            order.push_back({z,i});
        }
        sortVisible();
        if (!order.empty()) {
            auto* dst = static_cast<uint32_t*>(device.mapMemory(*indexMemory,0,submittedCount()*sizeof(uint32_t)));
            dst += prefixCount;
            for (const Key& k : order) {
                const auto j = k.index-prefixCount;
                const bool moving = !motion.empty() && (motion[j/8] & (1u << (j%8)));
                *dst++ = k.index | (moving ? 0x80000000u : 0u);
            }
            device.unmapMemory(*indexMemory);
        }
        previous = camera;
    }
    if (!submittedCount()) return;
    const View view{camera,{float(size.width),float(size.height),0,0},vehicle};
    cmd.pushConstants(*layout,ShaderStageFlagBits::eVertex,0,sizeof(view),&view);
    cmd.bindDescriptorSets(PipelineBindPoint::eGraphics,*layout,0,set,{});
    const DeviceSize offset = 0;
    if (indices) cmd.bindVertexBuffers(0,*indices,offset);
    cmd.draw(4,static_cast<uint32_t>(submittedCount()),0,0);
}
} // namespace ndv
