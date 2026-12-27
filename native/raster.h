#pragma once
#include <vulkan/vulkan.hpp>
#include <array>
#include <stdexcept>

namespace ndv {
using namespace vk;
inline constexpr Format depthFormat = Format::eD32Sfloat;
using Vec = std::array<float, 4>;
struct Camera {
    Vec eye, right, down, forward, projection;
};
static_assert(sizeof(Camera) == 80);

inline UniqueDeviceMemory allocate(PhysicalDevice gpu, Device device, MemoryRequirements req,
                            MemoryPropertyFlags flags) {
    const auto props = gpu.getMemoryProperties();
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if ((req.memoryTypeBits & (1u << i)) &&
            (props.memoryTypes[i].propertyFlags & flags) == flags)
            return device.allocateMemoryUnique({req.size, i});
    }
    throw std::runtime_error("No suitable Vulkan memory type");
}

struct Attachment {
    UniqueDeviceMemory memory;
    UniqueImage image;
    UniqueImageView view;

    Attachment(PhysicalDevice gpu, Device device, Format format, ImageAspectFlagBits aspect,
               Extent2D extent, bool readback = true, bool sampled = false) {
        const auto usage = (readback ? ImageUsageFlagBits::eTransferSrc : ImageUsageFlags{}) |
            (sampled ? ImageUsageFlagBits::eSampled : ImageUsageFlags{}) |
            (aspect == ImageAspectFlagBits::eColor ? ImageUsageFlagBits::eColorAttachment
                                                  : ImageUsageFlagBits::eDepthStencilAttachment);
        image = device.createImageUnique({{}, ImageType::e2D, format, {extent.width, extent.height, 1},
            1, 1, SampleCountFlagBits::e1, ImageTiling::eOptimal, usage});
        memory = allocate(gpu, device, device.getImageMemoryRequirements(*image),
                          MemoryPropertyFlagBits::eDeviceLocal);
        device.bindImageMemory(*image, *memory, 0);
        view = device.createImageViewUnique({{}, *image, ImageViewType::e2D, format, {},
                                             {aspect, 0, 1, 0, 1}});
    }
};

inline UniqueRenderPass makePass(Device device, Format colorFormat, bool present = false) {
    std::array<AttachmentDescription, 2> descriptions{};
    for (auto& a : descriptions) {
        a.samples = SampleCountFlagBits::e1;
        a.loadOp = AttachmentLoadOp::eClear;
        a.storeOp = AttachmentStoreOp::eStore;
        a.stencilLoadOp = AttachmentLoadOp::eDontCare;
        a.stencilStoreOp = AttachmentStoreOp::eDontCare;
        a.initialLayout = ImageLayout::eUndefined;
        a.finalLayout = ImageLayout::eTransferSrcOptimal;
    }
    descriptions[0].format = colorFormat;
    descriptions[1].format = depthFormat;
    if (present) {
        descriptions[0].finalLayout = ImageLayout::ePresentSrcKHR;
        descriptions[1].finalLayout = ImageLayout::eDepthStencilAttachmentOptimal;
        descriptions[1].storeOp = AttachmentStoreOp::eDontCare;
    }
    const AttachmentReference color{0, ImageLayout::eColorAttachmentOptimal};
    const AttachmentReference depth{1, ImageLayout::eDepthStencilAttachmentOptimal};
    SubpassDescription subpass;
    subpass.setColorAttachments(color).setPDepthStencilAttachment(&depth);
    const SubpassDependency transfer{0, VK_SUBPASS_EXTERNAL,
        PipelineStageFlagBits::eColorAttachmentOutput | PipelineStageFlagBits::eEarlyFragmentTests |
        PipelineStageFlagBits::eLateFragmentTests, PipelineStageFlagBits::eTransfer,
        AccessFlagBits::eColorAttachmentWrite | AccessFlagBits::eDepthStencilAttachmentWrite,
        AccessFlagBits::eTransferRead};
    RenderPassCreateInfo info;
    info.setAttachments(descriptions).setSubpasses(subpass);
    const auto attachmentStages = PipelineStageFlagBits::eColorAttachmentOutput |
        PipelineStageFlagBits::eEarlyFragmentTests | PipelineStageFlagBits::eLateFragmentTests;
    const SubpassDependency acquire{VK_SUBPASS_EXTERNAL, 0, attachmentStages, attachmentStages,
        {}, AccessFlagBits::eColorAttachmentWrite | AccessFlagBits::eDepthStencilAttachmentWrite};
    info.setDependencies(present ? acquire : transfer);
    return device.createRenderPassUnique(info);
}

enum class Compositing { Opaque, Premultiplied, Resolve };

template<size_t V, size_t F>
UniquePipeline makePipeline(Device device, RenderPass pass, PipelineLayout layout, Extent2D size,
                            const uint32_t (&vertexCode)[V], const uint32_t (&fragmentCode)[F],
                            const PipelineVertexInputStateCreateInfo& vertex = {},
                            PrimitiveTopology topology = PrimitiveTopology::eTriangleStrip,
                            Compositing mode = Compositing::Opaque, bool layer = false) {
    const auto vs = device.createShaderModuleUnique({{}, sizeof(vertexCode), vertexCode});
    const auto fs = device.createShaderModuleUnique({{}, sizeof(fragmentCode), fragmentCode});
    const std::array<PipelineShaderStageCreateInfo, 2> stages{{
        {{}, ShaderStageFlagBits::eVertex, *vs, "main"},
        {{}, ShaderStageFlagBits::eFragment, *fs, "main"}}};
    const PipelineInputAssemblyStateCreateInfo assembly{{}, topology};
    const Viewport viewport{0, 0, float(size.width), float(size.height), 0, 1};
    const Rect2D rect{{0, 0}, size};
    PipelineViewportStateCreateInfo viewportState;
    viewportState.setViewports(viewport).setScissors(rect);
    PipelineRasterizationStateCreateInfo raster;
    raster.setLineWidth(1.f);
    const PipelineMultisampleStateCreateInfo samples{{}, SampleCountFlagBits::e1};
    const PipelineDepthStencilStateCreateInfo depth{{}, true, mode != Compositing::Premultiplied,
        mode == Compositing::Resolve ? CompareOp::eAlways : CompareOp::eLess};
    PipelineColorBlendAttachmentState write;
    if (mode == Compositing::Premultiplied) {
        write.setBlendEnable(true)
             .setSrcColorBlendFactor(BlendFactor::eOne).setDstColorBlendFactor(BlendFactor::eOneMinusSrcAlpha)
             .setSrcAlphaBlendFactor(BlendFactor::eOne).setDstAlphaBlendFactor(BlendFactor::eOneMinusSrcAlpha);
    }
    write.colorWriteMask = ColorComponentFlagBits::eR | ColorComponentFlagBits::eG |
                           ColorComponentFlagBits::eB | ColorComponentFlagBits::eA;
    PipelineColorBlendStateCreateInfo blend;
    const std::array<PipelineColorBlendAttachmentState,2> writes{write,write};
    blend.setAttachmentCount(layer ? 2u : 1u).setPAttachments(writes.data());
    GraphicsPipelineCreateInfo info;
    info.setStages(stages).setPVertexInputState(&vertex).setPInputAssemblyState(&assembly)
        .setPViewportState(&viewportState).setPRasterizationState(&raster)
        .setPMultisampleState(&samples).setPDepthStencilState(&depth)
        .setPColorBlendState(&blend).setLayout(layout).setRenderPass(pass);
    return device.createGraphicsPipelineUnique({}, info).value;
}
} // namespace ndv
