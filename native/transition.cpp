#include "transition.h"

namespace ndv {
namespace {
constexpr uint32_t vertex[] =
#include "transition.vert.inc"
;
constexpr uint32_t fragment[] =
#include "transition.frag.inc"
;
constexpr Format colorFormat = Format::eR8G8B8A8Srgb;
constexpr Format surfaceFormat = Format::eR8G8B8A8Unorm;

UniqueRenderPass layerPass(Device device) {
    std::array<AttachmentDescription,3> descriptions{};
    for (auto& a : descriptions) {
        a.samples = SampleCountFlagBits::e1;
        a.loadOp = AttachmentLoadOp::eClear;
        a.storeOp = AttachmentStoreOp::eStore;
        a.stencilLoadOp = AttachmentLoadOp::eDontCare;
        a.stencilStoreOp = AttachmentStoreOp::eDontCare;
        a.initialLayout = ImageLayout::eUndefined;
        a.finalLayout = ImageLayout::eShaderReadOnlyOptimal;
    }
    descriptions[0].format = colorFormat;
    descriptions[1].format = surfaceFormat;
    descriptions[2].format = depthFormat;
    const std::array<AttachmentReference,2> colors{{
        {0,ImageLayout::eColorAttachmentOptimal}, {1,ImageLayout::eColorAttachmentOptimal}}};
    const AttachmentReference depth{2,ImageLayout::eDepthStencilAttachmentOptimal};
    SubpassDescription subpass;
    subpass.setColorAttachments(colors).setPDepthStencilAttachment(&depth);
    const SubpassDependency sample{0,VK_SUBPASS_EXTERNAL,
        PipelineStageFlagBits::eColorAttachmentOutput | PipelineStageFlagBits::eEarlyFragmentTests |
        PipelineStageFlagBits::eLateFragmentTests,PipelineStageFlagBits::eFragmentShader,
        AccessFlagBits::eColorAttachmentWrite | AccessFlagBits::eDepthStencilAttachmentWrite,
        AccessFlagBits::eShaderRead};
    return device.createRenderPassUnique(RenderPassCreateInfo{}.setAttachments(descriptions)
                                         .setSubpasses(subpass).setDependencies(sample));
}
} // namespace

Transition::Target::Target(PhysicalDevice gpu, Device device, RenderPass pass, Extent2D extent)
    : color(gpu,device,colorFormat,ImageAspectFlagBits::eColor,extent,false,true),
      surface(gpu,device,surfaceFormat,ImageAspectFlagBits::eColor,extent,false,true),
      depth(gpu,device,depthFormat,ImageAspectFlagBits::eDepth,extent,false,true) {
    const ImageView views[] = {*color.view,*surface.view,*depth.view};
    frame = device.createFramebufferUnique({{},pass,3,views,extent.width,extent.height,1});
}

Transition::Transition(PhysicalDevice gpu, Device device, RenderPass output, Extent2D extent,
                       PipelineLayout camera, const GaussianRenderer& renderer)
    : size(extent), cameraLayout(camera), pass(layerPass(device)),
      primary(gpu,device,*pass,size), secondary(gpu,device,*pass,size) {
    car.create(gpu,device,*pass,cameraLayout,size,true);
    splats = renderer.pipeline(*pass,size,true);
    sampler = device.createSamplerUnique(SamplerCreateInfo{});
    constexpr auto type = DescriptorType::eCombinedImageSampler;
    const DescriptorSetLayoutBinding binding{0,type,5,ShaderStageFlagBits::eFragment};
    textures = device.createDescriptorSetLayoutUnique(DescriptorSetLayoutCreateInfo{}.setBindings(binding));
    const DescriptorPoolSize capacity{type,5};
    pool = device.createDescriptorPoolUnique(DescriptorPoolCreateInfo{}.setMaxSets(1).setPoolSizes(capacity));
    set = device.allocateDescriptorSets(DescriptorSetAllocateInfo{}.setDescriptorPool(*pool)
                                         .setSetLayouts(*textures)).front();
    const ImageView views[] = {*primary.color.view,*secondary.color.view,*primary.surface.view,
                               *secondary.surface.view,*primary.depth.view};
    std::array<DescriptorImageInfo,5> images{};
    for (size_t i=0; i<images.size(); ++i)
        images[i] = DescriptorImageInfo{*sampler,views[i],ImageLayout::eShaderReadOnlyOptimal};
    WriteDescriptorSet write;
    write.setDstSet(set).setDescriptorType(type).setImageInfo(images);
    device.updateDescriptorSets(write,{});
    const PushConstantRange range{ShaderStageFlagBits::eFragment,0,sizeof(float)};
    layout = device.createPipelineLayoutUnique(PipelineLayoutCreateInfo{}.setSetLayouts(*textures)
                                                .setPushConstantRanges(range));
    composite = makePipeline(device,output,*layout,size,vertex,fragment,{},
                             PrimitiveTopology::eTriangleList,Compositing::Resolve);
}

void Transition::render(CommandBuffer cmd, const Camera& camera, const Drive::View& view) const {
    const std::array<ClearValue,3> clear{
        ClearColorValue{std::array<float,4>{.006f,.011f,.02f,0}},
        ClearColorValue{std::array<float,4>{}}, ClearDepthStencilValue{1.f,0}};
    auto draw = [&](const Target& target, const Drive::Layer& layer) {
        cmd.beginRenderPass(RenderPassBeginInfo{*pass,*target.frame,Rect2D{{0,0},size}}.setClearValues(clear),
                            SubpassContents::eInline);
        cmd.pushConstants(cameraLayout,ShaderStageFlagBits::eVertex,0,sizeof(camera),&camera);
        car.draw(cmd);
        cmd.bindPipeline(PipelineBindPoint::eGraphics,*splats);
        layer.renderer->draw(cmd,layer.camera,size,layer.vehicle);
        cmd.endRenderPass();
    };
    draw(primary,view);
    draw(secondary,view.other);
}

void Transition::resolve(CommandBuffer cmd, float weight) const {
    cmd.bindPipeline(PipelineBindPoint::eGraphics,*composite);
    cmd.bindDescriptorSets(PipelineBindPoint::eGraphics,*layout,0,set,{});
    cmd.pushConstants(*layout,ShaderStageFlagBits::eFragment,0,sizeof(weight),&weight);
    cmd.draw(3,1,0,0);
}
} // namespace ndv
