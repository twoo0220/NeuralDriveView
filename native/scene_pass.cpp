#include "scene_pass.h"

namespace ndv {
namespace {
constexpr uint32_t vertexCode[] =
#include "offscreen.vert.inc"
;
constexpr uint32_t fragmentCode[] =
#include "offscreen.frag.inc"
;
constexpr uint32_t orbitVertex[] =
#include "orbit.vert.inc"
;
constexpr uint32_t fragment[] =
#include "orbit.frag.inc"
;
} // namespace

ScenePass::ScenePass(PhysicalDevice gpu, Device device, RenderPass output, Extent2D extent,
                     const SceneConfig& config, Target destination)
    : pass(output), size(extent), points(config.points), target(destination) {
    if (!config.splats || config.withVehicle) {
        const PushConstantRange range{ShaderStageFlagBits::eVertex,0,sizeof(Camera)};
        layout=device.createPipelineLayoutUnique(PipelineLayoutCreateInfo{}.setPushConstantRanges(range));
        vehicle.create(gpu,device,pass,*layout,size);
    }
    if (config.splats) {
        pipeline=config.splats->pipeline(pass,size);
        if (config.smooth) transition.emplace(gpu,device,pass,size,*layout,*config.splats);
    } else if (points) {
        pipeline=points->pipeline(device,pass,*layout,size);
    } else if (target==Target::Window) {
        pipeline=makePipeline(device,pass,*layout,size,orbitVertex,fragment);
    } else {
        pipeline=makePipeline(device,pass,*layout,size,vertexCode,fragmentCode);
    }
}

void ScenePass::record(CommandBuffer cmd, Framebuffer frame, const Camera& camera,
                       const Drive::View& view, ClearColorValue background, Car car, uint32_t firstPlane) const {
    const bool blending=view.weight>0;
    if (blending) transition->render(cmd,camera,view);
    const std::array<ClearValue,2> clear{background,ClearDepthStencilValue{1.f,0}};
    cmd.beginRenderPass(RenderPassBeginInfo{pass,frame,Rect2D{{0,0},size}}.setClearValues(clear),
                        SubpassContents::eInline);
    if (blending) {
        transition->resolve(cmd,view.weight);
    } else {
        if (layout) cmd.pushConstants(*layout,ShaderStageFlagBits::eVertex,0,sizeof(camera),&camera);
        if (car==Car::First || car==Car::Only) vehicle.draw(cmd);
        if (car!=Car::Only) {
            cmd.bindPipeline(PipelineBindPoint::eGraphics,*pipeline);
            if (view.renderer) view.renderer->draw(cmd,view.camera,size,view.vehicle);
            else if (points) points->draw(cmd);
            else if (target==Target::Window) cmd.draw(4,1+34*5,0,0);
            else {
                // The depth fixture draws the two planes in both orders.
                cmd.draw(4,1,0,firstPlane);
                cmd.draw(4,1,0,1-firstPlane);
            }
        }
        if (car==Car::Last) vehicle.draw(cmd);
    }
    cmd.endRenderPass();
}
} // namespace ndv
