#include "offscreen.h"
#include "raster.h"
#include "vehicle.h"
#include "cloud.h"
#include "orbit.h"
#include "drive.h"
#include "transition.h"
#include "gaussian_renderer.h"
#include "tests/gaussian_reference.h"
#include <optional>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace vk;
using namespace ndv;
constexpr uint32_t width = 960, height = 540;
constexpr size_t pixels = width * height;
constexpr DeviceSize planeBytes = pixels * 4;

constexpr uint32_t vertexCode[] =
#include "offscreen.vert.inc"
;
constexpr uint32_t fragmentCode[] =
#include "offscreen.frag.inc"
;

Camera orbit(int step) {
    // Vehicle coordinates: +X forward, +Y left, +Z up. Look at (0,0,0.5).
    const float yaw = step * (3.14159265f / 6.f);
    const float c = std::cos(yaw), s = std::sin(yaw);
    return {{-6*c, -6*s, 5, 0}, {s, -c, 0, 0},
            {-.6f*c, -.6f*s, -.8f, 0}, {.8f*c, .8f*s, -.6f, 0},
            {2.f * 370 / width, 2.f * 370 / height, 1, 30}};
}

using Pixel = std::array<uint8_t, 4>;
struct Frame {
    std::vector<Pixel> color = std::vector<Pixel>(pixels);
    std::vector<float> depth = std::vector<float>(pixels);
};

// Four full-resolution views in yaw order (0, 90, 180, 270 degrees).
using RGB = std::array<uint8_t, 3>;
void savePreview(const char* path, const std::vector<RGB>& rgb) {
    std::ofstream out(path, std::ios::binary);
    out << "P6\n" << width*2 << ' ' << height*2 << "\n255\n";
    out.write(reinterpret_cast<const char*>(rgb.data()), rgb.size()*sizeof(RGB));
    out.close();
    if (!out) throw std::runtime_error("Cannot save Gaussian preview");
}

// Intersect pixel-center rays with the two finite planes independently of rasterization.
void validate(const Frame& frame, int step) {
    const double yaw = step * std::acos(-1.) / 6.;
    const double c = std::cos(yaw), s = std::sin(yaw);
    size_t counts[3]{};
    for (uint32_t y = 0; y < height; ++y) {
        const double v = (y + .5 - height / 2) / 370.;
        for (uint32_t x = 0; x < width; ++x) {
            const double u = (x + .5 - width / 2) / 370.;
            const double dx = (.8 - .6*v)*c + u*s;
            const double dy = (.8 - .6*v)*s - u*c;
            const double dz = .6 + .8*v;
            double expected = 1.;
            int layer = 0;
            bool boundary = false;
            for (int roof : {1, 0}) {
                const double z = (5. - roof) / dz;
                if (z < 1 || z > 30) continue;
                const double edge = std::max(std::abs(-6*c + dx*z - .5*roof) - (roof ? 2 : 4),
                                             std::abs(-6*s + dy*z - .25*roof) - (roof ? 1 : 3));
                // Fixed-point triangle edges may round to either side of a pixel center.
                if (std::abs(edge) < .002) boundary = true;
                if (edge <= 0) {
                    expected = 30. / 29. * (1. - 1. / z);
                    layer = roof + 1;
                    break;
                }
            }
            if (boundary) continue;
            constexpr Pixel colors[] = {{0,0,0,255}, {0,255,0,255}, {255,0,0,255}};
            const auto i = y * width + x;
            if (frame.color[i] != colors[layer] || !std::isfinite(frame.depth[i]) ||
                std::abs(frame.depth[i] - expected) > 1e-5) {
                throw std::runtime_error("Pixel mismatch at yaw " + std::to_string(step*30) +
                    " (" + std::to_string(x) + "," + std::to_string(y) + "), layer " +
                    std::to_string(layer) + ", depth " + std::to_string(frame.depth[i]) +
                    " expected " + std::to_string(expected));
            }
            ++counts[layer];
        }
    }
    if (!counts[0] || !counts[1] || !counts[2])
        throw std::runtime_error("Incomplete reference coverage");
    std::cout << "yaw=" << step*30 << " checked background/ground/roof="
              << counts[0] << '/' << counts[1] << '/' << counts[2] << '\n';
}

} // namespace

void verifyOffscreen(VkPhysicalDevice physical, VkDevice logical, VkQueue graphics, uint32_t family,
                     const ndv::Cloud* points, bool gaussian, ndv::GaussianRenderer* imported,
                     const char* preview, bool withVehicle, ndv::Drive* drive, const char* rgba) {
    using namespace vk;
    using namespace ndv;
    const PhysicalDevice gpu{physical};
    const Device device{logical};
    const Queue queue{graphics};
    const auto colorFormat = imported ? Format::eR8G8B8A8Srgb : Format::eR8G8B8A8Unorm;
    const Attachment color(gpu, device, colorFormat, ImageAspectFlagBits::eColor, {width, height});
    const Attachment depth(gpu, device, depthFormat, ImageAspectFlagBits::eDepth, {width, height});
    const auto pass = makePass(device, colorFormat);
    const std::array<ImageView, 2> views{*color.view, *depth.view};
    const auto framebuffer = device.createFramebufferUnique(
        FramebufferCreateInfo{{}, *pass, 2, views.data(), width, height, 1});
    const PushConstantRange cameraRange{ShaderStageFlagBits::eVertex, 0, sizeof(Camera)};
    const auto layout = device.createPipelineLayoutUnique(
        PipelineLayoutCreateInfo{}.setPushConstantRanges(cameraRange));
    std::optional<GaussianRenderer> fixtureRenderer;
    auto* splats = imported;
    std::vector<Gaussian> fixture;
    UniquePipeline pipeline;
    Vehicle car;
    if (gaussian) {
        if (!splats) {
            fixture = gaussianFixture();
            fixtureRenderer.emplace(gpu,device,queue,family,fixture);
            splats = &*fixtureRenderer;
        }
        pipeline = splats->pipeline(*pass,{width,height});
    } else {
        pipeline = points ? points->pipeline(device,*pass,*layout,{width,height})
            : makePipeline(device, *pass, *layout, {width, height}, vertexCode, fragmentCode);
    }
    if (!gaussian || withVehicle) car.create(gpu, device, *pass, *layout, {width, height});
    std::optional<Transition> transition;
    if (drive && drive->smooth())
        transition.emplace(gpu,device,*pass,Extent2D{width,height},*layout,*splats);

    // Readback is only used by this test. Keep both planes in a single mapped buffer.
    UniqueDeviceMemory memory;
    const auto buffer = device.createBufferUnique({{}, planeBytes*2, BufferUsageFlagBits::eTransferDst});
    memory = allocate(gpu, device, device.getBufferMemoryRequirements(*buffer),
                      MemoryPropertyFlagBits::eHostVisible);
    device.bindBufferMemory(*buffer, *memory, 0);
    const auto pool = device.createCommandPoolUnique({CommandPoolCreateFlagBits::eResetCommandBuffer, family});
    const auto cmd = device.allocateCommandBuffers({*pool, CommandBufferLevel::ePrimary, 1}).front();
    const auto fence = device.createFenceUnique({});
    const std::array<ClearValue, 2> clear{
        ClearColorValue{imported ? std::array<float, 4>{.006f,.011f,.02f,0}
                                 : std::array<float, 4>{0,0,0,gaussian ? 0.f : 1.f}},
        ClearDepthStencilValue{1.f, 0}};
    const Rect2D rect{{0,0}, {width, height}};

    enum class Scene { Planes, Car, CarFirst, CarLast };
    auto draw = [&](const Camera& camera, uint32_t first, Frame& frame, Scene scene = Scene::Planes,
                    const Drive::View* view = nullptr) {
        cmd.reset();
        cmd.begin(CommandBufferBeginInfo{CommandBufferUsageFlagBits::eOneTimeSubmit});
        const bool blending = view && view->weight > 0;
        if (blending) transition->render(cmd,camera,*view);
        cmd.beginRenderPass(RenderPassBeginInfo{*pass, *framebuffer, rect}.setClearValues(clear),
                            SubpassContents::eInline);
        if (!splats || withVehicle)
            cmd.pushConstants(*layout, ShaderStageFlagBits::eVertex, 0, sizeof(camera), &camera);
        if (!blending && (scene == Scene::Car || scene == Scene::CarFirst)) car.draw(cmd);
        if (blending) transition->resolve(cmd,view->weight);
        else if (scene != Scene::Car) {
            cmd.bindPipeline(PipelineBindPoint::eGraphics, *pipeline);
            if (view) view->renderer->draw(cmd,view->camera,{width,height},view->vehicle);
            else if (splats) splats->draw(cmd,camera,{width,height},withVehicle ? Vec{0,0,1,0} : Vec{});
            else if (points) points->draw(cmd);
            else {
                cmd.draw(4, 1, 0, first);
                cmd.draw(4, 1, 0, 1-first);
            }
        }
        if (scene == Scene::CarLast) car.draw(cmd);
        cmd.endRenderPass();
        auto copy = [&](Image src, ImageAspectFlagBits aspect, DeviceSize offset) {
            const BufferImageCopy region{offset, 0, 0, {aspect, 0, 0, 1}, {}, {width, height, 1}};
            cmd.copyImageToBuffer(src, ImageLayout::eTransferSrcOptimal, *buffer, region);
        };
        copy(*color.image, ImageAspectFlagBits::eColor, 0);
        copy(*depth.image, ImageAspectFlagBits::eDepth, planeBytes);
        const MemoryBarrier host{AccessFlagBits::eTransferWrite, AccessFlagBits::eHostRead};
        cmd.pipelineBarrier(PipelineStageFlagBits::eTransfer, PipelineStageFlagBits::eHost,
                            {}, host, {}, {});
        cmd.end();
        device.resetFences(*fence);
        queue.submit(SubmitInfo{}.setCommandBuffers(cmd), *fence);
        if (device.waitForFences(*fence, true, UINT64_MAX) != Result::eSuccess)
            throw std::runtime_error("Readback fence wait failed");
        const auto* data = static_cast<const uint8_t*>(device.mapMemory(*memory, 0, VK_WHOLE_SIZE));
        device.invalidateMappedMemoryRanges(MappedMemoryRange{*memory, 0, VK_WHOLE_SIZE});
        std::memcpy(frame.color.data(), data, planeBytes);
        std::memcpy(frame.depth.data(), data + planeBytes, planeBytes);
        device.unmapMemory(*memory);
    };

    Frame normal;
    if (drive) {
        std::ofstream video;
        if (rgba) {
            video.open(rgba,std::ios::binary);
            if (!video) throw std::runtime_error("Cannot open RGBA output");
        }
        constexpr int fps = 30;
        const int count = int(std::ceil(drive->duration()*fps))+1;
        unsigned previous = 0, sources = 0;
        unsigned checked = 0;
        for (int i=0; i<count; ++i) {
            const double seconds = std::min(i/double(fps),drive->duration());
            const float yaw = 24.f*std::sin(float(seconds/drive->duration())*6.2831853f);
            const auto cam = Orbit{yaw}.camera(rect.extent);
            const auto view = drive->sample(seconds,cam);
            draw(cam,0,normal,Scene::CarFirst,&view);
            if (view.number != previous) {
                if (previous && view.number != previous+1) throw std::runtime_error("Skipped keyframe");
                if (!rgba && view.weight > 0) {
                    // Compare the car with the single-view renderer at exactly
                    // the same trajectory sample, including any foreground.
                    Frame nearest;
                    auto single = view;
                    single.weight = 0;
                    draw(cam,0,nearest,Scene::CarFirst,&single);
                    if (normal.depth != nearest.depth)
                        throw std::runtime_error("Transition changed vehicle depth");
                    for (size_t j=0; j<pixels; ++j)
                        if (nearest.depth[j] < 1.f && normal.color[j] != nearest.color[j])
                            throw std::runtime_error("Transition changed vehicle pixels");
                    ++checked;
                }
                previous = view.number;
                ++sources;
            }
            size_t body = 0, background = 0;
            for (size_t j=0; j<pixels; ++j) {
                if (normal.depth[j] < 1.f) ++body;
                else if (normal.color[j][3]) ++background;
            }
            if (!body || !background) throw std::runtime_error("Missing vehicle or scene in drive");
            if (rgba) video.write(reinterpret_cast<const char*>(normal.color.data()),planeBytes);
        }
        if (rgba) {
            video.close();
            if (!video) throw std::runtime_error("Cannot write RGBA drive");
        }
        if (transition && !rgba) {
            if (!checked) throw std::runtime_error("No transition was sampled");
            std::cout << "PASS: preserved vehicle depth and colour at " << checked << " transitions\n";
        }
        std::cout << "PASS: drive " << sources << " keyframes, " << count
                  << " rendered frames at " << fps << " Hz timeline\n";
        return;
    }
    if (imported) {
        std::vector<RGB> sheet(preview ? pixels*4 : 0);
        Frame isolated, combined;
        for (int yaw=0; yaw<360; yaw+=30) {
            const auto camera = Orbit{float(yaw)}.camera(rect.extent);
            draw(camera, 0, normal);
            size_t visible = 0, overlap = 0;
            if (withVehicle) {
                draw(camera,0,isolated,Scene::Car);
                draw(camera,0,combined,Scene::CarFirst);
                if (isolated.depth != combined.depth) throw std::runtime_error("Vehicle depth changed");
                for (size_t i=0; i<pixels; ++i) {
                    if (isolated.depth[i] == 1.f) {
                        if (combined.color[i] != normal.color[i])
                            throw std::runtime_error("Vehicle changed pixels outside its silhouette");
                    } else if (combined.color[i] == isolated.color[i]) ++visible;
                    else ++overlap;
                }
                if (!visible) throw std::runtime_error("Vehicle invisible in Gaussian scene");
                std::cout << "vehicle_visible=" << visible << " foreground_overlap=" << overlap << ' ';
            }
            size_t covered = 0, nearPixels = 0, nearMissing = 0;
            for (size_t i=0; i<pixels; ++i) {
                if (normal.depth[i] != 1.f) throw std::runtime_error("Unexpected Gaussian depth write");
                const auto& pixel = normal.color[i];
                if (pixel[3]) ++covered;
                // Same vehicle-centred area for the before/after comparison.
                const float u = (2.f*(float(i%width)+.5f)/width-1.f)/camera.projection[0];
                const float v = (2.f*(float(i/width)+.5f)/height-1.f)/camera.projection[1];
                auto ray = [&](int a){ return camera.forward[a]+u*camera.right[a]+v*camera.down[a]; };
                if (ray(2) < 0) {
                    const float t = -camera.eye[2]/ray(2);
                    const float x = camera.eye[0]+t*ray(0), y = camera.eye[1]+t*ray(1);
                    if (x*x+y*y <= 36.f) {
                        ++nearPixels;
                        if (pixel[3] < 128) ++nearMissing;
                    }
                }
                if (preview && yaw%90 == 0) {
                    const int tile = yaw/90;
                    const size_t offset = (tile/2*height + i/width)*2*width + tile%2*width + i%width;
                    const auto& output = withVehicle ? combined.color[i] : pixel;
                    sheet[offset] = {output[0],output[1],output[2]};
                }
            }
            if (!covered) throw std::runtime_error("Empty Gaussian view at yaw "+std::to_string(yaw));
            std::cout << "yaw=" << yaw << " submitted=" << splats->submittedCount()
                      << " nonzero_alpha_pct=" << 100.*covered/pixels
                      << " near_low_alpha_pct=" << 100.*nearMissing/nearPixels << '\n';
        }
        if (preview) savePreview(preview, sheet);
        std::cout << "PASS: NDVG, 12 orbit angles, nonempty alpha and preserved depth\n";
        return;
    }
    if (splats) {
        for (int yaw=0; yaw<360; yaw+=30) {
            const auto camera = Orbit{float(yaw)}.camera(rect.extent);
            draw(camera,0,normal);
            if (splats->submittedCount()!=5) throw std::runtime_error("Gaussian clipping mismatch");
            checkGaussianImage(fixture,camera,rect.extent,normal.color.data(),normal.depth.data(),yaw);
        }
        std::cout << "PASS: Gaussian projection, sorting, RGBA blending and depth preservation\n";
        // Observe a white road sample and a raised control from above.
        // Translate the car (heading +Y) over the same point for each tyre.
        const Camera top{{0,0,6,0},{1,0,0,0},{0,-1,0,0},{0,0,-1,0},
                         {1.8f*height/width,1.8f,.1f,30}};
        std::vector<Gaussian> samples;
        for (float z : {0.f,.6f})
            samples.push_back({z,0,z,1, 0,0,0,1, .04f,.04f,.01f,1, 1,1,1,0});
        GaussianRenderer probes(gpu,device,queue,family,samples);
        Drive::View view{{&probes,top,0,{}}};
        draw(top,0,normal,Scene::Planes,&view);
        const size_t center=(height/2)*width+width/2;
        const auto road=normal.color[center], raised=normal.color[center+54];
        if (road[0]<200 || raised[0]<200) throw std::runtime_error("Missing shadow probes");
        auto brightness=[&](float x,float y) {
            view.vehicle={y,-x,0,1};
            draw(top,0,normal,Scene::Planes,&view);
            if (normal.color[center+54]!=raised || normal.color[center][3]!=road[3])
                throw std::runtime_error("Contact shadow changed raised colour or road coverage");
            return normal.color[center][0];
        };
        const auto chassis=brightness(0,0), edge=brightness(0,1.1f);
        if (!chassis || chassis>=edge || edge>=road[0] || brightness(0,2)!=road[0])
            throw std::runtime_error("Invalid chassis shadow falloff");
        for (float x : {-halfWheelbase,halfWheelbase})
            for (float y : {-.82f,.82f})
                if (brightness(x,y)>=chassis)
                    throw std::runtime_error("Missing wheel contact shadow");
        std::cout << "PASS: four rotated contacts, chassis falloff and raised control\n";
        return;
    }
    Frame reversed, isolated, combined;
    size_t visible = 0, occluded = 0;
    for (int step = 0; step < 12; ++step) {
        const auto camera = points ? Orbit{step*30.f}.camera({width,height}) : orbit(step);
        draw(camera, 0, normal);
        if (!points) {
            draw(camera, 1, reversed);
            if (normal.color != reversed.color || normal.depth != reversed.depth)
                throw std::runtime_error("Draw order changed pixels at yaw " + std::to_string(step*30));
            validate(normal, step);
        }
        // Compare the combined frame with the nearest depth of the two isolated renders.
        draw(camera, 0, isolated, Scene::Car);
        draw(camera, 0, combined, Scene::CarLast);
        draw(camera, 0, reversed, Scene::CarFirst);
        size_t front = 0, behind = 0, missing = 0, emptyBackground = 0;
        for (size_t i = 0; i < pixels; ++i) {
            if (normal.depth[i] == 1.f) ++emptyBackground;
            if (combined.depth[i] == 1.f) ++missing;
            const bool nearer = isolated.depth[i] < normal.depth[i];
            // With LESS, the first writer wins exact depth ties.
            const auto& last = nearer ? isolated : normal;
            const auto& first = isolated.depth[i] <= normal.depth[i] ? isolated : normal;
            if (combined.depth[i] != last.depth[i] || combined.color[i] != last.color[i] ||
                reversed.depth[i] != first.depth[i] || reversed.color[i] != first.color[i])
                throw std::runtime_error("Vehicle depth mismatch at yaw " + std::to_string(step*30));
            if (isolated.depth[i] < 1.f) {
                if (nearer) ++front;
                if (isolated.depth[i] > normal.depth[i]) ++behind;
            }
        }
        if (!points && (!front || !behind)) throw std::runtime_error("Missing vehicle occlusion coverage");
        if (points) {
            if (emptyBackground == pixels || !front)
                throw std::runtime_error("Missing point cloud or vehicle coverage");
            std::cout << "yaw=" << step*30 << " background_missing_pct=" << 100.*emptyBackground/pixels
                      << " missing_pct=" << 100.*missing/pixels
                      << " car_visible=" << front << " car_occluded=" << behind << '\n';
        }
        visible += front;
        occluded += behind;
    }
    std::cout << "PASS: 960x540 RGBA8 + D32, 12 orbit angles, both draw orders\n";
    std::cout << "PASS: vehicle pixels visible=" << visible << " occluded=" << occluded << '\n';
}
