#include "display.h"
#include "drive_pacer.h"
#include <algorithm>
#include <cmath>
#include <iostream>

namespace ndv {
namespace {
SurfaceFormatKHR chooseFormat(PhysicalDevice gpu, SurfaceKHR surface) {
    const auto formats = gpu.getSurfaceFormatsKHR(surface);
    for (const auto& f : formats)
        if ((f.format == Format::eB8G8R8A8Srgb || f.format == Format::eR8G8B8A8Srgb) &&
            f.colorSpace == ColorSpaceKHR::eSrgbNonlinear) return f;
    if (formats.empty()) throw std::runtime_error("No Vulkan surface formats");
    return formats.front();
}
} // namespace

Display::Display(PhysicalDevice gpu, Device dev, Queue graphics, uint32_t family, SurfaceKHR surface,
                 const SurfaceCapabilitiesKHR& caps, SceneConfig settings, bool timed, bool capture)
    : device(dev), queue(graphics), config(settings), size(caps.currentExtent),
      depth(gpu,dev,depthFormat,ImageAspectFlagBits::eDepth,size,false) {
    const auto format = chooseFormat(gpu, surface);
    auto count = caps.minImageCount + 1;
    if (caps.maxImageCount) count = std::min(count, caps.maxImageCount);
    SwapchainCreateInfoKHR info;
    info.setSurface(surface).setMinImageCount(count).setImageFormat(format.format)
        .setImageColorSpace(format.colorSpace).setImageExtent(size).setImageArrayLayers(1)
        .setImageUsage(ImageUsageFlagBits::eColorAttachment).setPreTransform(caps.currentTransform)
        .setCompositeAlpha(CompositeAlphaFlagBitsKHR::eOpaque)
        .setPresentMode(PresentModeKHR::eFifo).setClipped(true);
    if (capture) {
        if (!(caps.supportedUsageFlags & ImageUsageFlagBits::eTransferSrc))
            throw std::runtime_error("Swapchain readback unavailable");
        info.imageUsage |= ImageUsageFlagBits::eTransferSrc;
        snapshot = std::make_unique<Snapshot>(gpu,dev,size,format.format);
    }
    swapchain = device.createSwapchainKHRUnique(info);
    pass = makePass(device, format.format, true);
    scene.emplace(gpu,device,*pass,size,config,ScenePass::Target::Window);
    if (timed) {
        timestampBits = gpu.getQueueFamilyProperties()[family].timestampValidBits;
        if (!timestampBits) throw std::runtime_error("GPU timestamps unavailable");
        tickMs = gpu.getProperties().limits.timestampPeriod * 1e-6;
        timestamps = device.createQueryPoolUnique({{},QueryType::eTimestamp,2});
    }
    for (auto image : device.getSwapchainImagesKHR(*swapchain)) {
        auto view=device.createImageViewUnique({{},image,ImageViewType::e2D,format.format,
            {},{ImageAspectFlagBits::eColor,0,1,0,1}});
        const ImageView attachments[]={*view,*depth.view};
        auto frame=device.createFramebufferUnique({{},*pass,2,attachments,size.width,size.height,1});
        targets.push_back({image,std::move(view),std::move(frame),device.createSemaphoreUnique({})});
    }
    acquired = device.createSemaphoreUnique({});
    done = device.createFenceUnique(FenceCreateInfo{FenceCreateFlagBits::eSignaled});
    pool = device.createCommandPoolUnique({CommandPoolCreateFlagBits::eResetCommandBuffer, family});
    cmd = device.allocateCommandBuffers({*pool,CommandBufferLevel::ePrimary,1}).front();
    std::cout << "Swapchain " << size.width << 'x' << size.height << ", "
              << targets.size() << " images, FIFO\n";
}

Display::~Display() { (void)vkDeviceWaitIdle(device); }

Result Display::acquire(uint32_t& index, LiveTiming* timing) {
    auto mark=LiveTiming::Clock::now();
    if (device.waitForFences(*done, true, UINT64_MAX) != Result::eSuccess)
        throw std::runtime_error("Frame fence wait failed");
    if (timestamps && submitted) {
        uint64_t t[2]{};
        if (device.getQueryPoolResults(*timestamps,0,2,sizeof(t),t,sizeof(uint64_t),
                QueryResultFlagBits::e64 | QueryResultFlagBits::eWait) != Result::eSuccess)
            throw std::runtime_error("Timestamp query failed");
        gpuMs = ((t[1]-t[0]) & (UINT64_MAX >> (64-timestampBits))) * tickMs;
    }
    if (timing) {
        timing->fence=LiveTiming::since(mark);
        timing->previousGpu=gpuMs;
        mark=LiveTiming::Clock::now();
    }
    const auto result = device.acquireNextImageKHR(*swapchain, UINT64_MAX, *acquired, {}, &index);
    if (timing) timing->acquire=LiveTiming::since(mark);
    if (result == Result::eErrorOutOfDateKHR) return result;
    if (result != Result::eSuccess && result != Result::eSuboptimalKHR)
        throw std::runtime_error("Acquire failed: " + to_string(result));
    return result;
}

void Display::submit(const Target& target, const LiveFrame& frame, LiveTiming* timing) {
    const PipelineStageFlags stage = timestamps ? PipelineStageFlagBits::eTopOfPipe
                                                : PipelineStageFlagBits::eColorAttachmentOutput;
    const Semaphore waits[] = {*acquired,frame.ready};
    const Semaphore signals[] = {*target.rendered,frame.reusable};
    const PipelineStageFlags stages[] = {stage,PipelineStageFlagBits::eAllCommands};
    const SubmitInfo submit{waits[1] ? 2u : 1u,waits,stages,1,&cmd,
                            signals[1] ? 2u : 1u,signals};
    device.resetFences(*done);
    const auto mark=LiveTiming::Clock::now();
    queue.submit(submit, *done);
    submitted = true;
    if (timing) timing->submit=LiveTiming::since(mark);
}

bool Display::present(uint32_t index, Live* live, DrivePacer& pacer, bool prefetch) {
    PresentInfoKHR present;
    present.setWaitSemaphores(*targets[index].rendered).setSwapchains(*swapchain).setImageIndices(index);
    auto mark=LiveTiming::Clock::now();
    if (live && source) {
        pacer.beforePresent(prefetch);
        if (live->profile) {
            live->timing.pacing+=LiveTiming::since(mark);
            mark=LiveTiming::Clock::now();
        }
    }
    if (live && live->profile && live->timing.generate>0 &&
        live->source.depthReadyAt!=LiveTiming::Clock::time_point{})
        live->timing.depthToPresent=LiveTiming::since(live->source.depthReadyAt);
    const auto status = queue.presentKHR(&present);
    if (live && live->profile) live->timing.present=LiveTiming::since(mark);
    if (status == Result::eErrorOutOfDateKHR || status == Result::eSuboptimalKHR) return false;
    if (status != Result::eSuccess) throw std::runtime_error("Present failed: " + to_string(status));
    return true;
}

bool Display::draw(const Orbit& orbit, Drive* drive, double seconds, Live* live, DrivePacer& pacer, HANDLE depthReady) {
    auto* timing=live && live->profile ? &live->timing : nullptr;
    uint32_t index=0;
    const auto result=acquire(index,timing);
    if (result==Result::eErrorOutOfDateKHR) return false;
    const auto& target=targets[index];

    // Never consume a depth result or start a generation on a failed
    // acquisition. No message pump or source poll between stage and draw.
    if (depthReady) {
        const auto mark=LiveTiming::Clock::now();
        pacer.stage(*live,depthReady);
        if (live->profile)
            live->timing.pacing+=std::max(0.,LiveTiming::since(mark)-live->timing.poll-live->timing.cudaHost);
    } else if (live) live->stage();

    cmd.reset();
    cmd.begin(CommandBufferBeginInfo{CommandBufferUsageFlagBits::eOneTimeSubmit});
    if (timestamps) {
        cmd.resetQueryPool(*timestamps,0,2);
        cmd.writeTimestamp(PipelineStageFlagBits::eTopOfPipe,*timestamps,0);
    }
    const auto camera=orbit.camera(size);
    const auto begin=LiveTiming::Clock::now();
    const auto frame=live ? live->prepare(cmd,camera,size) : LiveFrame{config.splats};
    const auto view=drive ? drive->sample(std::fmod(seconds,drive->duration()),camera)
        : Drive::View{{frame.renderer,camera,live ? live->index : 0,config.withVehicle ? Vec{0,0,1,0} : Vec{}}};
    const auto car=!frame.renderer ? ScenePass::Car::Last
                   : config.withVehicle ? ScenePass::Car::First : ScenePass::Car::Hidden;
    const ClearColorValue background{config.points || frame.renderer ? std::array<float,4>{.006f,.011f,.02f,1}
                                                                    : std::array<float,4>{.075f,.13f,.21f,1}};
    scene->record(cmd,*target.frame,camera,view,background,car);
    source=view.number;
    if (frame.renderer) splatCpuMs=LiveTiming::since(begin);

    const bool capture=snapshot && live && source>=live->captureIndex;
    if (capture) snapshot->record(cmd,target.image);
    if (timestamps) cmd.writeTimestamp(PipelineStageFlagBits::eBottomOfPipe,*timestamps,1);
    cmd.end();
    submit(target,frame,timing);
    if (!present(index,live,pacer,depthReady!=nullptr)) return false;
    if (capture) {
        snapshot->read(device,*done,live->capture);
        snapshot.reset();
        live->capture = nullptr;
    }
    return result == Result::eSuccess;
}
} // namespace ndv
