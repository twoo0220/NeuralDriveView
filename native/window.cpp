#include "cloud.h"
#include "gaussian_renderer.h"
#include "orbit.h"
#include "drive.h"
#include "live.h"
#include "snapshot.h"
#include "transition.h"
#include "window.h"
#include "raster.h"
#include "vehicle.h"
#include <windowsx.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <system_error>
#include <thread>
#include <vector>

namespace {
using namespace vk;
using namespace ndv;

// Keep the FIFO from filling in bursts during replay. Leave time for input
// and sorting, and resume from now after a stall instead of catching up.
class DrivePacer {
    using Clock = std::chrono::steady_clock;
    HANDLE timer = nullptr;
    Clock::time_point next{};
public:
    DrivePacer() {
        timer = CreateWaitableTimerExW(nullptr,nullptr,CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                       TIMER_MODIFY_STATE | SYNCHRONIZE);
    }
    ~DrivePacer() { if (timer) CloseHandle(timer); }
    DrivePacer(const DrivePacer&) = delete;
    DrivePacer& operator=(const DrivePacer&) = delete;
    void waitUntil(Clock::time_point deadline) {
        const auto delay = deadline-Clock::now();
        if (delay > Clock::duration::zero()) {
            LARGE_INTEGER due{};
            due.QuadPart = -std::chrono::duration_cast<std::chrono::nanoseconds>(delay).count()/100-1;
            if (timer && SetWaitableTimer(timer,&due,0,nullptr,nullptr,FALSE))
                WaitForSingleObject(timer,INFINITE);
            else std::this_thread::sleep_until(deadline);
        }
    }
    void wait() {
        waitUntil(next);
        next = Clock::now()+std::chrono::milliseconds(20);
    }
    // Reserve the first 7 ms of the existing 20 ms period for variable
    // CUDA interop costs. Late frames are presented immediately.
    void beforePresent() { waitUntil(next-std::chrono::milliseconds(13)); }
};
constexpr uint32_t orbitVertex[] =
#include "orbit.vert.inc"
;
constexpr uint32_t fragment[] =
#include "orbit.frag.inc"
;

SurfaceFormatKHR chooseFormat(PhysicalDevice gpu, SurfaceKHR surface) {
    const auto formats = gpu.getSurfaceFormatsKHR(surface);
    for (const auto& f : formats)
        if ((f.format == Format::eB8G8R8A8Srgb || f.format == Format::eR8G8B8A8Srgb) &&
            f.colorSpace == ColorSpaceKHR::eSrgbNonlinear) return f;
    if (formats.empty()) throw std::runtime_error("No Vulkan surface formats");
    return formats.front();
}

// One graphics submission in flight. Presentation completion is tied to each image.
struct Display {
    Device device;
    Queue queue;
    const Cloud* points;
    GaussianRenderer* splats;
    unsigned source = 0;
    UniqueQueryPool timestamps;
    uint32_t timestampBits = 0;
    double tickMs = 0;
    bool submitted = false;
    double gpuMs = 0;
    double splatCpuMs = 0;
    Extent2D size;
    UniqueSwapchainKHR swapchain;
    std::unique_ptr<Snapshot> snapshot;
    UniqueRenderPass pass;
    UniquePipelineLayout layout;
    UniquePipeline pipeline;
    Vehicle vehicle;
    std::unique_ptr<Transition> transition;
    Attachment depth;
    std::vector<UniqueImageView> views;
    std::vector<UniqueFramebuffer> frames;
    std::vector<UniqueSemaphore> rendered;
    UniqueSemaphore acquired;
    UniqueFence done;
    UniqueCommandPool pool;
    CommandBuffer cmd;

    Display(PhysicalDevice gpu, Device dev, Queue graphics, uint32_t family, SurfaceKHR surface,
            Extent2D extent, const SurfaceCapabilitiesKHR& caps, const Cloud* cloud, bool benchmark,
            GaussianRenderer* renderer, bool withVehicle, bool smooth, bool capture)
        : device(dev), queue(graphics), points(cloud), splats(renderer), size(extent),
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
        if (!splats || withVehicle) {
            const PushConstantRange range{ShaderStageFlagBits::eVertex, 0, sizeof(Camera)};
            layout = device.createPipelineLayoutUnique(PipelineLayoutCreateInfo{}.setPushConstantRanges(range));
            vehicle.create(gpu, device, *pass, *layout, size);
        }
        if (splats) {
            pipeline = splats->pipeline(*pass,size);
            if (smooth) transition = std::make_unique<Transition>(gpu,dev,*pass,size,*layout,*splats);
        } else {
            pipeline = points ? points->pipeline(device,*pass,*layout,size)
                              : makePipeline(device, *pass, *layout, size, orbitVertex, fragment);
        }
        if (benchmark) {
            timestampBits = gpu.getQueueFamilyProperties()[family].timestampValidBits;
            if (!timestampBits) throw std::runtime_error("GPU timestamps unavailable");
            tickMs = gpu.getProperties().limits.timestampPeriod * 1e-6;
            timestamps = device.createQueryPoolUnique({{},QueryType::eTimestamp,2});
        }
        for (auto image : device.getSwapchainImagesKHR(*swapchain)) {
            views.push_back(device.createImageViewUnique({{}, image, ImageViewType::e2D, format.format,
                {}, {ImageAspectFlagBits::eColor,0,1,0,1}}));
            const ImageView attachments[] = {*views.back(), *depth.view};
            frames.push_back(device.createFramebufferUnique({{}, *pass, 2, attachments, size.width, size.height, 1}));
            rendered.push_back(device.createSemaphoreUnique({}));
        }
        acquired = device.createSemaphoreUnique({});
        done = device.createFenceUnique(FenceCreateInfo{FenceCreateFlagBits::eSignaled});
        pool = device.createCommandPoolUnique({CommandPoolCreateFlagBits::eResetCommandBuffer, family});
        cmd = device.allocateCommandBuffers({*pool,CommandBufferLevel::ePrimary,1}).front();
        std::cout << "Swapchain " << size.width << 'x' << size.height << ", "
                  << frames.size() << " images, FIFO\n";
    }

    ~Display() { (void)vkDeviceWaitIdle(device); }

    bool draw(const Orbit& orbit, Drive* drive, double seconds, Live* live, DrivePacer& pacer) {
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
        if (live && live->profile) {
            live->timing.fence=LiveTiming::since(mark);
            live->timing.previousGpu=gpuMs;
            mark=LiveTiming::Clock::now();
        }
        uint32_t index = 0;
        const auto result = device.acquireNextImageKHR(*swapchain, UINT64_MAX, *acquired, {}, &index);
        if (live && live->profile) live->timing.acquire=LiveTiming::since(mark);
        if (result == Result::eErrorOutOfDateKHR) return false;
        if (result != Result::eSuccess && result != Result::eSuboptimalKHR)
            throw std::runtime_error("Acquire failed: " + to_string(result));

        cmd.reset();
        cmd.begin(CommandBufferBeginInfo{CommandBufferUsageFlagBits::eOneTimeSubmit});
        if (timestamps) {
            cmd.resetQueryPool(*timestamps,0,2);
            cmd.writeTimestamp(PipelineStageFlagBits::eTopOfPipe,*timestamps,0);
        }
        const std::array<ClearValue,2> clear{
            ClearColorValue{points || splats ? std::array<float,4>{.006f,.011f,.02f,1}
                                   : std::array<float,4>{.075f,.13f,.21f,1}}, ClearDepthStencilValue{1.f,0}};
        const Camera cam = orbit.camera(size);
        const auto begin = std::chrono::steady_clock::now();
        if (live) splats = live->prepare(cmd,cam);
        const auto view = drive ? drive->sample(std::fmod(seconds,drive->duration()),cam)
                                : Drive::View{{splats,cam,live ? live->index : 0,layout ? Vec{0,0,1,0} : Vec{}}};
        const bool blending = view.weight > 0;
        if (blending) transition->render(cmd,cam,view);
        cmd.beginRenderPass(RenderPassBeginInfo{*pass,*frames[index],Rect2D{{0,0},size}}.setClearValues(clear),
                            SubpassContents::eInline);
        if (layout && !blending) {
            cmd.pushConstants(*layout, ShaderStageFlagBits::eVertex, 0, sizeof(cam), &cam);
            if (splats) vehicle.draw(cmd);
        }
        if (!blending) cmd.bindPipeline(PipelineBindPoint::eGraphics, *pipeline);
        if (splats) {
            source = view.number;
            if (blending) transition->resolve(cmd,view.weight);
            else view.renderer->draw(cmd,view.camera,size,view.vehicle);
            splatCpuMs = std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-begin).count();
        } else {
            if (points) points->draw(cmd);
            else cmd.draw(4, 1 + 34*5, 0, 0);
            vehicle.draw(cmd);
        }
        cmd.endRenderPass();
        const bool capture = snapshot && source>=live->captureIndex;
        if (capture) snapshot->record(cmd,device.getSwapchainImagesKHR(*swapchain)[index]);
        if (timestamps) cmd.writeTimestamp(PipelineStageFlagBits::eBottomOfPipe,*timestamps,1);
        cmd.end();

        const PipelineStageFlags stage = timestamps ? PipelineStageFlagBits::eTopOfPipe
                                                    : PipelineStageFlagBits::eColorAttachmentOutput;
        const Semaphore waits[] = {*acquired,live ? live->ready : Semaphore{}};
        const Semaphore signals[] = {*rendered[index],live ? live->reusable : Semaphore{}};
        const PipelineStageFlags stages[] = {stage,PipelineStageFlagBits::eAllCommands};
        const SubmitInfo submit{waits[1] ? 2u : 1u,waits,stages,1,&cmd,
                                signals[1] ? 2u : 1u,signals};
        device.resetFences(*done);
        if (live && live->profile) mark=LiveTiming::Clock::now();
        queue.submit(submit, *done);
        submitted = true;
        PresentInfoKHR present;
        present.setWaitSemaphores(*rendered[index]).setSwapchains(*swapchain).setImageIndices(index);
        if (live && live->profile) {
            live->timing.submit=LiveTiming::since(mark);
            mark=LiveTiming::Clock::now();
        }
        if (live && source) {
            pacer.beforePresent();
            if (live->profile) {
                live->timing.pacing+=LiveTiming::since(mark);
                mark=LiveTiming::Clock::now();
            }
        }
        const auto status = queue.presentKHR(&present);
        if (live && live->profile) live->timing.present=LiveTiming::since(mark);
        if (status == Result::eErrorOutOfDateKHR || status == Result::eSuboptimalKHR) return false;
        if (status != Result::eSuccess) throw std::runtime_error("Present failed: " + to_string(status));
        if (capture) {
            snapshot->read(device,*done,live->capture);
            snapshot.reset();
            live->capture = nullptr;
        }
        return result == Result::eSuccess;
    }
};
} // namespace

struct OrbitWindow::State {
    std::optional<ndv::PlaybackKey> playback;
    bool toggleMotion = false;
    HWND hwnd = nullptr;
    vk::UniqueSurfaceKHR surface;
    Orbit orbit;
    bool quit = false, resized = false, dragging = false;
    int x = 0, y = 0;

    static LRESULT CALLBACK handle(HWND w, UINT msg, WPARAM key, LPARAM data) {
        auto* self = reinterpret_cast<State*>(GetWindowLongPtrW(w, GWLP_USERDATA));
        if (msg == WM_NCCREATE) {
            self = static_cast<State*>(reinterpret_cast<CREATESTRUCTW*>(data)->lpCreateParams);
            SetWindowLongPtrW(w, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
        }
        if (!self) return DefWindowProcW(w,msg,key,data);
        switch (msg) {
        case WM_CLOSE: self->quit = true; return 0;
        case WM_SIZE: self->resized = true; return 0;
        case WM_KEYDOWN:
            if (key == VK_ESCAPE) self->quit = true;
            if (key == 'R') self->orbit = {};
            if (!(data & (1L << 30))) {
                if (key == VK_LEFT) self->playback = ndv::PlaybackKey::Previous;
                if (key == VK_RIGHT) self->playback = ndv::PlaybackKey::Next;
                if (key == VK_HOME) self->playback = ndv::PlaybackKey::Restart;
                if (key == VK_SPACE) self->playback = ndv::PlaybackKey::Pause;
                if (key == 'M') self->toggleMotion = !self->toggleMotion;
            }
            return 0;
        case WM_LBUTTONDOWN:
            SetCapture(w);
            self->dragging = true;
            self->x = GET_X_LPARAM(data);
            self->y = GET_Y_LPARAM(data);
            return 0;
        case WM_LBUTTONUP:
            if (GetCapture() == w) ReleaseCapture();
            self->dragging = false;
            return 0;
        case WM_CAPTURECHANGED: self->dragging = false; return 0;
        case WM_MOUSEMOVE:
            if (self->dragging && (key & MK_LBUTTON)) {
                const int x = GET_X_LPARAM(data), y = GET_Y_LPARAM(data);
                self->orbit.drag(x-self->x,y-self->y);
                self->x = x;
                self->y = y;
            }
            return 0;
        case WM_MOUSEWHEEL:
            self->orbit.zoom(float(GET_WHEEL_DELTA_WPARAM(key))/WHEEL_DELTA);
            return 0;
        }
        return DefWindowProcW(w,msg,key,data);
    }

    ~State() {
        surface.reset();
        if (hwnd) DestroyWindow(hwnd);
    }

    void pump() {
        MSG message;
        while (PeekMessageW(&message,nullptr,0,0,PM_REMOVE)) {
            if (message.message == WM_QUIT) quit = true;
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }

    void smokeInput(int frame) {
        if (frame == 1) {
            SendMessageW(hwnd,WM_LBUTTONDOWN,MK_LBUTTON,MAKELPARAM(10,10));
            SendMessageW(hwnd,WM_MOUSEMOVE,MK_LBUTTON,MAKELPARAM(210,110));
            SendMessageW(hwnd,WM_LBUTTONUP,0,MAKELPARAM(210,110));
            SendMessageW(hwnd,WM_MOUSEWHEEL,MAKEWPARAM(0,WHEEL_DELTA),0);
            if (std::abs(orbit.yaw-70)>.01 || std::abs(orbit.pitch-62)>.01 ||
                std::abs(orbit.radius-7.92f)>.01) throw std::runtime_error("Orbit input failed");
        }
        if (frame == 3)
            SetWindowPos(hwnd,nullptr,0,0,720,480,SWP_NOMOVE|SWP_NOZORDER|SWP_NOACTIVATE);
        if (frame == 5) {
            SendMessageW(hwnd,WM_KEYDOWN,'R',0);
            if (orbit.yaw != 0 || orbit.pitch != 32 || orbit.radius != 9)
                throw std::runtime_error("Orbit reset failed");
        }
        if (frame >= 6 && frame < 18) orbit.drag(86,0);
        if (frame == 18) SendMessageW(hwnd, WM_KEYDOWN, VK_ESCAPE, 0);
    }
};

OrbitWindow::OrbitWindow(VkInstance instance) : state(std::make_unique<State>()) {
    const auto app = GetModuleHandleW(nullptr);
    WNDCLASSW wc{};
    wc.hInstance = app;
    wc.lpfnWndProc = State::handle;
    wc.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
    wc.lpszClassName = L"NeuralDriveViewOrbit";
    if (!RegisterClassW(&wc) && GetLastError() != ERROR_CLASS_ALREADY_EXISTS)
        throw std::system_error(GetLastError(),std::system_category(),"RegisterClass");
    RECT rect{0,0,960,540};
    AdjustWindowRect(&rect,WS_OVERLAPPEDWINDOW,FALSE);
    state->hwnd = CreateWindowExW(0,wc.lpszClassName,L"NeuralDriveView | Orbit",
        WS_OVERLAPPEDWINDOW,CW_USEDEFAULT,CW_USEDEFAULT,rect.right-rect.left,rect.bottom-rect.top,
        nullptr,nullptr,app,state.get());
    if (!state->hwnd) throw std::system_error(GetLastError(),std::system_category(),"CreateWindow");
    state->surface = vk::Instance(instance).createWin32SurfaceKHRUnique({{},app,state->hwnd});
}

OrbitWindow::~OrbitWindow() = default;

VkSurfaceKHR OrbitWindow::surface() const { return *state->surface; }

void OrbitWindow::run(VkPhysicalDevice physical, VkDevice device, VkQueue queue, uint32_t family,
                      bool test, const ndv::Cloud* points, bool benchmark, ndv::GaussianRenderer* splats,
                      bool withVehicle, ndv::Drive* drive, ndv::Live* live) {
    using Clock = std::chrono::steady_clock;
    auto& w = *state;
    ShowWindow(w.hwnd, test ? SW_SHOWNOACTIVATE : SW_SHOW);
    const vk::PhysicalDevice gpu(physical);
    std::unique_ptr<Display> display;
    int frames = 0, interval = 0;
    auto start = Clock::now();
    const auto driveStart = start;
    DrivePacer pacer;
    unsigned lastSource = 0, transitions = 0;
    auto previous = start, measure = start;
    bool warming = true;
    std::vector<double> intervals, gpuTimes, splatCpuTimes;
    const bool profile=live && live->profile;
    std::vector<LiveTiming> samples;
    bool resized = false;
    std::wstring playbackTitle;
    vk::Extent2D initial{};
    while (!w.quit) {
        w.pump();
        if (w.quit) break;
        if (w.toggleMotion) {
            if (live) live->showMotion = !live->showMotion;
            w.toggleMotion = false;
        }
        if (w.playback) {
            if (live) live->source.command(*w.playback);
            w.playback.reset();
        }
        if (IsIconic(w.hwnd)) {
            if (benchmark) throw std::runtime_error("Benchmark interrupted by minimize");
            WaitMessage();
            start = Clock::now();
            interval = 0;
            continue;
        }
        if (!display || w.resized) {
            const auto caps = gpu.getSurfaceCapabilitiesKHR(*w.surface);
            const auto extent = caps.currentExtent;
            if (!extent.width || !extent.height) {
                WaitMessage();
                continue;
            }
            if (!display) initial = extent;
            if (extent != initial) resized = true;
            display.reset();
            display = std::make_unique<Display>(gpu,device,queue,family,*w.surface,extent,caps,points,
                                                benchmark || profile,splats,withVehicle,drive && drive->smooth(),
                                                live && live->capture);
            w.resized = false;
            if (benchmark) {
                intervals.clear();
                gpuTimes.clear();
                splatCpuTimes.clear();
                measure = Clock::now() + std::chrono::seconds(2);
                warming = true;
            }
        }
        const auto pacingStart=Clock::now();
        if ((drive || live) && !test) pacer.wait();
        if (profile) {
            live->timing={};
            live->timing.pacing=LiveTiming::since(pacingStart);
        }
        if (live && live->rotate)
            w.orbit.yaw = 20.f*std::chrono::duration<float>(Clock::now()-driveStart).count();
        if (benchmark) {
            w.orbit = {};
            w.orbit.yaw = 12.f*std::chrono::duration<float>(Clock::now()-measure).count();
        }
        const double time = test && drive ? frames*drive->duration()/18.
                                         : std::chrono::duration<double>(Clock::now()-driveStart).count();
        if (!display->draw(w.orbit,drive,time,live,pacer)) {
            w.resized = true;
            continue;
        }
        if (profile && live->index) {
            const auto stamp=Clock::now();
            live->timing.gap=std::chrono::duration<double,std::milli>(stamp-previous).count();
            previous=stamp;
            live->timing.source=live->index;
        }
        const bool finished=live && !live->presented();
        if (profile && live->index) samples.push_back(live->timing);
        if (finished) break;
        ++interval;
        if (lastSource && lastSource != display->source) ++transitions;
        lastSource = display->source;
        const auto now = Clock::now();
        if (benchmark && now >= measure) {
            if (warming) {
                warming = false;
                transitions = 0;
                measure = now;
            } else {
                intervals.push_back(std::chrono::duration<double,std::milli>(now-previous).count());
                gpuTimes.push_back(display->gpuMs);
                if (splats) splatCpuTimes.push_back(display->splatCpuMs);
            }
            previous = now;
            const double seconds = std::chrono::duration<double>(now-measure).count();
            if (seconds >= 30.) {
                auto stats = [](const char* name, std::vector<double>& values) {
                    std::sort(values.begin(),values.end());
                    std::cout << name << " ms p50=" << values[values.size()/2]
                              << " p95=" << values[(values.size()*95-1)/100] << '\n';
                };
                std::cout << "Orbit " << seconds << " s, " << intervals.size()
                          << " intervals, " << intervals.size()/seconds << " FPS\n";
                stats("Present interval",intervals);
                stats("GPU render",gpuTimes);
                if (drive) {
                    std::cout << "Drive keyframe transitions=" << transitions
                              << " intervals over 33.33ms="
                              << std::count_if(intervals.begin(),intervals.end(),[](double v){return v>1000./30.;})
                              << " max_ms=" << intervals.back() << '\n';
                }
                if (splats) stats("CPU splat sort, index upload and draw recording",splatCpuTimes);
                return;
            }
        }
        const double elapsed = std::chrono::duration<double>(now-start).count();
        auto label = live ? live->source.title() : std::wstring{};
        if (live && live->showMotion) label += L"  |  Motion (M)";
        if (!label.empty() && label != playbackTitle) {
            playbackTitle = label;
            SetWindowTextW(w.hwnd,label.c_str());
        } else if (label.empty() && elapsed >= .5) {
            std::wostringstream title;
            title << (splats ? L"NeuralDriveView  |  Gaussian  |  " : L"NeuralDriveView  |  ") << std::fixed << std::setprecision(1)
                  << interval/elapsed << L" FPS  |  yaw " << w.orbit.yaw
                  << L"  pitch " << w.orbit.pitch << L"  radius " << w.orbit.radius
                  << L" m  |  R reset  Esc exit";
            if (drive) title << L"  |  keyframe " << display->source;
            if (live) title << L"  |  live #" << display->source;
            SetWindowTextW(w.hwnd,title.str().c_str());
            start = now;
            interval = 0;
        }
        if (test) w.smokeInput(++frames);
    }
    // Defer trace output so console I/O cannot inflate frame intervals.
    if (samples.size()>1) {
        std::cout << "NDV,source,gap,pacing,fence,acquire,poll,cudaHost,generate,handoff,sort,submit,present,previousGpu,signal,reuseHost\n";
        for (size_t i=1;i<samples.size();++i) {
            const auto& s=samples[i];
            std::cout << "NDV," << s.source << ',' << s.gap << ',' << s.pacing << ',' << s.fence << ','
                      << s.acquire << ',' << s.poll << ',' << s.cudaHost << ',' << s.generate << ','
                      << s.handoff << ',' << s.sort << ',' << s.submit << ',' << s.present << ','
                      << s.previousGpu << ',' << s.signal << ',' << s.reuseHost << '\n';
        }
        std::cout.flush();
    }
    if (benchmark) throw std::runtime_error("Benchmark interrupted");
    if (test) {
        if (drive && !transitions) throw std::runtime_error("No drive scene change");
        if (frames != 18 || !resized) throw std::runtime_error("Orbit test incomplete");
        std::cout << "PASS: 18 presents, drag, wheel, resize, reset and exit\n";
    }
}
