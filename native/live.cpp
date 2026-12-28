#include "live.h"
#include "interop.h"
#include "live_cuda.h"
#include <cstring>
#include <cstdio>

namespace ndv {
namespace {
struct Slot {
    SharedGaussians storage;
    GaussianRenderer renderer;
    Slot(PhysicalDevice gpu, Device device, uint32_t family)
        : storage(gpu,device,family,LiveCuda::capacity),
          renderer(gpu,device,storage.buffer(),LiveCuda::capacity) {
        renderer.setOrderedCount(0);
    }
};

class Playback final : public Live {
    Queue graphics;
    Slot a, b;
    LiveCuda cuda;
    Slot* current = nullptr;
    Gaussian* writable = nullptr;
    Slot& nextSlot() { return current==&a ? b : a; }
    void queueReuse() {
        if (profile) checkCuda(cudaEventRecord(cuda.waiting,cuda.stream),"reuse start");
        writable=nextSlot().storage.beginWrite(cuda.stream);
        if (profile) checkCuda(cudaEventRecord(cuda.acquired,cuda.stream),"reuse end");
    }
    Camera previous{};
    bool highlighted = false;
    const bool traceMotion = GetEnvironmentVariableW(L"NDV_MOTION",nullptr,0)>0;
    const bool traceTransition = GetEnvironmentVariableW(L"NDV_TRANSITION",nullptr,0)>0;
    LiveTiming::Clock::time_point received{};
    bool eof = false;

public:
    Playback(PhysicalDevice gpu, Device device, Queue queue, uint32_t family, LiveSource& cb)
        : Live(cb), graphics(queue), a(gpu,device,family), b(gpu,device,family),
          cuda(GetEnvironmentVariableW(L"NDV_PROFILE",nullptr,0)>0) {
        profile = cuda.start!=nullptr;
        showMotion = traceMotion;
        rotate = cb.rotate != 0;
        cuda.stabilizeBackground=cb.stabilizeBackground;
        cuda.refineDistance=cb.refineDistance;
        captureIndex = cb.captureIndex;
        capture = cb.capture;
        const auto pool = device.createCommandPoolUnique({{},family});
        const auto cmd = device.allocateCommandBuffers({*pool,CommandBufferLevel::ePrimary,1}).front();
        cmd.begin(CommandBufferBeginInfo{CommandBufferUsageFlagBits::eOneTimeSubmit});
        a.storage.release(cmd,true);
        b.storage.release(cmd,true);
        cmd.end();
        const std::array<Semaphore,2> signals{a.storage.reusable(),b.storage.reusable()};
        graphics.submit(SubmitInfo{}.setCommandBuffers(cmd).setSignalSemaphores(signals));
        graphics.waitIdle();
    }

    ~Playback() override { (void)vkQueueWaitIdle(graphics); }

    GaussianRenderer* first() override { return &a.renderer; }

    GaussianRenderer* prepare(CommandBuffer cmd, const Camera& camera) override {
        ready = nullptr;
        reusable = nullptr;
        LiveInput input{};
        const auto begin=LiveTiming::Clock::now();
        const auto result = source.poll(input);
        timing.poll=LiveTiming::since(begin);
        const auto prepareStart=LiveTiming::Clock::now();
        eof = result == PollResult::End;
        if (result == PollResult::Reset) {
            index = 0;
            // Retain slot ownership until the next CUDA/Vulkan handoff.
            if (current) current->renderer.setOrderedCount(0);
        }
        const bool updated = result == PollResult::Frame;
        if (updated) {
            if (!input.depth || !input.rgb || input.index<=index ||
                (!index && (input.previousIndex || input.historyCount)))
                throw std::runtime_error("Invalid or out-of-order depth input");
            if (profile) checkCuda(cudaEventRecord(cuda.start,cuda.stream),"generate start");
            cuda.generate(input,source.groundFill,source.edgeFill,source.motionShape);
            index = input.index;
            received = prepareStart;
        } else if (!index || (!cuda.inTransition() && highlighted==showMotion &&
                              !std::memcmp(&previous,&camera,sizeof(Camera)))) {
            return current ? &current->renderer : first();
        }
        auto* next = &nextSlot();
        LiveView view;
        static_assert(sizeof(view)==sizeof(camera));
        std::memcpy(&view,&camera,sizeof(view));
        if (profile && updated) checkCuda(cudaEventRecord(cuda.generated,cuda.stream),"generate end");
        if (!writable) queueReuse(); // Startup or swapchain recreation after a failed present.
        // Continue even with a stationary Orbit until the exact final scene
        // has replaced the last intermediate frame. Pause settles immediately.
        const bool pending = cuda.inTransition();
        const bool animate = (updated || pending) && source.transition && !source.isPaused() &&
                             !(capture && index>=captureIndex);
        const float age = animate ? std::chrono::duration<float>(prepareStart-received).count() : -1.f;
        const unsigned visible = cuda.orderForVulkan(view,writable,showMotion,age);
        if (traceTransition && (updated || pending))
            std::fprintf(stderr,"Transition frame=%u input=%d active=%d static=%u\n",
                         index,int(updated),int(cuda.inTransition()),cuda.fused());
        highlighted = showMotion;
        if (updated && traceMotion) {
            const auto& s = cuda.statistics();
            std::fprintf(stderr,"Motion frame=%u candidates=%u tracked=%u longest=%u excluded=%u recovered=%u shaped=%u\n",
                         index,s.candidates,s.tracked,s.longest,s.excluded,s.recovered,s.shaped);
        }
        writable=nullptr;
        timing.cudaHost=LiveTiming::since(prepareStart);
        if (profile) {
            if (updated) checkCuda(cudaEventElapsedTime(&timing.generate,cuda.start,cuda.generated),"generate ms");
            checkCuda(cudaEventElapsedTime(&timing.handoff,cuda.waiting,cuda.acquired),"handoff ms");
        }
        next->renderer.setOrderedCount(visible);
        const auto signalStart=LiveTiming::Clock::now();
        next->storage.endWrite(cuda.stream);
        timing.signal=LiveTiming::since(signalStart);
        if (current) {
            current->storage.release(cmd);
            reusable = current->storage.reusable();
        }
        next->storage.acquire(cmd);
        ready = next->storage.ready();
        current = next;
        previous = camera;
        return &current->renderer;
    }

    bool presented() override {
        // Read profiling timestamps after submission, never hold up the
        // external signal just to measure the remaining sort and gather.
        if (profile && ready) {
            checkCuda(cudaEventSynchronize(cuda.ordered),"profile order completion");
            checkCuda(cudaEventElapsedTime(&timing.sort,cuda.ordering,cuda.ordered),"order ms");
        }
        if (index) source.presented(index,static_cast<unsigned>(current->renderer.submittedCount()),
                                    cuda.fused(),cuda.adjusted(),cuda.scale());
        // The release is submitted. Queue its wait during the frame limiter's
        // idle time. Never wait twice on the same binary semaphore.
        if (current && !eof && !writable) {
            const auto begin=LiveTiming::Clock::now();
            queueReuse();
            if (profile) timing.reuseHost=LiveTiming::since(begin);
        }
        return !eof;
    }
};
} // namespace

std::unique_ptr<Live> createLive(PhysicalDevice gpu, Device device, Queue queue, uint32_t family,
                                 LiveSource& callbacks) {
    int ordinal = -1;
    checkCuda(cudaGetDevice(&ordinal),"cudaGetDevice");
    if (ordinal != callbacks.device) throw std::runtime_error("Depth inference and Vulkan GPU mismatch");
    return std::make_unique<Playback>(gpu,device,queue,family,callbacks);
}
} // namespace ndv
