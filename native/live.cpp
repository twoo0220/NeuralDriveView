#include "live.h"
#include "live_exchange.h"
#include <algorithm>
#include <cstring>
#include <cstdio>

namespace ndv {
namespace {
class Playback final : public Live {
    Queue graphics;
    // Drain the CUDA stream before destroying the imported buffers.
    LiveExchange exchange;
    LiveCuda cuda;
    bool reordered=false;
    Camera previous{};
    Extent2D previousExtent{};
    bool highlighted = false;
    const bool traceMotion = GetEnvironmentVariableW(L"NDV_MOTION",nullptr,0)>0;
    const bool traceTransition = GetEnvironmentVariableW(L"NDV_TRANSITION",nullptr,0)>0;
    LiveTiming::Clock::time_point received{}, enqueued{};
    bool eof = false, updated = false;

public:
    Playback(PhysicalDevice gpu, Device device, Queue queue, uint32_t family, LiveSource& cb)
        : Live(cb), graphics(queue), exchange(gpu,device,queue,family),
          cuda(GetEnvironmentVariableW(L"NDV_PROFILE",nullptr,0)>0) {
        profile = cuda.start!=nullptr;
        showMotion = traceMotion;
        rotate = cb.rotate;
        cuda.options=cb.options;
        captureIndex = cb.captureIndex;
        capture = cb.capture;
    }

    ~Playback() override { (void)vkQueueWaitIdle(graphics); }

    GaussianRenderer* first() override { return &exchange.renderer(); }

    void stage() override {
        LiveInput input{};
        const auto begin=LiveTiming::Clock::now();
        const auto result = source.poll(input);
        timing.poll=LiveTiming::since(begin);
        const auto prepareStart=LiveTiming::Clock::now();
        eof = result == PollResult::End;
        if (result == PollResult::Reset) {
            index = 0;
            // Retain slot ownership until the next CUDA/Vulkan handoff.
            exchange.renderer().setOrderedCount(0);
        }
        updated = result == PollResult::Frame;
        if (updated) {
            if (!input.depth || !input.rgb || input.index<=index ||
                (!index && (input.previousIndex || input.historyCount)))
                throw std::runtime_error("Invalid or out-of-order depth input");
            if (profile) checkCuda(cudaEventRecord(cuda.start,cuda.stream),"generate start");
            cuda.generate(input,source.groundFill,source.edgeFill,source.motionShape);
            if (profile) checkCuda(cudaEventRecord(cuda.generated,cuda.stream),"generate end");
            index = input.index;
        }
        enqueued=LiveTiming::Clock::now();
        timing.cudaHost=std::chrono::duration<double,std::milli>(enqueued-prepareStart).count();
    }

    LiveFrame prepare(CommandBuffer cmd, const Camera& camera, Extent2D extent) override {
        reordered=false;
        const auto prepareStart=LiveTiming::Clock::now();
        if (updated) {
            // Start the visual transition at the first draw, even if generation
            // was submitted earlier during the display interval.
            received=prepareStart;
            if (profile) timing.generationLead=LiveTiming::since(enqueued);
        } else if (!index || (!cuda.inTransition() && highlighted==showMotion && previousExtent==extent &&
                              !std::memcmp(&previous,&camera,sizeof(Camera)))) {
            return {&exchange.renderer()};
        }
        LiveView view;
        static_assert(offsetof(LiveView,padding)==sizeof(camera));
        std::memcpy(&view,&camera,sizeof(camera));
        // Two pixels cover the shader's 1.5-pixel filter and raster rounding.
        view.padding=4.f/float((std::min)(extent.width,extent.height));
        auto* writable=exchange.beginWrite(cuda);
        // Continue even with a stationary Orbit until the exact final scene
        // has replaced the last intermediate frame. Pause settles immediately.
        const bool pending = cuda.inTransition();
        const bool animate = (updated || pending) && source.transition && !source.isPaused() &&
                             !(capture && index>=captureIndex);
        const float age = animate ? std::chrono::duration<float>(prepareStart-received).count() : -1.f;
        const unsigned visible = cuda.orderForVulkan(view,writable,showMotion,age);
        timing.visible=visible;
        if (traceTransition && (updated || pending))
            std::fprintf(stderr,"Transition frame=%u input=%d active=%d static=%u\n",
                         index,int(updated),int(cuda.inTransition()),cuda.fused());
        highlighted = showMotion;
        if (updated && traceMotion) {
            const auto& s = cuda.statistics();
            std::fprintf(stderr,"Motion frame=%u candidates=%u tracked=%u longest=%u excluded=%u recovered=%u shaped=%u repaired=%u joined=%u retimed=%u strips=%u\n",
                         index,s.candidates,s.tracked,s.longest,s.excluded,s.recovered,s.shaped,s.repaired,s.joined,s.retimed,s.strips);
        }
        timing.cudaHost+=LiveTiming::since(prepareStart);
        if (profile) {
            if (updated) checkCuda(cudaEventElapsedTime(&timing.generate,cuda.start,cuda.generated),"generate ms");
            checkCuda(cudaEventElapsedTime(&timing.handoff,cuda.waiting,cuda.acquired),"handoff ms");
        }
        const auto frame=exchange.publish(cmd,cuda,visible,timing);
        reordered=true;
        previous = camera;
        previousExtent = extent;
        return frame;
    }

    bool presented() override {
        // Read profiling timestamps after submission, never hold up the
        // external signal just to measure the remaining sort and gather.
        if (profile && reordered) {
            checkCuda(cudaEventSynchronize(cuda.ordered),"profile order completion");
            checkCuda(cudaEventElapsedTime(&timing.sort,cuda.ordering,cuda.ordered),"order ms");
        }
        if (index) source.presented(index,static_cast<unsigned>(exchange.renderer().submittedCount()),
                                    cuda.fused(),cuda.adjusted(),cuda.scale());
        if (!eof) exchange.prefetch(cuda,timing);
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
