#include "live_exchange.h"

namespace ndv {
LiveExchange::LiveExchange(PhysicalDevice gpu, Device device, Queue graphics, uint32_t family)
    : a(gpu,device,family), b(gpu,device,family) {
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

Gaussian* LiveExchange::beginWrite(LiveCuda& cuda) {
    // Consume each binary semaphore once, including across idle frames.
    if (!writable) {
        if (cuda.waiting) checkCuda(cudaEventRecord(cuda.waiting,cuda.stream),"reuse start");
        writable=nextSlot().storage.beginWrite(cuda.stream);
        if (cuda.waiting) checkCuda(cudaEventRecord(cuda.acquired,cuda.stream),"reuse end");
    }
    return writable;
}

LiveFrame LiveExchange::publish(CommandBuffer cmd, LiveCuda& cuda, unsigned visible, LiveTiming& timing) {
    auto* next=&nextSlot();
    LiveFrame frame{&next->renderer};
    next->renderer.setOrderedCount(visible);
    const auto signalStart=LiveTiming::Clock::now();
    next->storage.endWrite(cuda.stream);
    timing.signal=LiveTiming::since(signalStart);
    if (current) {
        current->storage.release(cmd);
        frame.reusable = current->storage.reusable();
    }
    next->storage.acquire(cmd);
    frame.ready = next->storage.ready();
    current = next;
    writable=nullptr;
    return frame;
}

void LiveExchange::prefetch(LiveCuda& cuda, LiveTiming& timing) {
    // Only queue the next wait after the release has been submitted.
    if (!current || writable) return;
    const auto begin=LiveTiming::Clock::now();
    beginWrite(cuda);
    if (cuda.waiting) timing.reuseHost=LiveTiming::since(begin);
}
} // namespace ndv
