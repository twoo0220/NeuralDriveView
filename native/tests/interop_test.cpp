#include "interop.h"
#include "gaussian_renderer.h"
#include <iostream>

namespace ndv {
cudaError_t writePattern(Gaussian* scene, unsigned frame, cudaStream_t stream);

namespace {
constexpr uint32_t count = 256*256;
constexpr Extent2D size{512,512};
constexpr Format format = Format::eR8G8B8A8Unorm;
constexpr DeviceSize outputBytes = size.width*size.height*4;
constexpr unsigned frames = 120;

struct Slot {
    SharedGaussians shared;
    GaussianRenderer renderer;
    Attachment color, depth;
    UniqueFramebuffer framebuffer;
    UniqueDeviceMemory memory;
    UniqueBuffer readback;
    UniqueFence done;
    CommandBuffer cmd;

    Slot(PhysicalDevice gpu, Device device, uint32_t family, RenderPass pass, CommandBuffer command)
        : shared(gpu,device,family,count), renderer(gpu,device,shared.buffer(),count),
          color(gpu,device,format,ImageAspectFlagBits::eColor,size),
          depth(gpu,device,depthFormat,ImageAspectFlagBits::eDepth,size), cmd(command) {
        const ImageView views[] = {*color.view,*depth.view};
        framebuffer = device.createFramebufferUnique({{},pass,2,views,size.width,size.height,1});
        readback = device.createBufferUnique({{},outputBytes,BufferUsageFlagBits::eTransferDst});
        memory = allocate(gpu,device,device.getBufferMemoryRequirements(*readback),
                          MemoryPropertyFlagBits::eHostVisible | MemoryPropertyFlagBits::eHostCoherent);
        device.bindBufferMemory(*readback,*memory,0);
        done = device.createFenceUnique({});
    }

    void record(RenderPass pass, Pipeline pipeline) {
        const Camera cam{{0,0,0,0},{1,0,0,0},{0,1,0,0},{0,0,1,0},{1,1,.1f,10.f}};
        const std::array<ClearValue,2> clear{ClearColorValue{std::array<float,4>{}},
                                              ClearDepthStencilValue{1.f,0}};
        cmd.begin(CommandBufferBeginInfo{});
        shared.acquire(cmd);
        cmd.beginRenderPass(RenderPassBeginInfo{pass,*framebuffer,Rect2D{{0,0},size}}.setClearValues(clear),
                            SubpassContents::eInline);
        cmd.bindPipeline(PipelineBindPoint::eGraphics,pipeline);
        renderer.draw(cmd,cam,size);
        cmd.endRenderPass();
        shared.release(cmd);
        // Only the test reads pixels back. Gaussian data stays on the GPU.
        const BufferImageCopy copy{0,0,0,{ImageAspectFlagBits::eColor,0,0,1},{},{size.width,size.height,1}};
        cmd.copyImageToBuffer(*color.image,ImageLayout::eTransferSrcOptimal,*readback,copy);
        const MemoryBarrier host{AccessFlagBits::eTransferWrite,AccessFlagBits::eHostRead};
        cmd.pipelineBarrier(PipelineStageFlagBits::eTransfer,PipelineStageFlagBits::eHost,{},host,{},{});
        cmd.end();
    }

    void submit(Queue queue) {
        const PipelineStageFlags stage = PipelineStageFlagBits::eAllCommands;
        const auto ready = shared.ready(), consumed = shared.reusable();
        queue.submit(SubmitInfo{}.setWaitSemaphores(ready).setWaitDstStageMask(stage)
                     .setCommandBuffers(cmd).setSignalSemaphores(consumed),*done);
    }

    void verify(Device device, unsigned frame) {
        if (device.waitForFences(*done,true,5'000'000'000ull) != Result::eSuccess)
            throw std::runtime_error("Interop fence timeout");
        device.resetFences(*done);
        const auto* data = static_cast<const uint8_t*>(device.mapMemory(*memory,0,outputBytes));
        for (unsigned y=0; y<256; ++y) {
            for (unsigned x=0; x<256; ++x) {
                const auto* p = data + 4*(2*y*size.width+2*x);
                if (p[0]!=frame || p[1]!=((x+frame)&255u) || p[2]!=(y^frame) || p[3]!=255) {
                    const auto observed = p[0];
                    device.unmapMemory(*memory);
                    throw std::runtime_error("Interop mismatch at frame "+std::to_string(frame)+
                        ", x="+std::to_string(x)+", y="+std::to_string(y)+
                        ", observed frame="+std::to_string(observed));
                }
            }
        }
        device.unmapMemory(*memory);
    }
};
} // namespace

void verifyInterop(PhysicalDevice gpu, Device device, Queue queue, uint32_t family) {
    const auto pass = makePass(device,format);
    const auto pool = device.createCommandPoolUnique({{},family});
    const auto commands = device.allocateCommandBuffers({*pool,CommandBufferLevel::ePrimary,3});
    Slot a(gpu,device,family,*pass,commands[1]), b(gpu,device,family,*pass,commands[2]);
    const auto pipeline = a.renderer.pipeline(*pass,size);
    for (auto* slot : {&a,&b}) slot->record(*pass,*pipeline);
    const auto init = commands[0];
    init.begin(CommandBufferBeginInfo{CommandBufferUsageFlagBits::eOneTimeSubmit});
    a.shared.release(init,true);
    b.shared.release(init,true);
    init.end();
    const std::array<Semaphore,2> signals{a.shared.reusable(),b.shared.reusable()};
    cudaStream_t stream{};
    checkCuda(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"cudaStreamCreateWithFlags");
    try {
        queue.submit(SubmitInfo{}.setCommandBuffers(init).setSignalSemaphores(signals));
        for (unsigned frame=0; frame<frames; ++frame) {
            Slot& slot = frame%2 ? b : a;
            // Enqueue the next write BEFORE the host checks the previous
            // readback. Only the imported semaphore guards GPU buffer reuse.
            auto* dst = slot.shared.beginWrite(stream);
            checkCuda(writePattern(dst,frame,stream),"Gaussian pattern kernel");
            slot.shared.endWrite(stream);
            if (frame >= 2) slot.verify(device,frame-2);
            slot.submit(queue);
        }
        a.verify(device,frames-2);
        b.verify(device,frames-1);
        checkCuda(cudaStreamSynchronize(stream),"cudaStreamSynchronize");
    } catch (...) {
        cudaStreamSynchronize(stream);
        cudaStreamDestroy(stream);
        (void)vkQueueWaitIdle(queue);
        throw;
    }
    checkCuda(cudaStreamDestroy(stream),"cudaStreamDestroy");
    std::cout << "PASS: CUDA -> Vulkan Gaussian draw, 2 x " << count*sizeof(Gaussian)
              << " bytes, " << frames << " frames, " << frames*count << " matching centres\n";
}
} // namespace ndv
