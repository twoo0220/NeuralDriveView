#pragma once
#include "raster.h"

namespace ndv {
// Optional one-frame diagnostic. No transfer usage or readback in normal runs.
class Snapshot {
    UniqueDeviceMemory memory;
    UniqueBuffer pixels;
    DeviceSize bytes;
    Extent2D size;
    bool bgra;
public:
    Snapshot(PhysicalDevice gpu, Device dev, Extent2D extent, Format format)
        : bytes(DeviceSize(extent.width)*extent.height*4), size(extent),
          bgra(format==Format::eB8G8R8A8Srgb) {
        if (!bgra && format!=Format::eR8G8B8A8Srgb) throw std::runtime_error("Snapshot needs sRGB RGBA8 or BGRA8");
        pixels=dev.createBufferUnique({{},bytes,BufferUsageFlagBits::eTransferDst});
        memory=allocate(gpu,dev,dev.getBufferMemoryRequirements(*pixels),
                        MemoryPropertyFlagBits::eHostVisible|MemoryPropertyFlagBits::eHostCoherent);
        dev.bindBufferMemory(*pixels,*memory,0);
    }

    void record(CommandBuffer cmd, Image image) const {
        ImageMemoryBarrier barrier{AccessFlagBits::eColorAttachmentWrite,AccessFlagBits::eTransferRead,
            ImageLayout::ePresentSrcKHR,ImageLayout::eTransferSrcOptimal,VK_QUEUE_FAMILY_IGNORED,
            VK_QUEUE_FAMILY_IGNORED,image,{ImageAspectFlagBits::eColor,0,1,0,1}};
        cmd.pipelineBarrier(PipelineStageFlagBits::eColorAttachmentOutput,PipelineStageFlagBits::eTransfer,
                            {},{},{},barrier);
        const BufferImageCopy copy{0,0,0,{ImageAspectFlagBits::eColor,0,0,1},{},{size.width,size.height,1}};
        cmd.copyImageToBuffer(image,ImageLayout::eTransferSrcOptimal,*pixels,copy);
        barrier.setOldLayout(ImageLayout::eTransferSrcOptimal).setNewLayout(ImageLayout::ePresentSrcKHR)
               .setSrcAccessMask(AccessFlagBits::eTransferRead).setDstAccessMask({});
        const MemoryBarrier host{AccessFlagBits::eTransferWrite,AccessFlagBits::eHostRead};
        cmd.pipelineBarrier(PipelineStageFlagBits::eTransfer,
                            PipelineStageFlagBits::eBottomOfPipe|PipelineStageFlagBits::eHost,{},host,{},barrier);
    }

    template<class Callback>
    void read(Device device,Fence fence,Callback save) const {
        if (device.waitForFences(fence,true,UINT64_MAX)!=Result::eSuccess)
            throw std::runtime_error("Snapshot fence wait failed");
        const auto data=device.mapMemory(*memory,0,bytes);
        const int status=save(data,size.width,size.height,bgra);
        device.unmapMemory(*memory);
        if (status!=0) throw std::runtime_error("Snapshot failed");
    }
};
} // namespace ndv
