#pragma once
#include "raster.h"
#include <cstring>

namespace ndv {
// One-time transfer for immutable scene data, never called during a draw.
inline void upload(PhysicalDevice gpu, Device device, Queue queue, uint32_t family,
                   const void* src, DeviceSize bytes, BufferUsageFlags usage,
                   PipelineStageFlags stage, AccessFlags access,
                   UniqueDeviceMemory& memory, UniqueBuffer& buffer) {
    UniqueDeviceMemory stagingMemory;
    const auto staging = device.createBufferUnique({{},bytes,BufferUsageFlagBits::eTransferSrc});
    stagingMemory = allocate(gpu,device,device.getBufferMemoryRequirements(*staging),
        MemoryPropertyFlagBits::eHostVisible | MemoryPropertyFlagBits::eHostCoherent);
    device.bindBufferMemory(*staging,*stagingMemory,0);
    std::memcpy(device.mapMemory(*stagingMemory,0,bytes),src,bytes);
    device.unmapMemory(*stagingMemory);
    buffer = device.createBufferUnique({{},bytes,
        BufferUsageFlagBits::eTransferDst | usage});
    memory = allocate(gpu,device,device.getBufferMemoryRequirements(*buffer),MemoryPropertyFlagBits::eDeviceLocal);
    device.bindBufferMemory(*buffer,*memory,0);
    const auto pool = device.createCommandPoolUnique({CommandPoolCreateFlagBits::eTransient,family});
    const auto cmd = device.allocateCommandBuffers({*pool,CommandBufferLevel::ePrimary,1}).front();
    cmd.begin(CommandBufferBeginInfo{CommandBufferUsageFlagBits::eOneTimeSubmit});
    cmd.copyBuffer(*staging,*buffer,BufferCopy{0,0,bytes});
    const MemoryBarrier ready{AccessFlagBits::eTransferWrite,access};
    cmd.pipelineBarrier(PipelineStageFlagBits::eTransfer,stage,{},ready,{},{});
    cmd.end();
    queue.submit(SubmitInfo{}.setCommandBuffers(cmd));
    queue.waitIdle();
}
} // namespace ndv
