#include "interop.h"
#include <algorithm>
#include <cstring>
#include <iostream>

namespace ndv {
namespace {
constexpr auto memoryType = ExternalMemoryHandleTypeFlagBits::eOpaqueWin32;
constexpr auto semaphoreType = ExternalSemaphoreHandleTypeFlagBits::eOpaqueWin32;
constexpr auto usage = BufferUsageFlagBits::eStorageBuffer;

// CUDA does not take ownership of NT handles. Close the exported handle
// after import, including when the import throws.
struct ExportHandle {
    HANDLE value = nullptr;
    ~ExportHandle() { if (value) CloseHandle(value); }
};

template<class T>
T entry(Device device, const char* name) {
    const auto function = vkGetDeviceProcAddr(device,name);
    if (!function) throw std::runtime_error(std::string("Missing Vulkan function ")+name);
    return reinterpret_cast<T>(function);
}

void importSemaphore(Device device, Semaphore semaphore, cudaExternalSemaphore_t& target) {
    const SemaphoreGetWin32HandleInfoKHR info{semaphore,semaphoreType};
    ExportHandle handle;
    const auto get = entry<PFN_vkGetSemaphoreWin32HandleKHR>(device,"vkGetSemaphoreWin32HandleKHR");
    if (get(device,&static_cast<const VkSemaphoreGetWin32HandleInfoKHR&>(info),&handle.value) != VK_SUCCESS)
        throw std::runtime_error("Vulkan semaphore export failed");
    cudaExternalSemaphoreHandleDesc desc{};
    desc.type = cudaExternalSemaphoreHandleTypeOpaqueWin32;
    desc.handle.win32.handle = handle.value;
    checkCuda(cudaImportExternalSemaphore(&target,&desc),"cudaImportExternalSemaphore");
}
} // namespace

void checkCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation)+": "+cudaGetErrorString(status));
}

void selectInteropDevice(PhysicalDevice gpu) {
    const auto props = gpu.getProperties();
    if (props.vendorID != 0x10de || props.apiVersion < VK_API_VERSION_1_1)
        throw std::runtime_error("CUDA interop needs an NVIDIA GPU with Vulkan 1.1 or newer");
    const auto extensions = gpu.enumerateDeviceExtensionProperties();
    for (const auto name : interopExtensions) {
        if (std::none_of(extensions.begin(),extensions.end(),[&](const auto& ext) {
            return std::strcmp(ext.extensionName.data(),name) == 0;
        })) throw std::runtime_error(std::string("Missing Vulkan extension ")+name);
    }
    const auto external = gpu.getExternalBufferProperties({{},usage,memoryType}).externalMemoryProperties;
    const auto semaphore = gpu.getExternalSemaphoreProperties(PhysicalDeviceExternalSemaphoreInfo{semaphoreType});
    if (!(external.externalMemoryFeatures & ExternalMemoryFeatureFlagBits::eExportable) ||
        !(semaphore.externalSemaphoreFeatures & ExternalSemaphoreFeatureFlagBits::eExportable))
        throw std::runtime_error("Opaque Win32 storage buffer or binary semaphore export unavailable");

    const auto chain = gpu.getProperties2<PhysicalDeviceProperties2,PhysicalDeviceIDProperties>();
    const auto& uuid = chain.get<PhysicalDeviceIDProperties>().deviceUUID;
    int count = 0;
    checkCuda(cudaGetDeviceCount(&count),"cudaGetDeviceCount");
    for (int i=0; i<count; ++i) {
        cudaDeviceProp candidate{};
        checkCuda(cudaGetDeviceProperties(&candidate,i),"cudaGetDeviceProperties");
        if (std::memcmp(candidate.uuid.bytes,uuid.data(),VK_UUID_SIZE) != 0) continue;
        checkCuda(cudaSetDevice(i),"cudaSetDevice");
        std::cout << "CUDA " << i << " " << candidate.name
                  << ": Vulkan UUID match, OPAQUE_WIN32 buffer and semaphore export supported\n";
        return;
    }
    throw std::runtime_error("No visible CUDA device matches the Vulkan device UUID");
}

SharedGaussians::SharedGaussians(PhysicalDevice gpu, Device device, uint32_t queueFamily, uint32_t count)
    : family(queueFamily) {
    const DeviceSize bytes = DeviceSize(count)*sizeof(Gaussian);
    if (!count || bytes > gpu.getProperties().limits.maxStorageBufferRange)
        throw std::invalid_argument("Invalid shared Gaussian capacity");
    const ExternalMemoryBufferCreateInfo bufferExport{memoryType};
    storage = device.createBufferUnique(BufferCreateInfo{{},bytes,usage}.setPNext(&bufferExport));
    const auto req = device.getBufferMemoryRequirements(*storage);
    const auto properties = gpu.getMemoryProperties();
    uint32_t type = 0;
    for (; type<properties.memoryTypeCount; ++type)
        if ((req.memoryTypeBits & (1u<<type)) &&
            (properties.memoryTypes[type].propertyFlags & MemoryPropertyFlagBits::eDeviceLocal)) break;
    if (type == properties.memoryTypeCount) throw std::runtime_error("No device-local external memory");
    // Allocate the Vulkan requirement (including any padding), then expose
    // just the logical buffer range to the CUDA producer.
    const MemoryDedicatedAllocateInfo dedicated{nullptr,*storage};
    const ExportMemoryAllocateInfo exportInfo{memoryType,&dedicated};
    memory = device.allocateMemoryUnique(MemoryAllocateInfo{req.size,type,&exportInfo});
    device.bindBufferMemory(*storage,*memory,0);
    const ExportSemaphoreCreateInfo semExport{semaphoreType};
    const auto semInfo = SemaphoreCreateInfo{}.setPNext(&semExport);
    written = device.createSemaphoreUnique(semInfo);
    consumed = device.createSemaphoreUnique(semInfo);
    try {
        const MemoryGetWin32HandleInfoKHR info{*memory,memoryType};
        ExportHandle handle;
        const auto get = entry<PFN_vkGetMemoryWin32HandleKHR>(device,"vkGetMemoryWin32HandleKHR");
        if (get(device,&static_cast<const VkMemoryGetWin32HandleInfoKHR&>(info),&handle.value) != VK_SUCCESS)
            throw std::runtime_error("Vulkan memory export failed");
        cudaExternalMemoryHandleDesc desc{};
        desc.type = cudaExternalMemoryHandleTypeOpaqueWin32;
        desc.handle.win32.handle = handle.value;
        desc.size = req.size;
        desc.flags = cudaExternalMemoryDedicated;
        checkCuda(cudaImportExternalMemory(&imported,&desc),"cudaImportExternalMemory");
        cudaExternalMemoryBufferDesc range{};
        range.size = bytes;
        checkCuda(cudaExternalMemoryGetMappedBuffer(&pointer,imported,&range),"cudaExternalMemoryGetMappedBuffer");
        importSemaphore(device,*written,cudaWritten);
        importSemaphore(device,*consumed,cudaConsumed);
    } catch (...) {
        resetCuda();
        throw;
    }
}

void SharedGaussians::resetCuda() noexcept {
    if (cudaConsumed) cudaDestroyExternalSemaphore(cudaConsumed);
    if (cudaWritten) cudaDestroyExternalSemaphore(cudaWritten);
    if (pointer) cudaFree(pointer);
    if (imported) cudaDestroyExternalMemory(imported);
}

SharedGaussians::~SharedGaussians() { resetCuda(); }

Gaussian* SharedGaussians::beginWrite(cudaStream_t stream) const {
    const cudaExternalSemaphoreWaitParams wait{};
    checkCuda(cudaWaitExternalSemaphoresAsync(&cudaConsumed,&wait,1,stream),"CUDA wait for Vulkan");
    return static_cast<Gaussian*>(pointer);
}

void SharedGaussians::endWrite(cudaStream_t stream) const {
    const cudaExternalSemaphoreSignalParams signal{};
    checkCuda(cudaSignalExternalSemaphoresAsync(&cudaWritten,&signal,1,stream),"CUDA signal to Vulkan");
}

void SharedGaussians::acquire(CommandBuffer cmd) const {
    const BufferMemoryBarrier barrier{{},AccessFlagBits::eShaderRead,VK_QUEUE_FAMILY_EXTERNAL,
                                      family,*storage,0,VK_WHOLE_SIZE};
    cmd.pipelineBarrier(PipelineStageFlagBits::eTopOfPipe,PipelineStageFlagBits::eVertexShader,
                        {},{},barrier,{});
}

void SharedGaussians::release(CommandBuffer cmd, bool initial) const {
    const auto access = initial ? AccessFlags{} : AccessFlagBits::eShaderRead;
    const BufferMemoryBarrier barrier{access,{},family,VK_QUEUE_FAMILY_EXTERNAL,*storage,0,VK_WHOLE_SIZE};
    cmd.pipelineBarrier(PipelineStageFlagBits::eVertexShader,PipelineStageFlagBits::eBottomOfPipe,
                        {},{},barrier,{});
}
} // namespace ndv
