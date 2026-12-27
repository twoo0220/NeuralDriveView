#pragma once
#include "gaussian.h"
#include "raster.h"
#include <cuda_runtime_api.h>

namespace ndv {
inline constexpr std::array<const char*,2> interopExtensions{
    VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME, VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME};
void selectInteropDevice(PhysicalDevice gpu);
void checkCuda(cudaError_t status, const char* operation);

// A single producer and consumer alternate ownership of one allocation.
// Submit a Vulkan release + reusable signal once before the first CUDA write.
class SharedGaussians {
public:
    SharedGaussians(PhysicalDevice gpu, Device device, uint32_t family, uint32_t count);
    ~SharedGaussians();
    SharedGaussians(const SharedGaussians&) = delete;
    SharedGaussians& operator=(const SharedGaussians&) = delete;

    Gaussian* beginWrite(cudaStream_t stream) const;
    void endWrite(cudaStream_t stream) const;
    Buffer buffer() const { return *storage; }
    Semaphore ready() const { return *written; }
    Semaphore reusable() const { return *consumed; }
    void acquire(CommandBuffer cmd) const;
    void release(CommandBuffer cmd, bool initial = false) const;
private:
    uint32_t family;
    UniqueDeviceMemory memory;
    UniqueBuffer storage;
    UniqueSemaphore written, consumed;
    cudaExternalMemory_t imported{};
    cudaExternalSemaphore_t cudaWritten{}, cudaConsumed{};
    void* pointer = nullptr;
    void resetCuda() noexcept;
};

void verifyInterop(PhysicalDevice gpu, Device device, Queue queue, uint32_t family);
} // namespace ndv
