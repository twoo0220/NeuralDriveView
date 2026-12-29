#include "app.h"
#include <vulkan/vulkan.h>
#include "offscreen.h"
#include "cloud.h"
#include "gaussian_renderer.h"
#include "drive.h"
#ifdef NDV_CUDA_INTEROP
#include "interop.h"
#include "live.h"
#endif
#ifdef _WIN32
#include "window.h"
#endif

#include <cstdint>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
void check(VkResult result, const char* call) {
    if (result != VK_SUCCESS)
        throw std::runtime_error(std::string(call) + " failed, VkResult=" + std::to_string(result));
}

struct Context {
    VkInstance instance = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    Context() = default;
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    ~Context() {
        if (device) vkDestroyDevice(device, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
    }
};

struct Adapter {
    VkPhysicalDevice gpu;
    VkPhysicalDeviceProperties properties{};
    uint32_t graphics = VK_QUEUE_FAMILY_IGNORED;
    uint32_t compute = VK_QUEUE_FAMILY_IGNORED;

    Adapter(VkPhysicalDevice physical, const VkPhysicalDeviceProperties& props, VkSurfaceKHR surface)
        : gpu(physical), properties(props) {
        uint32_t count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, families.data());
        for (uint32_t i = 0; i < count; ++i) {
            if (!families[i].queueCount) continue;
            const auto flags = families[i].queueFlags;
            if (flags & VK_QUEUE_GRAPHICS_BIT) {
                VkBool32 present = VK_TRUE;
                if (surface)
                    check(vkGetPhysicalDeviceSurfaceSupportKHR(gpu, i, surface, &present),
                          "vkGetPhysicalDeviceSurfaceSupportKHR");
                if (present) graphics = i;
            }
            if (flags & VK_QUEUE_COMPUTE_BIT) compute = i;
            if (graphics == i && compute == i) break;
        }
    }

    bool usable() const {
        return graphics != VK_QUEUE_FAMILY_IGNORED && compute != VK_QUEUE_FAMILY_IGNORED;
    }
};

} // namespace

void initialize(std::optional<uint32_t> requested, Mode mode, const Options& opts) {
    const auto path = opts.cloud;
    const auto gaussianPath = opts.gaussianPath;
    Context ctx;
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "NeuralDriveView";
    const bool interop = mode == Mode::InteropTest || opts.live;
    app.apiVersion = interop ? VK_API_VERSION_1_1 : VK_API_VERSION_1_0;
    VkInstanceCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    info.pApplicationInfo = &app;
#ifdef _WIN32
    const bool interactive = mode == Mode::Orbit || mode == Mode::OrbitTest || mode == Mode::Benchmark;
    const char* surfaceExtensions[] = {VK_KHR_SURFACE_EXTENSION_NAME, "VK_KHR_win32_surface"};
    if (interactive) {
        info.enabledExtensionCount = 2;
        info.ppEnabledExtensionNames = surfaceExtensions;
    }
#endif
    check(vkCreateInstance(&info, nullptr, &ctx.instance), "vkCreateInstance");
    VkSurfaceKHR surface = VK_NULL_HANDLE;
#ifdef _WIN32
    std::optional<OrbitWindow> window;
    if (interactive) {
        window.emplace(ctx.instance);
        surface = window->surface();
    }
#endif

    uint32_t count = 0;
    check(vkEnumeratePhysicalDevices(ctx.instance, &count, nullptr), "vkEnumeratePhysicalDevices");
    if (!count) throw std::runtime_error("No Vulkan devices found");
    std::vector<VkPhysicalDevice> devices(count);
    check(vkEnumeratePhysicalDevices(ctx.instance, &count, devices.data()), "vkEnumeratePhysicalDevices");
    std::vector<Adapter> adapters;
    std::optional<uint32_t> selected;
    for (const auto physical : devices) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(physical, &p);
        if (p.vendorID == 0x8086) continue; // Exclude Intel before queue probing and indexing.
        const auto i = static_cast<uint32_t>(adapters.size());
        const auto& adapter = adapters.emplace_back(physical, p, surface);
        std::cout << "[" << i << "] " << p.deviceName << "  Vulkan "
                  << VK_VERSION_MAJOR(p.apiVersion) << '.' << VK_VERSION_MINOR(p.apiVersion)
                  << '.' << VK_VERSION_PATCH(p.apiVersion)
                  << (adapter.usable() ? "" : " (missing graphics or compute)") << '\n';
        if (!adapter.usable()) continue;
        if (interop && p.vendorID != 0x10de) continue;
        if (!selected || (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
            adapters[*selected].properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU))
            selected = i;
    }
    if (requested) selected = requested;
    if (!selected || *selected >= adapters.size() || !adapters[*selected].usable())
        throw std::runtime_error("No eligible GPU at the requested index or required queues unavailable");
    const auto& gpu = adapters[*selected];
    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queues[2]{};
    queues[0].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queues[0].queueFamilyIndex = gpu.graphics;
    queues[0].queueCount = 1;
    queues[0].pQueuePriorities = &priority;
    queues[1] = queues[0];
    queues[1].queueFamilyIndex = gpu.compute;
    VkDeviceCreateInfo deviceInfo{};
    VkPhysicalDeviceFeatures features{};
    if (path) {
        VkPhysicalDeviceFeatures supported{};
        vkGetPhysicalDeviceFeatures(gpu.gpu, &supported);
        if (!supported.largePoints || gpu.properties.limits.pointSizeRange[1] < 5.f)
            throw std::runtime_error("Cloud rendering requires Vulkan largePoints with 5 px support");
        features.largePoints = VK_TRUE;
        deviceInfo.pEnabledFeatures = &features;
    }
    deviceInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    deviceInfo.queueCreateInfoCount = gpu.graphics == gpu.compute ? 1u : 2u;
    deviceInfo.pQueueCreateInfos = queues;
    std::vector<const char*> extensions;
    if (surface) extensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
#ifdef NDV_CUDA_INTEROP
    if (interop) {
        ndv::selectInteropDevice(gpu.gpu);
        extensions.insert(extensions.end(),ndv::interopExtensions.begin(),ndv::interopExtensions.end());
    }
#endif
    deviceInfo.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    deviceInfo.ppEnabledExtensionNames = extensions.data();
    check(vkCreateDevice(gpu.gpu, &deviceInfo, nullptr, &ctx.device), "vkCreateDevice");
    VkQueue graphics = VK_NULL_HANDLE, compute = VK_NULL_HANDLE;
    vkGetDeviceQueue(ctx.device, gpu.graphics, 0, &graphics);
    vkGetDeviceQueue(ctx.device, gpu.compute, 0, &compute);
    if (!graphics || !compute) throw std::runtime_error("Queue acquisition failed");
    std::cout << "Selected " << gpu.properties.deviceName << "  graphics family="
              << gpu.graphics << "  compute family=" << gpu.compute << '\n';
#ifdef NDV_CUDA_INTEROP
    if (mode == Mode::InteropTest) {
        ndv::verifyInterop(gpu.gpu, ctx.device, graphics, gpu.graphics);
        return;
    }
    if (opts.live) {
        auto live = ndv::createLive(gpu.gpu,ctx.device,graphics,gpu.graphics,*opts.live);
        window->run(gpu.gpu,ctx.device,graphics,gpu.graphics,mode == Mode::OrbitTest,nullptr,false,
                    live->first(),true,nullptr,live.get());
        return;
    }
#endif
    std::optional<ndv::Cloud> cloud;
    if (path) cloud.emplace(path, gpu.gpu, ctx.device, graphics, gpu.graphics);
    const auto* points = cloud ? &*cloud : nullptr;
    std::optional<ndv::GaussianRenderer> renderer;
    std::optional<ndv::Drive> drive;
    if (opts.drive) {
        drive.emplace(opts.drive, gpu.gpu, ctx.device, graphics, gpu.graphics);
    } else if (gaussianPath || (opts.gaussian && mode != Mode::Offscreen)) {
        const auto scene = gaussianPath ? ndv::loadGaussians(gaussianPath)
                                        : ndv::GaussianFile{ndv::gaussianScene()};
        renderer.emplace(gpu.gpu, ctx.device, graphics, gpu.graphics, scene.records, scene.groundCount);
        std::cout << (gaussianPath ? "NDVG" : "Fixed scene") << ": " << scene.records.size()
                  << " Gaussians, " << scene.records.size()*sizeof(ndv::Gaussian)
                  << " bytes, ground=" << scene.groundCount << '\n';
    }
    auto* splats = drive ? drive->first() : (renderer ? &*renderer : nullptr);
    auto* replay = drive ? &*drive : nullptr;
    if (mode == Mode::Offscreen)
        verifyOffscreen(gpu.gpu, ctx.device, graphics, gpu.graphics, points, opts.gaussian || replay,
                        splats, opts.preview, opts.vehicle || replay, replay, opts.rgba);
#ifdef _WIN32
    if (window)
        window->run(gpu.gpu, ctx.device, graphics, gpu.graphics, mode == Mode::OrbitTest,
                    points, mode == Mode::Benchmark, splats, opts.vehicle || replay, replay);
#endif
}
