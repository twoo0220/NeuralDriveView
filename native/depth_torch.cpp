#include "depth_backend.h"
#include <torch/script.h>
#include <c10/cuda/CUDAGuard.h>
#include <fstream>

namespace ndv::depth {
namespace {
class Script final : public IDepthEstimator {
    c10::Device device;
    torch::jit::Module model;
public:
    Script(const std::filesystem::path& path, int ordinal)
        : device(c10::kCUDA, static_cast<c10::DeviceIndex>(ordinal)) {
        std::ifstream file(path, std::ios::binary);
        if (!file) throw std::runtime_error("Cannot open TorchScript model");
        model = torch::jit::load(file, device);
        model.eval();
    }

    void enqueue(const Bindings& io, cudaStream_t stream) override {
        c10::InferenceMode inference;
        c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(stream, device.index()));
        auto opts = at::TensorOptions().dtype(at::kFloat).device(device);
        auto image = at::from_blob(io.image, {1,views,3,height,width}, opts);
        auto pose = at::from_blob(io.pose, {1,views,9}, opts);
        auto result = model.forward({image,pose}).toTuple();
        auto& outputs = result->elements();
        if (outputs.size()!=2) throw std::runtime_error("Unexpected DA3 output count");
        auto copy = [&](const at::Tensor& src, float* dest, at::IntArrayRef shape) {
            if (src.sizes()!=shape || src.scalar_type()!=at::kFloat || src.device()!=device)
                throw std::runtime_error("Unexpected DA3 output shape, type or device");
            at::from_blob(dest,shape,opts).copy_(src);
        };
        copy(outputs[0].toTensor(),io.depth,{views,height,width});
        copy(outputs[1].toTensor(),io.centers,{views,3});
    }
};
}
std::unique_ptr<IDepthEstimator> load(const std::filesystem::path& path, int device) {
    return std::make_unique<Script>(path,device);
}
} // namespace ndv::depth
