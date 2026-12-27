#include "depth_backend.h"
#include <NvInfer.h>
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>

#if NV_TENSORRT_MAJOR != 10
#error This backend targets the TensorRT 10 C++ API
#endif

namespace ndv::depth {
namespace {
using namespace nvinfer1;

struct Logger final : ILogger {
    void log(Severity severity, const char* message) noexcept override {
        if (severity <= Severity::kWARNING) std::fprintf(stderr,"TensorRT: %s\n",message);
    }
};

class TensorRT final : public IDepthEstimator {
    Logger logger;
    std::unique_ptr<IRuntime> runtime;
    std::unique_ptr<ICudaEngine> engine;
    std::unique_ptr<IExecutionContext> context;

    void require(const char* name, TensorIOMode mode, std::initializer_list<int> sizes) {
        auto shape = engine->getTensorShape(name);
        if (engine->getTensorIOMode(name)!=mode ||
            engine->getTensorDataType(name)!=DataType::kFLOAT ||
            engine->getTensorFormat(name)!=TensorFormat::kLINEAR ||
            engine->getTensorLocation(name)!=TensorLocation::kDEVICE ||
            shape.nbDims!=static_cast<int>(sizes.size()) ||
            !std::equal(sizes.begin(),sizes.end(),shape.d))
            throw std::runtime_error(std::string("Incompatible TensorRT tensor: ")+name);
    }
public:
    explicit TensorRT(const std::filesystem::path& path) {
        std::ifstream file(path,std::ios::binary | std::ios::ate);
        const auto bytes = static_cast<std::streamoff>(file.tellg());
        if (bytes<=0) throw std::runtime_error("Cannot read TensorRT engine");
        std::vector<char> plan(static_cast<size_t>(bytes));
        if (!file.seekg(0).read(plan.data(),bytes)) throw std::runtime_error("Incomplete engine");
        runtime.reset(createInferRuntime(logger));
        if (!runtime) throw std::runtime_error("TensorRT runtime creation failed");
        engine.reset(runtime->deserializeCudaEngine(plan.data(),plan.size()));
        if (!engine) throw std::runtime_error("Cannot load engine. Rebuild for this GPU and TensorRT version");
        if (engine->getNbIOTensors()!=4) throw std::runtime_error("Expected four DA3 I/O tensors");
        require("image",TensorIOMode::kINPUT,{1,views,3,height,width});
        require("pose",TensorIOMode::kINPUT,{1,views,9});
        require("depth",TensorIOMode::kOUTPUT,{views,height,width});
        require("centers",TensorIOMode::kOUTPUT,{views,3});
        context.reset(engine->createExecutionContext());
        if (!context) throw std::runtime_error("Cannot create TensorRT execution context");
    }

    void enqueue(const Bindings& io, cudaStream_t stream) override {
        if (!context->setTensorAddress("image",io.image) ||
            !context->setTensorAddress("pose",io.pose) ||
            !context->setTensorAddress("depth",io.depth) ||
            !context->setTensorAddress("centers",io.centers) ||
            !context->enqueueV3(stream))
            throw std::runtime_error("TensorRT DA3 inference failed");
    }
};
}
std::unique_ptr<IDepthEstimator> load(const std::filesystem::path& path, int) {
    return std::make_unique<TensorRT>(path);
}
} // namespace ndv::depth
