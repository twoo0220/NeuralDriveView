#include "demo.h"
#include <windows.h>
#include <winrt/Windows.Data.Json.h>
#include <winrt/Windows.Foundation.Collections.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace ndv {
namespace {
namespace fs = std::filesystem;
struct Paths {
    fs::path root, engine, runtime;
};
fs::path resolve(const fs::path& base, const fs::path& path) {
    if (path.empty() || (!path.is_absolute() && path.has_root_path()))
        throw std::invalid_argument("Expected a relative or fully qualified path: "+path.u8string());
    return (base/path).lexically_normal();
}
void configure(const fs::path& file, Paths& paths) {
    std::ifstream input(file,std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open configuration: "+file.u8string());
    std::string text(std::istreambuf_iterator<char>{input},{});
    if (text.compare(0,3,"\xEF\xBB\xBF")==0) text.erase(0,3);
    using namespace winrt::Windows::Data::Json;
    try {
        const auto values=JsonObject::Parse(winrt::to_hstring(text));
        for (auto item:values) {
            auto key=item.Key();
            if (item.Value().ValueType()!=JsonValueType::String || item.Value().GetString().empty())
                throw std::runtime_error("Expected a non-empty path for "+winrt::to_string(key));
            auto value=resolve(file.parent_path(),fs::path(item.Value().GetString().c_str()));
            if (key==L"dataRoot") paths.root=value;
            else if (key==L"engine") paths.engine=value;
            else if (key==L"tensorRT") paths.runtime=value;
            else throw std::runtime_error("Unknown setting "+winrt::to_string(key));
        }
    } catch (const winrt::hresult_error& ex) {
        throw std::runtime_error("Invalid UTF-8 JSON in "+file.u8string()+": "+winrt::to_string(ex.message()));
    } catch (const std::exception& ex) {
        throw std::runtime_error(file.u8string()+": "+ex.what());
    }
}
}

void resolvePaths(Settings& s) {
    const auto app=fs::u8path(s.directory);
    Paths paths{app/"data/nuscenes",app/"models/da3-small.engine",app/"nvinfer_10.dll"};
    const auto defaults=app/"ndv.build.json";
    if (fs::exists(defaults)) configure(defaults,paths);
    if (fs::is_regular_file(app/"nvinfer_10.dll")) paths.runtime=app/"nvinfer_10.dll";
    else {
        std::vector<wchar_t> value(32768);
        auto n=GetEnvironmentVariableW(L"TENSORRT_ROOT",value.data(),static_cast<DWORD>(value.size()));
        if (n>=value.size()) throw std::runtime_error("Invalid TENSORRT_ROOT");
        if (n) paths.runtime=resolve(fs::current_path(),value.data())/"bin/nvinfer_10.dll";
    }
    const auto config=s.config.empty() ? app/"ndv.json" : resolve(fs::current_path(),fs::u8path(s.config));
    if (!s.config.empty() || fs::exists(config)) {
        configure(config,paths);
        if (s.check) std::cout<<"Configuration: "<<config.u8string()<<'\n';
    }
    // Explicit command line paths retain normal shell working-directory semantics.
    if (!s.root.empty()) paths.root=resolve(fs::current_path(),fs::u8path(s.root));
    if (!s.engine.empty()) paths.engine=resolve(fs::current_path(),fs::u8path(s.engine));
    s.root=paths.root.u8string();
    s.engine=paths.engine.u8string();
    s.runtime=paths.runtime.u8string();
}

void checkFiles(const Settings& s) {
    std::ostringstream errors;
    auto required=[&](const fs::path& path,const char* hint) {
        std::error_code ec;
        if (!fs::is_regular_file(path,ec) || !fs::file_size(path,ec) || ec)
            errors<<"\n  Missing, empty or unreadable: "<<path.u8string()<<" ("<<hint<<")";
    };
    auto tables=fs::u8path(s.root)/"v1.0-mini";
    required(tables/"scene.json","set dataRoot or --root");
    if (!s.list) {
        for (auto name:{"sample","sensor","calibrated_sensor","ego_pose","sample_data"})
            required(tables/(std::string(name)+".json"),"check the nuScenes mini metadata");
        required(fs::u8path(s.directory)/"ndv_depth_trt.dll","place next to ndv_demo.exe");
        required(fs::u8path(s.runtime),"check the TensorRT runtime or TENSORRT_ROOT");
        required(fs::u8path(s.engine),"set engine or --engine to a local TensorRT plan");
    }
    if (s.check) std::cout<<"Dataset: "<<s.root<<"\nEngine: "<<s.engine
                         <<"\nTensorRT: "<<s.runtime<<std::endl;
    if (!errors.str().empty()) throw std::runtime_error("Startup check failed:"+errors.str());
}
} // namespace ndv
