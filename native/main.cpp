#include "app.h"
#include <charconv>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>

int main(int argc, char** argv) {
    try {
        std::optional<uint32_t> requested;
        Mode mode = Mode::Init;
        Options opts;
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            const bool valueFollows = i+1 < argc && argv[i+1][0] != '-';
            const bool noScene = !opts.cloud && !opts.gaussian && !opts.drive;
            if (arg == "--interop-test" && mode == Mode::Init) {
#ifdef NDV_CUDA_INTEROP
                mode = Mode::InteropTest;
                continue;
#else
                throw std::invalid_argument("Rebuild with -DNDV_CUDA_INTEROP=ON for --interop-test");
#endif
            }
            if (arg == "--gaussian" && noScene) {
                opts.gaussian = true;
                if (valueFollows) opts.gaussianPath = argv[++i];
                continue;
            }
            if (arg == "--vehicle" && !opts.vehicle) {
                opts.vehicle = true;
                continue;
            }
            if (arg == "--drive" && noScene && valueFollows) {
                opts.drive = argv[++i];
                continue;
            }
            if (arg == "--rgba" && !opts.rgba && valueFollows) {
                opts.rgba = argv[++i];
                continue;
            }
            if (arg == "--preview" && !opts.preview && valueFollows) {
                opts.preview = argv[++i];
                continue;
            }
            if (arg == "--cloud" && noScene && valueFollows) {
                opts.cloud = argv[++i];
                continue;
            }
            if (arg == "--offscreen" && mode == Mode::Init) {
                mode = Mode::Offscreen;
                continue;
            }
#ifdef _WIN32
            if (arg == "--benchmark" && mode == Mode::Init) {
                mode = Mode::Benchmark;
                continue;
            }
            if ((arg == "--orbit" || arg == "--orbit-test") && mode == Mode::Init) {
                mode = arg == "--orbit" ? Mode::Orbit : Mode::OrbitTest;
                continue;
            }
#endif
            if (arg != "--device" || requested || i+1 >= argc)
                throw std::invalid_argument("Usage: ndv_init [--device INDEX] [--cloud FILE.ply | --gaussian [FILE.ndvg [--vehicle]] | --drive drive.txt] [--offscreen [--preview FILE.ppm | --rgba FILE.rgba] | --orbit | --orbit-test | --benchmark]");
            const std::string_view id(argv[++i]);
            uint32_t value = 0;
            const auto end = id.data() + id.size();
            const auto parsed = std::from_chars(id.data(), end, value);
            if (parsed.ec != std::errc{} || parsed.ptr != end)
                throw std::invalid_argument("Expected a nonnegative device index");
            requested = value;
        }
        if (mode == Mode::InteropTest && (opts.cloud || opts.gaussian || opts.drive))
            throw std::invalid_argument("--interop-test generates its own scene");
        if ((opts.cloud || opts.gaussian || opts.drive) && mode == Mode::Init)
            throw std::invalid_argument("Choose a rendering mode for the scene");
        if (opts.vehicle && !opts.gaussianPath && !opts.drive)
            throw std::invalid_argument("--vehicle requires --gaussian FILE.ndvg or --drive");
        if (opts.rgba && (!opts.drive || mode != Mode::Offscreen ||
                         std::filesystem::path(opts.rgba).extension() != ".rgba"))
            throw std::invalid_argument("--rgba FILE.rgba requires --offscreen --drive");
        if (opts.preview && (!opts.gaussianPath || mode != Mode::Offscreen ||
                        std::filesystem::path(opts.preview).extension() != ".ppm"))
            throw std::invalid_argument("--preview FILE.ppm requires --offscreen --gaussian FILE.ndvg");
        initialize(requested, mode, opts);
        std::cout << "PASS: Vulkan initialization and cleanup\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
