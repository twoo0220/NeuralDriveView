#include <windows.h>
#include "app.h"
#include "demo.h"
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace ndv {
void play(const Settings& settings, Replay& replay) {
    auto source=makePlaylist(settings,replay);
    Options options;
    options.live=source.get();
    initialize(std::nullopt,Mode::Orbit,options);
}
} // namespace ndv

int wmain(int argc, wchar_t** argv) {
    try {
        if (argc==2 && std::wstring(argv[1])==L"--help") {
            ndv::printHelp(std::cout);
            return 0;
        }
        auto settings=ndv::parseOptions(argc,argv);
        std::vector<wchar_t> exe(32768);
        const auto length=GetModuleFileNameW(nullptr,exe.data(),static_cast<DWORD>(exe.size()));
        if (!length || length>=exe.size()) throw std::runtime_error("Cannot locate demo executable");
        settings.directory=std::filesystem::path(exe.data()).parent_path().u8string();
        ndv::runDemo(settings);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
