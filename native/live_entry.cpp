#include "app.h"
#include "live_input.h"
#include <cstdio>
#include <exception>
#include <stdexcept>

namespace {
struct CallbackSource final : ndv::LiveSource {
    const ndv::LiveCallbacks& callbacks;
    explicit CallbackSource(const ndv::LiveCallbacks& cb) : callbacks(cb) {
        device = cb.device;
        rotate = cb.rotate != 0;
        captureIndex = cb.captureIndex;
        capture = cb.capture;
    }
    ndv::PollResult poll(ndv::LiveInput& input) override {
        const int status = callbacks.poll(&input);
        if (status < -1 || status > 1) throw std::runtime_error("Depth stream failed");
        return static_cast<ndv::PollResult>(status);
    }
    void presented(unsigned index, unsigned visible, unsigned fused, unsigned adjusted, float scale) override {
        if (callbacks.present(index,visible,fused,adjusted,scale)<0)
            throw std::runtime_error("Presentation callback failed");
    }
};
}

extern "C" __declspec(dllexport) int ndv_live_run_v3(const ndv::LiveCallbacks* callbacks,
                                                  char* error, unsigned size) noexcept {
    if (!callbacks || !callbacks->poll || !callbacks->present || !error || !size) return -1;
    try {
        Options opts;
        CallbackSource source(*callbacks);
        opts.live = &source;
        initialize(std::nullopt, Mode::Orbit, opts);
        return 0;
    } catch (const std::exception& ex) {
        std::snprintf(error,size,"%s",ex.what());
    } catch (...) {
        std::snprintf(error,size,"Unknown live renderer failure");
    }
    return -1;
}
