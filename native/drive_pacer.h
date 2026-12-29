#pragma once
#include "live.h"
#include <system_error>
#include <thread>

namespace ndv {
// Keep the FIFO from filling in bursts during replay. Leave time for input
// and sorting, and resume from now after a stall instead of catching up.
class DrivePacer {
    using Clock = std::chrono::steady_clock;
    HANDLE timer = nullptr;
    Clock::time_point next{};
public:
    DrivePacer() {
        timer = CreateWaitableTimerExW(nullptr,nullptr,CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                       TIMER_MODIFY_STATE | SYNCHRONIZE);
    }
    ~DrivePacer() { if (timer) CloseHandle(timer); }
    DrivePacer(const DrivePacer&) = delete;
    DrivePacer& operator=(const DrivePacer&) = delete;
    bool waitUntil(Clock::time_point deadline,HANDLE depth=nullptr) {
        const auto delay = deadline-Clock::now();
        if (delay > Clock::duration::zero()) {
            LARGE_INTEGER due{};
            due.QuadPart = -std::chrono::duration_cast<std::chrono::nanoseconds>(delay).count()/100-1;
            if (timer && SetWaitableTimer(timer,&due,0,nullptr,nullptr,FALSE)) {
                const HANDLE events[]={timer,depth};
                const auto status=WaitForMultipleObjects(depth ? 2 : 1,events,FALSE,INFINITE);
                if (status==WAIT_FAILED)
                    throw std::system_error(GetLastError(),std::system_category(),"display wait");
                return status==WAIT_OBJECT_0+1;
            }
            std::this_thread::sleep_until(deadline);
        }
        return false;
    }
    void wait() {
        waitUntil(next);
        next = Clock::now()+std::chrono::milliseconds(20);
    }
    // Take at most one observation. Later arrivals stay in the latest slot
    // until this frame's CUDA readback has retired the borrowed inputs.
    void stage(Live& live,HANDLE depth) {
        const bool early=waitUntil(next,depth);
        if (early) live.stage();
        wait();
        if (!early) live.stage();
    }
    // With generation already eligible during pacing, reserve 2 ms for
    // ordering/submission. Preserve the original budget for polling sources.
    void beforePresent(bool prefetch) { waitUntil(next-std::chrono::milliseconds(prefetch ? 18 : 13)); }
};
} // namespace ndv
