#pragma once
#include <algorithm>
#include <cmath>

namespace ndv {
// A short, bounded return from the previous axle pose to the current one.
// All times are in seconds. The rendering clock never advances sensor time.
struct TransitionPose {
    float weight{}, x{}, y{}, sinHalf{}, cosHalf{1};
};

struct LiveTransition {
    float duration{}, x{}, y{}, yaw{};

    static LiveTransition between(float gap,const float* currentToPrevious,bool stabilize=true) {
        if (!(gap>0 && gap<=.15f)) return {};
        const auto* t=currentToPrevious;
        const float distance=std::hypot(t[3],t[7]);
        const float angle=std::atan2(t[4],t[0]);
        // Do not animate across a pose discontinuity.
        if (!(distance<=40.f*gap && std::abs(angle)<=1.5f*gap)) return {};
        // At driving speed a 35 cm cap leaves most of the translation
        // on the first presented frame. Spread it over the sensor interval.
        const float limit=stabilize ? 1.25f : .35f;
        const float scale=limit/std::max(limit,distance);
        const float duration=stabilize && distance>.35f ? .090f : .060f;
        return {std::min(duration,.75f*gap),t[3]*scale,t[7]*scale,
                std::clamp(angle,-.02618f,.02618f)};
    }

    TransitionPose sample(float elapsed) const {
        if (!(elapsed>=0 && elapsed<duration)) return {};
        // Show some of the latest observation even on the first presentation.
        const float w=.75f*(1.f-elapsed/duration);
        const float half=.5f*w*yaw;
        return {w,w*x,w*y,std::sin(half),std::cos(half)};
    }
};
} // namespace ndv
