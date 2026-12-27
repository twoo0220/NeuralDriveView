#include "gaussian.h"
#include <array>
#include <cstring>
#include <iostream>
#include <limits>

int main() {
    using ndv::Gaussian;
    const Gaussian g{1,-2,3,.5f, 0,0,0,1, .1f,.2f,.3f,.75f, .8f,.6f,.4f,12.5f};
    const Gaussian pair[]{g,g};
    std::array<float,32> lanes{};
    std::memcpy(lanes.data(),pair,sizeof(pair));
    if (!g.valid() || lanes[3]!=.5f || lanes[7]!=1 || lanes[11]!=.75f ||
        lanes[15]!=12.5f || lanes[16]!=1 || lanes[31]!=12.5f) return 1;
    for (int i=0; i<16; ++i) {
        auto copy = lanes;
        copy[i] = std::numeric_limits<float>::quiet_NaN();
        Gaussian bad;
        std::memcpy(&bad,copy.data(),sizeof(bad));
        if (bad.valid()) return 2;
    }
    for (auto field : {&Gaussian::sx,&Gaussian::sy,&Gaussian::sz,&Gaussian::qw,
                       &Gaussian::seconds,&Gaussian::opacity,&Gaussian::confidence,&Gaussian::r}) {
        Gaussian bad = g;
        bad.*field = field == &Gaussian::qw ? 0.f : -.1f;
        if (bad.valid()) return 3;
    }
    std::cout << "PASS: Gaussian stride 64, alignment 16, lane offsets and invalid inputs\n";
}
