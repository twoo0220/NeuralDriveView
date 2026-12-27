#include "depth_geometry.h"
#include <iostream>
#include <limits>

using namespace ndv::depth;

namespace {
void near(double actual,double expected) {
    if (!std::isfinite(actual) || std::abs(actual-expected)>1e-5)
        throw std::runtime_error("Depth geometry mismatch");
}
}

int main() try {
    float ext[96]{}, k[54]{}, pose[54]{};
    for (int i=0; i<6; ++i) {
        for (int j=0; j<4; ++j) ext[i*16+j*5]=1;
        ext[i*16+3] = -float(10+i);
        k[9*i]=168;
        k[9*i+4]=98;
    }
    // Last camera is rotated +90 degrees about z, at (15,0,0).
    ext[80]=ext[85]=ext[83]=0;
    ext[81]=1;
    ext[84]=-1;
    ext[87]=15;
    auto centers=encode(ext,k,pose);
    near(centers[5][0],15);
    near(pose[0],0);
    near(pose[6],1);
    near(pose[7],1.570796327);
    near(pose[8],1.570796327);
    near(pose[45],2.5);
    near(pose[50],.707106781);
    near(pose[51],.707106781);

    // Scale recovery must ignore rigid changes of origin and orientation.
    Positions rig{{{3,1,2},{2,3,1},{-1,0,1},{0,2,0},{0,1,0},{1,-2,4}}};
    float predicted[18]{};
    for (int i=0; i<6; ++i) {
        predicted[3*i]=float(10-.25*rig[i][1]);
        predicted[3*i+1]=float(6+.25*rig[i][0]);
        predicted[3*i+2]=float(-4+.25*rig[i][2]);
    }
    near(modelScale(rig,predicted),.25);
    try {
        (void)modelScale(Positions{},predicted);
        return 1;
    } catch (const std::runtime_error&) {}
    predicted[0]=std::numeric_limits<float>::quiet_NaN();
    try {
        (void)modelScale(rig,predicted);
        return 1;
    } catch (const std::runtime_error&) {}
    return 0;
} catch (const std::exception& error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
