#include "nuscenes.h"
#include <winrt/base.h>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace ndv::recording;
namespace {
void require(bool condition,const char* message) {
    if (!condition) throw std::runtime_error(message);
}
void near(double a,double b,double tolerance=1e-5) {
    require(std::abs(a-b)<tolerance,"Unexpected camera transform or pixel value");
}

void checkGeometry() {
    Batch a{},b{};
    a.index=1;
    b.index=2;
    a.cameras[front].stamp=10000;
    b.cameras[front].stamp=110000;
    a.worldFromEgo.m[3]=4000;
    b.worldFromEgo={{0,-1,0,4001, 1,0,0,0, 0,0,1,0}};
    a.cameras[0].worldFromCamera=a.worldFromEgo;
    a.cameras[0].k={2,0,3,0,4,5,0,0,1};
    ndv::LiveInput frame{};
    b.toPrevious(a,frame);
    require(frame.previousIndex==1,"Missing temporal link");
    near(frame.toPrevious[3],-.38);
    near(frame.toPrevious[7],1.38);
    a.projectRoad(b,frame.history[0]);
    auto& h=frame.history[0].cameras[0].h;
    near(h[1],-2);
    near(h[2],2);
    near(h[3],4);
    b.cameras[front].stamp+=300000;
    frame={};
    b.toPrevious(a,frame);
    require(!frame.previousIndex,"Stale temporal link");
}
}

int main() try {
    winrt::init_apartment();
    checkGeometry();
    const fs::path root="data/nuscenes";
    auto data=load(root,names(root));
    require(data.size()==10,"Expected nuScenes mini");
    // Reference computed with the causal CameraReplay selector, before
    // scheduling or late-frame replacement. Includes every capture time.
    uint64_t digest=0;
    size_t count=0;
    for (const auto& entry:data) {
        Stamp previous=0;
        for (const auto& batch:entry.second) {
            ++count;
            require(batch.stamp()>previous,"Out of order");
            previous=batch.stamp();
            digest=digest*131+batch.index;
            for (auto& camera:batch.cameras) {
                auto age=batch.stamp()-camera.stamp;
                require(age>=0 && age<=150000,"Invalid image age");
                digest=digest*131+static_cast<uint64_t>(camera.stamp);
            }
        }
    }
    std::cout<<count<<" batches, digest "<<digest<<'\n';
    require(count==2301 && digest==17299953398445948909ULL,"Camera selection differs from reference");
    const auto& scene=data.at("scene-0796");
    const auto& sample=scene[scene.size()/2];
    float ext[96],k[54];
    ndv::LiveCamera cameras[6];
    sample.calibration(ext,k,cameras);
    near(ext[0],.820732);
    near(ext[7],1.507427);
    near(ext[11],-1.228209);
    near(k[0],267.24554,1e-4);
    near(k[4],277.14352,1e-4);
    near(cameras[0].cy,104.47924,1e-4);
    Image image;
    readImage(sample.cameras[0].path,image);
    // Allow rounding and JPEG decoder differences from the OpenCV reference.
    double sums[3]{};
    for (size_t i=0;i<image.size();++i) sums[i%3]+=image[i];
    near(sums[0]/(width*height),98.2052,.5);
    near(sums[1]/(width*height),99.8258,.5);
    near(sums[2]/(width*height),95.8960,.5);
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
