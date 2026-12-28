#include "live_cuda.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace ndv;
namespace {
void check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
template<typename T> struct Allocation {
    T* data{};
    explicit Allocation(size_t n) { check(cudaMalloc(reinterpret_cast<void**>(&data),n*sizeof(T))); }
    ~Allocation() { cudaFree(data); }
};
} // namespace

int main() try {
    LiveCuda gpu;
    constexpr unsigned n=LiveCuda::cameraCount, pixels=336*196;
    Allocation<float> depth(n);
    Allocation<unsigned char> rgb(3*n);
    Allocation<Gaussian> output(LiveCuda::capacity);
    std::vector<float> distances(n);
    std::vector<unsigned char> colors(3*n,0);
    LiveInput input{};
    input.depth=depth.data;
    input.rgb=rgb.data;
    input.index=1;
    for (unsigned i=0;i<6;++i) {
        // Translation cancels the axle shift, so centre rays must hit X=Y=0.
        input.cameras[i]={{1,0,0,1.38f,0,1,0,0,0,0,1,0},336,336,168,98,float(i)};
        for (unsigned j=i*pixels;j<(i+1)*pixels;++j) {
            distances[j]=float(4+i);
            colors[3*j+i%3]=255;
        }
    }
    check(cudaMemcpyAsync(depth.data,distances.data(),n*sizeof(float),cudaMemcpyHostToDevice,gpu.stream));
    check(cudaMemcpyAsync(rgb.data,colors.data(),3*n,cudaMemcpyHostToDevice,gpu.stream));
    gpu.generate(input);
    LiveView view{{0,0,0,0},{1,0,0,0},{0,1,0,0},{0,0,1,0},{1,1,.1f,100.f}};
    std::vector<Gaussian> scene(n);
    // Change the visible prefix without waiting for the previous gather
    // on the host. The same stream serializes writes to the output buffer.
    auto clipped=view;
    for (int cycle=0;cycle<4;++cycle) {
        for (float farPlane : {100.f,3.f,6.5f}) {
            clipped.projection[3]=farPlane;
            const unsigned expected=farPlane>9 ? n-11*336 : farPlane<4 ? 0 : 3*pixels;
            const unsigned visible=gpu.orderForVulkan(clipped,output.data,false,-1.f);
            if (visible!=expected || gpu.statistics().visible!=expected)
                throw std::runtime_error("Stale asynchronous draw count");
        }
    }
    check(cudaMemcpyAsync(scene.data(),output.data,3*pixels*sizeof(Gaussian),
                          cudaMemcpyDeviceToHost,gpu.stream));
    check(cudaStreamSynchronize(gpu.stream));
    if (scene.front().z!=6 || scene[3*pixels-1].z!=4)
        throw std::runtime_error("Incorrect asynchronous draw prefix");
    for (int pass=0;pass<2;++pass) {
        if (pass) {
            // Keep the full width of the farthest plane in the reverse view.
            view.eye[2]=15;
            view.forward[2]=-1;
            view.right[0]=-1;
        }
        const auto count=gpu.order(view,output.data);
        if (count!=n-11*336) throw std::runtime_error("Rear crop or visibility mismatch");
        check(cudaMemcpy(scene.data(),output.data,count*sizeof(Gaussian),cudaMemcpyDeviceToHost));
        float previous=100;
        unsigned centers=0;
        for (unsigned i=0;i<count;++i) {
            const auto& g=scene[i];
            const float d=(g.z-view.eye[2])*view.forward[2];
            const int channel=int(g.seconds);
            if (!g.valid() || d>previous || channel<0 || channel>=6 || g.z!=4+channel ||
                std::abs(g.sx-.85f*g.z/336)>1.e-5f ||
                std::abs(g.r+2*g.g+3*g.b-(1+channel%3))>1.e-5f)
                throw std::runtime_error("Projection, scale, color or order mismatch");
            if (g.x==0 && g.y==0) ++centers;
            previous=d;
        }
        if (centers!=6) throw std::runtime_error("Axle shift mismatch");
    }
    check(cudaMemsetAsync(depth.data,0,n*sizeof(float),gpu.stream));
    gpu.generate(input);
    if (gpu.order(view,output.data)!=0) throw std::runtime_error("Stale scene after invalid depth");
    // Synthetic plane with z_camera=5, sampled at distinct projected pixels.
    check(cudaMemcpyAsync(depth.data,distances.data(),n*sizeof(float),cudaMemcpyHostToDevice,gpu.stream));
    input.cameras[1].seconds=3;
    for (unsigned i=0;i<3;++i) {
        auto& frame=input.history[i];
        frame.depth=depth.data;
        frame.rgb=rgb.data;
        frame.cameras[0]={{30,0,840.f-30*i, 0,30,760, 0,0,5},2.f-i};
    }
    auto countRoad=[&](unsigned history) {
        input.historyCount=history;
        gpu.generate(input);
        return gpu.order(view,output.data)-(n-11*336);
    };
    if (countRoad(1)!=0) throw std::runtime_error("Single road observation accepted");
    const unsigned road=countRoad(2);
    if (road<80000 || road>84000) throw std::runtime_error("Unexpected road area");
    check(cudaMemcpy(scene.data(),output.data,(road+1)*sizeof(Gaussian),cudaMemcpyDeviceToHost));
    for (unsigned i=0;i<road;++i) {
        const auto& g=scene[i];
        if (!g.valid() || g.z!=0 || g.x*g.x+g.y*g.y>6.5f*6.5f ||
            g.seconds!=2 || g.r<.99f || g.g!=0 || g.b!=0)
            throw std::runtime_error("Incorrect road geometry, order or colour");
    }
    if (scene[road].z==0) throw std::runtime_error("Unexpected road prefix length");
    // From below, the plane is closer than every current point. It must
    // still be drawn first so that the current image takes precedence.
    view.eye[2]=-15;
    view.forward[2]=1;
    if (countRoad(2)!=road) throw std::runtime_error("Road missing in reverse view");
    check(cudaMemcpy(scene.data(),output.data,sizeof(Gaussian),cudaMemcpyDeviceToHost));
    const auto roadPoint=scene[0];
    input.previousIndex=input.index++;
    input.cameras[1].seconds=3.1f;
    input.toPrevious[0]=input.toPrevious[5]=input.toPrevious[10]=1;
    input.toPrevious[3]=.2f;
    countRoad(2);
    const auto roadSize=gpu.order(view,output.data,false,0.f);
    check(cudaMemcpy(scene.data(),output.data,sizeof(Gaussian),cudaMemcpyDeviceToHost));
    if (!gpu.inTransition() || roadSize<road || scene[0].z!=0 ||
        std::abs(scene[0].x-roadPoint.x-.15f)>1.e-5f || scene[0].y!=roadPoint.y)
        throw std::runtime_error("Road pose or draw priority changed during transition");
    input.previousIndex=0;
    input.toPrevious[3]=0;
    input.cameras[1].seconds=3;
    if (roadPoint.z!=0 || countRoad(0)!=0) throw std::runtime_error("Road priority or reset failed");
    // A nearer object at the centre of the image must punch a hole, even
    // if it has the same colour as the rest of the road.
    for (int y=140;y<164;++y)
        for (int x=156;x<180;++x) distances[y*336+x]=1;
    Allocation<float> obstructed(n);
    check(cudaMemcpyAsync(obstructed.data,distances.data(),n*sizeof(float),cudaMemcpyHostToDevice,gpu.stream));
    input.history[0].depth=obstructed.data;
    const auto partial=countRoad(2);
    if (partial>=road || partial<road/2) throw std::runtime_error("Road occlusion rejection failed");
    input.history[0].depth=depth.data;
    input.cameras[1].seconds=6.5f;
    if (countRoad(2)!=0) throw std::runtime_error("Expired observation accepted");
    input.cameras[1].seconds=3;
    // Green in the newest capture must override a pair of older red votes.
    input.history[0].cameras[1]=input.history[0].cameras[0];
    input.history[0].cameras[0]={};
    if (countRoad(3)!=0) throw std::runtime_error("Old colour resurrected");
    // Only the front camera sees a plane. Measure a fixed ray after sorting.
    input.historyCount=0;
    input.toPrevious[0]=input.toPrevious[5]=input.toPrevious[10]=1;
    view.eye[2]=0;
    view.right[0]=1;
    std::fill(distances.begin(),distances.end(),0.f);
    constexpr int center=pixels+98*336+168;
    auto plane=[&](float z,unsigned char red) {
        std::fill_n(distances.begin()+pixels,pixels,z);
        for (int i=pixels;i<2*int(pixels);++i) {
            colors[3*i]=red;
            colors[3*i+1]=0;
        }
    };
    auto update=[&](float seconds,bool reset=false,bool shape=true) {
        input.previousIndex=reset ? 0 : input.index;
        ++input.index;
        input.cameras[1].seconds=seconds;
        check(cudaMemcpyAsync(depth.data,distances.data(),n*sizeof(float),cudaMemcpyHostToDevice,gpu.stream));
        check(cudaMemcpyAsync(rgb.data,colors.data(),3*n,cudaMemcpyHostToDevice,gpu.stream));
        gpu.generate(input,false,true,shape);
        const auto size=gpu.order(view,output.data);
        if (size!=pixels) throw std::runtime_error("Temporal fusion changed the sample count");
        check(cudaMemcpy(scene.data(),output.data,size*sizeof(Gaussian),cudaMemcpyDeviceToHost));
        for (unsigned i=0;i<size;++i)
            if (scene[i].x==0 && scene[i].y==0) return scene[i];
        throw std::runtime_error("Missing central ray");
    };
    auto displayAt=[&](float elapsed,bool expected) {
        const auto size=gpu.order(view,output.data,false,elapsed);
        if (size!=pixels || gpu.inTransition()!=expected)
            throw std::runtime_error("Unexpected transition lifetime or visibility");
        check(cudaMemcpy(scene.data(),output.data,size*sizeof(Gaussian),cudaMemcpyDeviceToHost));
        for (unsigned i=1;i<size;++i)
            if (scene[i].z>scene[i-1].z)
                throw std::runtime_error("Transition rendered with stale depth order");
        for (unsigned i=0;i<size;++i)
            if (scene[i].x==0 && scene[i].y==0) return scene[i];
        throw std::runtime_error("Transition lost the central ray");
    };
    plane(6,100);
    const auto first=update(10,true);
    displayAt(0,false);
    plane(6.02f,110);
    const auto second=update(10.1f);
    if (!gpu.fused() || gpu.adjusted() || second.z!=6.02f || second.r<=first.r)
        throw std::runtime_error("Two-view colour confirmation failed");
    const std::vector<Gaussian> finalPlane(scene.begin(),scene.begin()+pixels);
    const auto start=displayAt(0,true), middle=displayAt(.03f,true), end=displayAt(.06f,false);
    if (!(first.r<start.r && start.r<middle.r && middle.r<end.r) ||
        std::memcmp(scene.data(),finalPlane.data(),pixels*sizeof(Gaussian))!=0)
        throw std::runtime_error("Static colour transition or exact endpoint failed");
    // Interrupt an active transition. Fusion must still see the settled plane.
    displayAt(.01f,true);
    plane(5.98f,100);
    const auto third=update(10.2f);
    if (!gpu.adjusted() || third.r<=first.r || third.z<=5.98f || third.z>6.f)
        throw std::runtime_error("Static plane did not converge");
    // A moving foreground, its disappearance and a colour-only change.
    plane(3,100);
    if (update(10.3f).z!=3 || gpu.fused()) throw std::runtime_error("Foreground ghost");
    if (displayAt(0,true).z!=3) throw std::runtime_error("Transition revived occluded background");
    plane(6,100);
    if (update(10.4f).z!=6 || gpu.fused()) throw std::runtime_error("Disocclusion ghost");
    plane(6,255);
    if (update(10.5f).r<.999f || gpu.fused()) throw std::runtime_error("Old colour survived");
    plane(6,245);
    if (update(10.5f).r>=1 || gpu.fused()) throw std::runtime_error("Duplicate exposure fused");
    displayAt(0,false);
    update(10.9f);
    displayAt(0,false);
    if (gpu.fused()) throw std::runtime_error("Temporal gap ignored");
    // The centre matches, but a nearby group of changing pixels vetoes it.
    plane(6,240);
    const auto raw=update(11,true);
    for (int k=-2;k<=2;++k) colors[3*(center+336+k)]=0;
    colors[3*center]=245;
    const auto moving=update(11.1f);
    const auto unfiltered=update(11.2f,true);
    displayAt(0,false);
    if (moving.r!=unfiltered.r || moving.r==raw.r || gpu.fused() || gpu.adjusted())
        throw std::runtime_error("Motion neighbourhood or reset failed");
    // A 0.25m translation shifts a depth-6 plane by 14 pixels at fx=336.
    plane(6,0);
    colors[3*(center+14)]=100;
    update(11.3f,true);
    input.toPrevious[3]=.25f;
    plane(6,0);
    colors[3*center]=110;
    const auto translated=update(11.4f);
    const auto reference=update(11.5f,true);
    if (!(translated.r>first.r && translated.r<reference.r))
        throw std::runtime_error("Pose-compensated match missed");
    input.toPrevious[3]=0;
    // A static plane in the old axle frame. Orbit remains fixed while
    // translation and yaw decay, and the Gaussian axes follow the centre.
    plane(6,100);
    update(11.55f,true);
    update(11.65f);
    plane(6.006f,100);
    const auto settled=update(11.75f);
    const auto eased=displayAt(0,true);
    if (!(6.f<eased.z && eased.z<settled.z))
        throw std::runtime_error("Static geometry transition missing");
    input.toPrevious[3]=.2f;
    input.toPrevious[0]=input.toPrevious[5]=std::cos(.02f);
    input.toPrevious[4]=std::sin(.02f);
    input.toPrevious[1]=-input.toPrevious[4];
    plane(6,100);
    update(11.85f);
    const auto size=gpu.order(view,output.data,false,0.f);
    check(cudaMemcpy(scene.data(),output.data,size*sizeof(Gaussian),cudaMemcpyDeviceToHost));
    const auto axle=std::find_if(scene.begin(),scene.begin()+size,[](const Gaussian& g) {
        return std::abs(g.x-.15f)<1.e-5f && std::abs(g.y)<1.e-5f;
    });
    if (axle==scene.begin()+size || !axle->valid() || std::abs(axle->qz-std::sin(.0075f))>1.e-5f)
        throw std::runtime_error("Wrong transition pose or Gaussian rotation");
    // Reuse the sorting workspace for a different view and animation time.
    // Replaying the original pose must still produce the entire same prefix.
    const auto rotated=std::vector<Gaussian>(scene.begin(),scene.begin()+size);
    auto reverse=view;
    reverse.eye[2]=15;
    reverse.forward[2]=-1;
    reverse.right[0]=-1;
    gpu.order(reverse,output.data,false,.025f);
    if (gpu.order(view,output.data,false,0.f)!=size)
        throw std::runtime_error("Orbit workspace reuse changed visibility");
    check(cudaMemcpy(scene.data(),output.data,size*sizeof(Gaussian),cudaMemcpyDeviceToHost));
    if (std::memcmp(rotated.data(),scene.data(),size*sizeof(Gaussian)))
        throw std::runtime_error("Orbit workspace reuse changed transition samples");
    input.toPrevious[0]=input.toPrevious[5]=1;
    input.toPrevious[1]=input.toPrevious[4]=0;
    input.toPrevious[3]=10;
    update(11.95f);
    displayAt(0,false);
    input.toPrevious[3]=0;
    if (LiveTransition::between(.16f,input.toPrevious).duration ||
        LiveTransition::between(-.1f,input.toPrevious).duration ||
        LiveTransition::between(.04f,input.toPrevious).sample(.031f).weight)
        throw std::runtime_error("Unexpected input gap or transition duration");
    // At 10 m/s a 100 ms input step should advance by 25 cm initially,
    // and by another 25 cm at each of the next three 25 ms intervals.
    input.toPrevious[3]=1;
    const auto travel=LiveTransition::between(.10f,input.toPrevious);
    for (int k=0;k<=3;++k)
        if (std::abs(travel.sample(k*.025f).x-(3-k)*.25f)>1.e-5f)
            throw std::runtime_error("Uneven translation across a driving update");
    input.toPrevious[3]=0;
    // The previous normal-only filter cannot follow a 6% coherent depth
    // oscillation. Check convergence, new evidence and explicit opt-out.
    auto wobble=[&](bool stabilize) {
        gpu.stabilizeBackground=stabilize;
        plane(6,100);
        update(20,true);
        float error=0;
        for (int k=1;k<=8;++k) {
            plane(k%2 ? 6.36f : 5.64f,100);
            const auto g=update(20+.1f*k);
            if (!g.valid()) throw std::runtime_error("Invalid stabilized surface");
            error+=std::abs(g.z-6);
        }
        return error/8;
    };
    const float baselineError=wobble(false), stableError=wobble(true);
    if (baselineError<.35f || stableError>.25f*baselineError)
        throw std::runtime_error("Static depth oscillation did not converge");
    std::cout << "Stationary depth MAE: " << baselineError << " -> " << stableError << " m\n";
    plane(5,255);
    if (update(20.9f).z!=5) throw std::runtime_error("New occluder borrowed a static depth");
    plane(6,100);
    update(21,true);
    plane(6.36f,100);
    input.toPrevious[3]=.25f;
    input.toPrevious[0]=input.toPrevious[5]=std::cos(.02f);
    input.toPrevious[4]=std::sin(.02f);
    input.toPrevious[1]=-input.toPrevious[4];
    const auto turning=update(21.1f);
    if (!(turning.z>6 && turning.z<6.18f))
        throw std::runtime_error("Static depth not stabilized during translation and rotation");
    input.toPrevious[0]=input.toPrevious[5]=1;
    input.toPrevious[1]=input.toPrevious[4]=input.toPrevious[3]=0;
    plane(6,100);
    if (update(21.1f).z!=6) throw std::runtime_error("Duplicate exposure reused depth");
    plane(6.36f,100);
    if (update(21.5f).z!=6.36f) throw std::runtime_error("Stabilization crossed an input gap");
    plane(6,100);
    if (update(21.6f,true).z!=6) throw std::runtime_error("Stabilization crossed scenes");
    // A textured patch crosses a constant-depth plane at 8 px/exposure.
    // Its smooth stripe can pass the original per-pixel fusion checks.
    auto patch=[&](int shift,unsigned char stripe) {
        plane(4,100);
        for (int y=64;y<132;++y)
            for (int x=112;x<208;++x) {
                const int i=pixels+y*336+x+shift;
                unsigned h=unsigned(336*y+x)*2654435761u;
                h=(h^(h>>16))*2246822519u;
                if (y>=96 && y<=100) colors[3*i]=stripe;
                else colors[3*i+1]=static_cast<unsigned char>(h>>24);
            }
    };
    patch(0,100);
    update(12,true);
    patch(8,100);
    input.toPrevious[3]=-8.f*4/336;
    update(12.1f);
    if (gpu.statistics().candidates) throw std::runtime_error("Ego motion marked dynamic");
    input.toPrevious[3]=0;
    patch(16,100);
    update(12.2f);
    if (!gpu.statistics().candidates || gpu.statistics().tracked)
        throw std::runtime_error("Expected an unconfirmed patch");
    patch(24,110);
    input.toPrevious[3]=.003f;
    const auto dynamic=update(12.3f);
    input.toPrevious[3]=0;
    if (!gpu.statistics().tracked || gpu.statistics().longest!=2 ||
        !gpu.statistics().excluded || !gpu.fused())
        throw std::runtime_error("Moving patch or static background lost");
    const auto livePatch=displayAt(0,true);
    if (std::memcmp(&livePatch,&dynamic,sizeof(Gaussian)))
        throw std::runtime_error("Transition delayed moving surface");
    // Toggling the overlay on a paused scene must not modify its history.
    auto highlighted=[&](bool enable) {
        const auto size=gpu.order(view,output.data,enable);
        check(cudaMemcpy(scene.data(),output.data,size*sizeof(Gaussian),cudaMemcpyDeviceToHost));
        return std::count_if(scene.begin(),scene.begin()+size,[](const Gaussian& g) {
            return g.r==1.f && g.g==.04f && g.b==.01f;
        });
    };
    if (!highlighted(true) || highlighted(false))
        throw std::runtime_error("Motion overlay missing or persistent");
    patch(24,120);
    const auto stopped=update(12.4f);
    if (gpu.statistics().candidates || !gpu.statistics().excluded)
        throw std::runtime_error("Old motion mask did not protect the next exposure");
    if (stopped.r!=update(12.5f,true).r) throw std::runtime_error("Old motion colour leaked");
    patch(24,110);
    if (dynamic.r!=update(12.6f,true).r) throw std::runtime_error("Moving stripe blended");
    patch(32,110);
    update(12.6f);
    if (gpu.statistics().candidates) throw std::runtime_error("Repeated exposure tracked");
    patch(40,110);
    update(13.f);
    if (gpu.statistics().candidates) throw std::runtime_error("Motion bridged a gap");
    patch(48,110);
    update(13.1f);
    if (!gpu.statistics().candidates || gpu.statistics().tracked)
        throw std::runtime_error("Motion history not restarted");
    patch(56,110);
    update(13.2f,true);
    if (gpu.statistics().candidates || gpu.statistics().excluded || highlighted(true))
        throw std::runtime_error("Motion crossed scene boundary");
    patch(48,110);
    update(13.3f);
    patch(56,110);
    update(13.4f);
    if (!gpu.statistics().candidates || gpu.statistics().tracked)
        throw std::runtime_error("Opposite velocity extended the same track");
    // Repeated vertical stripes have several equally good displacements.
    for (int step=0;step<2;++step) {
        plane(4,100);
        for (int j=0;j<int(pixels);++j)
            colors[3*(pixels+j)+1]=((j%336+step*4)%8<4) ? 200 : 0;
        update(13.5f+.1f*step,!step);
    }
    if (gpu.statistics().candidates) throw std::runtime_error("Ambiguous pattern tracked");
    // A broad body and a narrow upright patch approach the camera and move
    // laterally. Inject a local depth spike without changing the RGB texture.
    auto body=[&](int offset,int halfWidth,float depthValue) {
        plane(8,30);
        for (int y=72;y<124;++y)
            for (int x=168-halfWidth;x<168+halfWidth;++x) {
                const int i=pixels+336*y+x+offset;
                unsigned h=unsigned(336*y+x)*2654435761u;
                h=(h^(h>>16))*2246822519u;
                colors[3*i]=120;
                colors[3*i+1]=static_cast<unsigned char>(h>>24);
                distances[i]=depthValue;
            }
    };
    for (int speed : {2,8}) {
        const int halfWidth=speed==2 ? 8 : 40;
        auto sequence=[&](bool shape,float spike,float slope=0.f) {
            body(-2*speed,halfWidth,4.2f);
            update(14,true,shape);
            body(-speed,halfWidth,4.1f);
            update(14.1f,false,shape);
            body(0,halfWidth,4);
            if (slope) {
                for (int dy=-3;dy<=3;++dy)
                    for (int dx=-3;dx<=3;++dx) distances[center+336*dy+dx]+=slope*dx;
            }
            distances[center]+=spike;
            return update(14.2f,false,shape);
        };
        const auto rigid=sequence(true,0);
        if (!gpu.statistics().tracked || std::abs(rigid.z-4)>1.e-5f)
            throw std::runtime_error("Rigid motion mistaken for local deformation");
        const auto noisy=sequence(false,.06f);
        if (gpu.statistics().shaped || noisy.z<=4)
            throw std::runtime_error("Motion shape switch ignored");
        const auto corrected=sequence(true,.06f);
        if (!gpu.statistics().shaped || !(4<corrected.z && corrected.z<noisy.z) ||
            corrected.r!=noisy.r || corrected.g!=noisy.g || corrected.b!=noisy.b ||
            noisy.z-corrected.z>1.5f*noisy.sy+1.e-5f)
            throw std::runtime_error("Moving surface depth, colour or displacement bound");
        std::cout << "local depth error (" << speed << " px): " << noisy.z-4
                  << " -> " << corrected.z-4 << " m\n";
        const auto layered=sequence(true,1.f);
        if (layered.z!=5.f) throw std::runtime_error("Shape correction crossed a depth edge");
        const auto stretched=sequence(false,0,.025f);
        const auto limited=sequence(true,0,.025f);
        if (!(limited.sx<stretched.sx && limited.sx>=limited.sy && limited.sy==stretched.sy))
            throw std::runtime_error("Sudden motion stretch not limited along the major axis");
        body(speed,halfWidth,4);
        if (update(14.3f,true).z!=4 || gpu.statistics().shaped || gpu.statistics().recovered)
            throw std::runtime_error("Motion shape history survived a reset");
    }
    // Only one textured 7x7 patch remains visible. One independently
    // measured step may protect it, but a lone patch cannot keep a track.
    for (int step=0;step<5;++step) {
        body(8*step,40,4);
        if (step>=3) {
            for (int y=72;y<124;++y) for (int x=128;x<208;++x)
                if (std::abs(x-148)>3 || std::abs(y-100)>3)
                    colors[3*(pixels+336*y+x+8*step)+1]=0;
        }
        update(15+.1f*step,step==0);
        const auto& stats=gpu.statistics();
        if (step==3 && (stats.recovered!=1 || stats.shaped))
            throw std::runtime_error("Isolated motion measurement lost or applied to geometry");
        if (step==4 && (stats.recovered || stats.tracked))
            throw std::runtime_error("Isolated motion continued without support");
    }
    // A depth ramp at a silhouette should follow the matching surface
    // without inventing a boundary when both sides have identical colour.
    plane(6,100);
    for (int y=0;y<196;++y) {
        const int mid=pixels+y*336+168;
        distances[mid]=8;
        for (int x=1;x<168;++x) distances[mid+x]=10;
    }
    if (update(11.6f,true).z!=8) throw std::runtime_error("Ambiguous depth reassigned");
    for (int y=0;y<196;++y)
        for (int x=169;x<336;++x) colors[3*(pixels+y*336+x)]=200;
    const auto nearEdge=update(11.7f,true);
    if (nearEdge.z!=6 || std::abs(nearEdge.sy-.85f*6/336)>1.e-5f)
        throw std::runtime_error("Near silhouette leaked into background");
    distances[center-1]=4;
    if (update(11.75f,true).z!=8)
        throw std::runtime_error("Silhouette reassigned through a thin occluder");
    distances[center-1]=6;
    for (int y=0;y<196;++y) colors[3*(pixels+y*336+168)]=200;
    const auto farEdge=update(11.8f,true);
    if (farEdge.z!=10 || std::abs(farEdge.sx-2.f*10/336)>1.e-5f ||
        std::abs(farEdge.sy-.85f*10/336)>1.e-5f || std::abs(farEdge.qz)>1.e-4f)
        throw std::runtime_error("Background support must only widen across the silhouette");
    for (bool vertical : {false,true}) {
        auto stripe=[&](int kind) {
            plane(6,100);
            for (int j=0;j<int(pixels);++j) {
                const int x=vertical ? j/336-98 : j%336-168;
                float& d=distances[pixels+j];
                if (kind==0) d=x>0 ? 6.3f : 6.f;
                if (kind==1) d=6.f/(1.f-.014f*std::clamp(x,-20,20));
                if (kind==2 || kind==3) {
                    d=8.f+std::clamp(x,-3,3)*(2.f/3.f);
                    if (kind==3 && std::abs(x)<=1) d=8.f;
                    if (x>0) colors[3*(pixels+j)]=200;
                }
                if (kind==4) d=x<0 ? 6.f : 10.f;
            }
            return update(12,true);
        };
        // A 5% step used to be mistaken for a steep plane. Its foreground
        // face should keep its normal and its single-pixel footprint.
        const auto step=stripe(0);
        if (std::abs(step.sx-.85f*6/336)>1.e-5f ||
            std::abs(step.qx)+std::abs(step.qy)>.001f || step.confidence>.9f)
            throw std::runtime_error("Moderate depth step stretched the foreground");
        const auto ramp=stripe(1);
        const float nz=1-2*(ramp.qx*ramp.qx+ramp.qy*ramp.qy);
        if (std::abs(nz-1/std::hypot(1.f,336*.014f))>.01f ||
            ramp.sx<4*ramp.sy || ramp.confidence<.9f)
            throw std::runtime_error("Oblique plane was flattened");
        // A close side view exposes the long axis along the original ray.
        // Limit only the presentation copy and preserve the minor radius.
        const LiveView sideView{{-1.5f,0,ramp.z,0},{0,1,0,0},{0,0,1,0},{1,0,0,0},{1,1,.1f,100}};
        const auto sideCount=gpu.order(sideView,output.data);
        check(cudaMemcpy(scene.data(),output.data,sideCount*sizeof(Gaussian),cudaMemcpyDeviceToHost));
        const auto side=std::find_if(scene.begin(),scene.begin()+sideCount,[](const Gaussian& g) {
            return g.x==0 && g.y==0;
        });
        if (side==scene.begin()+sideCount || side->sy!=ramp.sy || side->sx<2*ramp.sy ||
            side->sx>.044f || side->z!=ramp.z)
            throw std::runtime_error("Orbit stretch limit or surface centre incorrect");
        const auto restored=displayAt(.1f,false);
        if (std::memcmp(&restored,&ramp,sizeof(Gaussian)))
            throw std::runtime_error("Orbit limit modified the stored scene");
        if (stripe(2).z!=6 || stripe(3).z!=8)
            throw std::runtime_error("Wide RGB ramp or thin intermediate surface misclassified");
        const auto back=stripe(4);
        const float axisX=1-2*(back.qy*back.qy+back.qz*back.qz);
        if (std::abs(std::abs(axisX)-(vertical ? 0.f : 1.f))>.001f ||
            back.sx<2*back.sy || back.sz>.46f*back.sy)
            throw std::runtime_error("Background axes did not follow depth boundary");
    }
    // A slanted wall has affine inverse depth. Suppress ripples while
    // preserving the slope and the silhouette of a thin foreground pole.
    auto wallError=[&](bool enabled,float amplitude) {
        gpu.refineDistance=enabled;
        plane(24,100);
        for (int j=0;j<int(pixels);++j) {
            const int u=j%336-168,v=j/336-98;
            distances[pixels+j]=24.f/(1+.001f*u+.0005f*v+
                amplitude*std::cos(.35f*u)*std::cos(.35f*v));
        }
        update(12,true);
        double error=0;
        int samples=0;
        for (unsigned j=0;j<pixels;++j) {
            const auto& g=scene[j];
            const float u=336*g.x/g.z,v=336*g.y/g.z;
            if (std::abs(u)>120 || std::abs(v)>72) continue;
            error+=std::abs(g.z-24.f/(1+.001f*u+.0005f*v));
            ++samples;
        }
        if (samples<33000) throw std::runtime_error("Insufficient wall coverage");
        return error/samples;
    };
    const double rawWall=wallError(false,.025f), corrected=wallError(true,.025f);
    const double slant=wallError(true,0);
    std::cout<<"Wall MAE (m) "<<rawWall<<" -> "<<corrected<<", clean plane "<<slant<<'\n';
    if (!(corrected<.7*rawWall && slant<.001))
        throw std::runtime_error("Distant wall ripple or slope incorrect");
    plane(27,100);
    for (int v=0;v<196;++v) distances[pixels+v*336+168]=24;
    if (std::abs(update(12,true).z-24)>.001f)
        throw std::runtime_error("Thin foreground merged with distant wall");
    for (int j=0;j<int(pixels);++j)
        distances[pixels+j]=24.f/(1.f-.014f*std::clamp(j%336-168,-20,20));
    const auto wall=update(12,true);
    auto sideWall=[&](bool enabled)->Gaussian {
        gpu.refineDistance=enabled;
        const LiveView side{{-10,0,wall.z,0},{0,1,0,0},{0,0,1,0},{1,0,0,0},{1,1,.1f,100}};
        const auto size=gpu.order(side,output.data);
        check(cudaMemcpy(scene.data(),output.data,size*sizeof(Gaussian),cudaMemcpyDeviceToHost));
        for (unsigned j=0;j<size;++j)
            if (scene[j].x==0 && scene[j].y==0) return scene[j];
        throw std::runtime_error("Distant wall centre missing");
    };
    const auto full=sideWall(false), limited=sideWall(true);
    if (!(limited.sx<full.sx && limited.sx>=1.5f*limited.sy && limited.sx<=.145f &&
          limited.sy==full.sy && limited.z==full.z))
        throw std::runtime_error("Distant Orbit stretch limit incorrect");
    // A single moving surface cannot set the common scale. Four or more
    // cameras must agree. The raw depth tensor must remain unchanged.
    std::fill(colors.begin(),colors.end(),100);
    check(cudaMemcpyAsync(rgb.data,colors.data(),3*n,cudaMemcpyHostToDevice,gpu.stream));
    auto rigScale=[&](float time,int changed,bool reset) {
        input.previousIndex=reset ? 0 : input.index;
        ++input.index;
        for (int c=0;c<6;++c) {
            input.cameras[c].seconds=time;
            std::fill_n(distances.begin()+c*pixels,pixels,reset ? 6.f : c<changed ? 5.f : 7.f);
        }
        check(cudaMemcpyAsync(depth.data,distances.data(),n*sizeof(float),cudaMemcpyHostToDevice,gpu.stream));
        gpu.generate(input);
        gpu.order(view,output.data);
        float source=0;
        check(cudaMemcpy(&source,depth.data,sizeof(float),cudaMemcpyDeviceToHost));
        if (source!=distances[0]) throw std::runtime_error("Source depth mutated");
        return gpu.scale();
    };
    rigScale(12,0,true);
    const float scale=rigScale(12.1f,1,false);
    if (!(scale>.89f && scale<.91f)) throw std::runtime_error("Common depth drift was not damped");
    if (rigScale(12.2f,0,true)!=1 || rigScale(12.3f,3,false)!=1)
        throw std::runtime_error("Scale without a camera consensus");
    input.previousIndex=input.index;
    ++input.index;
    for (auto& camera : input.cameras) camera.seconds=12.4f;
    check(cudaMemsetAsync(depth.data,0,n*sizeof(float),gpu.stream));
    gpu.generate(input);
    if (gpu.order(view,output.data) || gpu.fused() || gpu.adjusted() || gpu.scale()!=1)
        throw std::runtime_error("A past surface survived missing current depth");
    // Five cameras see a plane with different depth scales. The sixth
    // sees a wall, whose apparent scale changes between the two bands.
    input.previousIndex=0;
    for (unsigned c=0;c<6;++c) {
        input.cameras[c]={{1,0,0,1.38f, 0,0,1,0, 0,-1,0,1.5f},240,240,168,98,float(c)};
        for (unsigned i=0;i<pixels;++i) {
            const int row=i/336;
            distances[c*pixels+i]=c==5 ? 8.f : row<=102 ? 0.f : (.65f+.05f*c)*360/(row-98);
        }
    }
    view={{0,0,1.5f,0},{1,0,0,0},{0,0,-1,0},{0,1,0,0},{1,1,.1f,100.f}};
    check(cudaMemcpyAsync(depth.data,distances.data(),n*sizeof(float),cudaMemcpyHostToDevice,gpu.stream));
    gpu.generate(input);
    const auto visible=gpu.order(view,output.data);
    check(cudaMemcpy(scene.data(),output.data,visible*sizeof(Gaussian),cudaMemcpyDeviceToHost));
    unsigned supported=0;
    for (unsigned i=0;i<visible;++i) {
        const auto& g=scene[i];
        if (g.seconds==5) {
            if (std::abs(g.y-8.f/.75f)>.15f) throw std::runtime_error("Wall voted for ground scale");
        } else if (g.y>4.5f && g.y<14) {
            if (std::abs(g.z)>.035f) throw std::runtime_error("Road scale mismatch");
            ++supported;
        }
    }
    if (supported<75000) throw std::runtime_error("Too few calibrated plane samples");

    // First exposure at rest. Only CAM_FRONT can see the uniform grey floor.
    // In this rig its optical axis points along +Y. The first visible ground
    // ray lands past 3.7 m, so a point at 2 m must come from the fill pass.
    std::fill_n(distances.begin(),pixels,0.f);
    std::fill(distances.begin()+2*pixels,distances.end(),0.f);
    std::fill(colors.begin(),colors.end(),100);
    input.cameras[1].seconds=3.f;
    const LiveView overhead{{0,0,15,0},{1,0,0,0},{0,1,0,0},{0,0,-1,0},{1,1,.1f,100.f}};
    auto groundFrame=[&](bool fill) {
        ++input.index;
        check(cudaMemcpyAsync(depth.data,distances.data(),n*sizeof(float),cudaMemcpyHostToDevice,gpu.stream));
        check(cudaMemcpyAsync(rgb.data,colors.data(),3*n,cudaMemcpyHostToDevice,gpu.stream));
        gpu.generate(input,fill);
        const auto count=gpu.order(overhead,output.data);
        if (count>scene.size()) throw std::runtime_error("Unexpected floor count");
        check(cudaMemcpy(scene.data(),output.data,count*sizeof(Gaussian),cudaMemcpyDeviceToHost));
        return count;
    };
    const auto cameraOnly=groundFrame(false);
    const auto atRest=groundFrame(true);
    if (atRest<=cameraOnly) throw std::runtime_error("Missing stationary ground");
    bool underCamera=false;
    for (unsigned j=0;j<atRest-cameraOnly;++j) {
        const auto& g=scene[j];
        if (!g.valid() || g.z!=0 || g.x*g.x+g.y*g.y>6.5f*6.5f || g.seconds!=3 ||
            g.confidence>.551f || std::abs(g.r-.12744f)>.001f || g.r!=g.g || g.g!=g.b)
            throw std::runtime_error("Invalid current ground colour, confidence or ordering");
        if (std::abs(g.x)<.1f && std::abs(g.y-2)<.1f) underCamera=true;
    }
    if (!underCamera) throw std::runtime_error("Current road did not reach blind spot");
    auto floorRed=[&](float x,unsigned count) {
        for (unsigned j=0;j<count;++j) {
            const auto& g=scene[j];
            if (g.confidence<.56f && std::abs(g.y-2.02f)<.001f && std::abs(g.x-x)<.001f)
                return 255.f*(1.055f*std::pow(g.r,1.f/2.4f)-.055f);
        }
        throw std::runtime_error("Missing test point on estimated ground");
    };
    auto floorStep=[&](unsigned char level,float gap,bool reset=false) {
        std::fill(colors.begin(),colors.end(),level);
        input.previousIndex=reset ? 0 : input.index;
        input.cameras[1].seconds+=gap;
        return floorRed(.02f,groundFrame(true));
    };
    const float filtered=floorStep(112,.1f);
    if (!(filtered>103 && filtered<109))
        throw std::runtime_error("Small ground brightness change was not damped");
    if (std::abs(floorStep(165,.1f)-165)>.01f ||
        std::abs(floorStep(155,.2f)-155)>.01f ||
        std::abs(floorStep(145,.1f,true)-145)>.01f)
        throw std::runtime_error("Ground tone crossed a lighting change, gap or reset");
    // Alternate green only. Source red is constant, so all fine variation
    // in red is due to the ground-anchored texture, not the coarse colour.
    std::fill(colors.begin(),colors.end(),100);
    for (unsigned j=0;j<pixels;++j)
        colors[3*(pixels+j)+1]=((j+j/336)&1) ? 105 : 95;
    const auto textured=groundFrame(true);
    float floorReference[8]{};
    for (int j=0;j<8;++j) floorReference[j]=floorRed(.34f+j*.04f,textured);
    const auto range=std::minmax_element(floorReference,floorReference+8);
    if (*range.second-*range.first<.1f || *range.first<93.99f || *range.second>106.01f)
        throw std::runtime_error("Estimated ground texture missing or too strong");
    input.previousIndex=input.index;
    input.cameras[1].seconds+=.1f;
    input.toPrevious[3]=.32f;
    const auto translatedFloor=groundFrame(true);
    for (int j=0;j<8;++j)
        if (std::abs(floorRed(.02f+j*.04f,translatedFloor)-floorReference[j])>.01f)
            throw std::runtime_error("Estimated ground texture moved with the car");
    input.toPrevious[3]=0;
    input.previousIndex=0;
    input.cameras[1].seconds=3.f;
    std::fill(colors.begin(),colors.end(),100);
    // A closer foreground patch must still block the inferred ground.
    for (int y=158;y<=181;++y)
        for (int x=145;x<=191;++x) distances[pixels+y*336+x]=1.f;
    const auto blocked=groundFrame(true);
    for (unsigned j=0;j<blocked;++j) {
        const auto& g=scene[j];
        if (g.confidence<.56f && std::abs(g.x)<.12f && std::abs(g.y-5)<.12f)
            throw std::runtime_error("Estimated ground crossed a foreground surface");
    }
    // History with a distinct colour always wins, including where today's
    // images would have proposed a different fill.
    Allocation<float> oldFloor(n);
    Allocation<unsigned char> oldRgb(3*n);
    std::vector<float> oldZ(n,5.f);
    check(cudaMemcpyAsync(oldFloor.data,oldZ.data(),n*sizeof(float),cudaMemcpyHostToDevice,gpu.stream));
    check(cudaMemsetAsync(oldRgb.data,180,3*n,gpu.stream));
    input.historyCount=2;
    for (unsigned k=0;k<2;++k) {
        auto& f=input.history[k];
        f={};
        f.depth=oldFloor.data;
        f.rgb=oldRgb.data;
        f.cameras[0]={{30,0,840.f-30*k,0,30,760,0,0,5},2.f-k};
    }
    const auto historyOnly=groundFrame(false);
    const std::vector<Gaussian> expected(scene.begin(),scene.begin()+historyOnly);
    if (historyOnly<80000 || groundFrame(true)!=historyOnly ||
        std::memcmp(expected.data(),scene.data(),historyOnly*sizeof(Gaussian)))
        throw std::runtime_error("Estimated floor overwrote recorded ground");
    input.historyCount=0;
    std::fill_n(distances.begin()+pixels,pixels,8.f);
    const auto wallOnly=groundFrame(false);
    if (groundFrame(true)!=wallOnly)
        throw std::runtime_error("A vertical wall generated a floor");
    std::fill(distances.begin(),distances.end(),0.f);
    if (groundFrame(true)!=0) throw std::runtime_error("Floor survived missing observations");

    // Two cropped views of the same plane share a 56-pixel strip. Their
    // principal points place the same ray at u=308 and u=28 respectively.
    view={{0,0,0,0},{1,0,0,0},{0,1,0,0},{0,0,1,0},{1,1,.1f,100.f}};
    auto overlap=[&](int a,int b,float skew,float otherDepth,bool singleChannel=false) {
        std::fill(distances.begin(),distances.end(),0.f);
        for (int c : {a,b}) {
            input.cameras[c]={{1,0,0,1.38f,0,1,0,0,0,0,1,0},
                              240,240,c==a ? 308.f : 28.f,98,c==a ? 0.f : skew};
            std::fill_n(distances.begin()+c*pixels,pixels,c==a ? 10.f : otherDepth);
            std::fill_n(colors.begin()+3*c*pixels,3*pixels,c==a ? 100 : 145);
            if (singleChannel) {
                for (unsigned j=c*pixels;j<(c+1)*pixels;++j) {
                    colors[3*j]=c==a ? 100 : 180;
                    colors[3*j+1]=colors[3*j+2]=0;
                }
            }
        }
        ++input.index;
        check(cudaMemcpyAsync(depth.data,distances.data(),n*sizeof(float),cudaMemcpyHostToDevice,gpu.stream));
        check(cudaMemcpyAsync(rgb.data,colors.data(),3*n,cudaMemcpyHostToDevice,gpu.stream));
        gpu.generate(input);
        const auto size=gpu.order(view,output.data);
        check(cudaMemcpy(scene.data(),output.data,size*sizeof(Gaussian),cudaMemcpyDeviceToHost));
        Gaussian left{},right{};
        unsigned centres=0;
        for (unsigned i=0;i<size;++i) {
            const auto& g=scene[i];
            if (g.y!=0) continue;
            if (g.x==0) {
                if (g.seconds==0) left=g;
                else right=g;
            }
            const float u=g.x*240/g.z+(g.seconds==0 ? 308.f : 28.f);
            if (std::abs(u-168)<.01f) {
                if (g.z!=(g.seconds==0 ? 10.f : otherDepth))
                    throw std::runtime_error("Camera centre depth changed");
                ++centres;
            }
        }
        if (centres!=2 || !left.valid() || !right.valid())
            throw std::runtime_error("Missing overlap samples");
        return std::make_pair(left,right);
    };
    const auto baseline=overlap(0,1,.12f,10.6f);
    if (baseline.first.z!=10.f || baseline.second.z!=10.6f)
        throw std::runtime_error("Unsynchronised cameras aligned");
    const int ring[]={0,1,2,5,4,3,0};
    for (int c=0;c<6;++c) {
        auto [left,right]=overlap(ring[c],ring[c+1],.01f,10.6f);
        if (std::abs(left.z-right.z)>.12f || std::abs(left.r-right.r)>.03f ||
            left.r<=baseline.first.r || right.r>=baseline.second.r)
            throw std::runtime_error("Camera seam did not converge");
    }
    for (const auto& pair : {overlap(0,5,.01f,10.6f),overlap(0,1,.01f,4.f)}) {
        if (pair.first.z!=10.f || pair.first.r!=baseline.first.r || pair.second.r!=baseline.second.r)
            throw std::runtime_error("Mixed unrelated or occluded cameras");
    }
    // Only red has usable exposure samples. Green and blue are clipped.
    // No lens-wide colour correction may be inferred from red alone.
    const auto single=overlap(0,1,.01f,10.f,true);
    if (single.first.r!=baseline.first.r || single.first.g!=0 || single.first.b!=0)
        throw std::runtime_error("Single-channel exposure tinted the seam");
    std::vector<unsigned char> sourceColours(3*n);
    check(cudaMemcpy(sourceColours.data(),rgb.data,3*n,cudaMemcpyDeviceToHost));
    if (sourceColours!=colors) throw std::runtime_error("Alignment modified captured RGB");
    // In B the far plane is hidden from column 16 onwards. A is half a
    // metre to the left, exposing a strip behind the near plane in B.
    view.projection[0]=.75f; // Include both full images at all tested baselines.
    auto edge=[&](bool enabled,float offset,float skew,int b=1,float farZ=10.f,int colour=100) {
        std::fill(distances.begin(),distances.end(),0.f);
        std::fill(colors.begin(),colors.end(),100);
        input.previousIndex=0;
        ++input.index;
        input.cameras[0]={{1,0,0,1.38f,0,1,0,0,0,0,1,0},240,240,308,98,0};
        input.cameras[b]={{1,0,0,1.38f+offset,0,1,0,0,0,0,1,0},240,240,28,98,skew};
        std::fill_n(distances.begin(),pixels,10.f);
        for (unsigned j=b*pixels;j<(b+1)*pixels;++j) {
            distances[j]=j%336<16 ? farZ : 5.f;
            std::fill_n(colors.begin()+3*j,3,j%336<16 ? colour : 180);
        }
        check(cudaMemcpyAsync(depth.data,distances.data(),n*sizeof(float),cudaMemcpyHostToDevice,gpu.stream));
        check(cudaMemcpyAsync(rgb.data,colors.data(),3*n,cudaMemcpyHostToDevice,gpu.stream));
        gpu.generate(input,false,enabled);
        const auto size=gpu.order(view,output.data);
        scene.resize(size);
        check(cudaMemcpy(scene.data(),output.data,size*sizeof(Gaussian),cudaMemcpyDeviceToHost));
        return size;
    };
    const auto original=edge(false,.5f,.01f);
    const auto measured=scene;
    const auto filled=edge(true,.5f,.01f);
    if (filled<=original || filled>original+LiveCuda::backgroundSlots ||
        std::memcmp(scene.data()+filled-original,measured.data(),original*sizeof(Gaussian)))
        throw std::runtime_error("Missing background or changed original observations");
    bool exposed=false,hidden=false;
    for (unsigned i=0;i<filled-original;++i) {
        const auto& g=scene[i];
        const float bx=28+240*(g.x-.5f)/g.z;
        if (bx<15.5f) exposed=true;
        else hidden=true;
        if (!g.valid() || g.z!=10 || g.seconds!=0 || bx<11.5f || bx>26 ||
            g.r!=baseline.first.r || g.opacity>=.96f || g.sy<=.85f*10/240)
            throw std::runtime_error("Background did not come from the exposed strip");
    }
    if (!exposed || !hidden) throw std::runtime_error("Missing one side of the background strip");
    if (edge(true,.5f,.10f)!=original) throw std::runtime_error("Edge fill accepted stale image");
    if (edge(true,0,.01f)!=original) throw std::runtime_error("Edge fill without parallax");
    if (edge(true,-.5f,.01f)!=original) throw std::runtime_error("Edge fill reversed parallax");
    if (edge(true,.5f,.01f,5)!=original) throw std::runtime_error("Edge fill used unrelated camera");
    if (edge(true,.5f,.01f,1,14.f)!=original) throw std::runtime_error("Edge fill crossed depth step");
    if (edge(true,.5f,.01f,1,10.f,245)!=original) throw std::runtime_error("Edge fill ignored colour");
    std::cout << "PASS: live geometry, silhouettes, Orbit axes, surfaces, overlaps, edge fill, ground, motion, fusion and transitions\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
